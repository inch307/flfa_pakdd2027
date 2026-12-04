import argparse
import copy
import csv
import json
import logging
import random
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import mean
from time import perf_counter


ROOT = Path(__file__).resolve().parent


def report_table():
    with (ROOT / "table1.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    print("Dataset       Method    Variant    Log acc.  Paper acc.  Paper time")
    for row in rows:
        if row["archive"]:
            values = []
            for seed in range(3):
                lines = (ROOT / row["archive"] / f"{seed}.log").read_text(encoding="utf-8").splitlines()
                accuracies = [Decimal(line.split()[-1]) for line in lines
                              if ">> Global Model Test accuracy:" in line]
                expected = 500 if row["dataset"] == "cifar10" else 100
                if len(accuracies) != expected:
                    raise ValueError(f"Incomplete archived accuracy history in {row['archive']}/{seed}.log")
                values.append(mean(accuracies[-int(row["k"]):]))
            result = (100 * mean(values)).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
            expected = row["accuracy"] if row["status"] == "verified" else row["archive_accuracy"]
            if str(result) != expected:
                raise ValueError(f"Accuracy mismatch for {row['archive']}: {result}")
            accuracy = f"{result:.2f}"
        else:
            accuracy = "missing"
        print(f"{row['dataset']:13} {row['method']:9} {row['variant']:10} {accuracy:>8} "
              f"{row['accuracy']:>11} {row['time']:>11}")


def seed_everything(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def layer_scores(eligible, local_states, global_state):
    import torch
    from torch.nn import functional as F

    scores = {}
    for name in eligible:
        keys = [key for key in global_state if key.startswith(name + ".")]
        updates = torch.stack([
            torch.cat([(state[key].cpu() - global_state[key].cpu()).flatten() for key in keys])
            for state in local_states
        ])
        cosine = F.cosine_similarity(updates, updates.mean(dim=0), dim=1)
        disagreement = 1 - cosine[torch.isfinite(cosine)].mean().item()
        if disagreement > 0.001:
            scores[name] = disagreement
    return scores


def run(cfg, data_root, output, device_name):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Subset

    from dataset import DATASETS, load_dataset, partition
    from feedback import Feedback
    from model import MobileNetV2
    from train import METHODS, accuracy, train_client

    if cfg.dataset not in DATASETS or cfg.method not in METHODS or cfg.variant not in ("bp", "cos", "cos_asc"):
        raise ValueError("Unknown dataset, method, or variant")
    count = int(cfg.clients * cfg.sample_fraction)
    if count < 1 or count > cfg.clients or cfg.epochs < 1 or cfg.rounds < 1:
        raise ValueError("Invalid participation, local epoch count, or round count")
    if cfg.minimum_samples < cfg.batch_size:
        raise ValueError("The per-client minimum must cover at least one batch")

    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    seed_everything(cfg.seed)
    train_set, test_set = load_dataset(cfg.dataset, data_root)
    groups = partition(train_set, cfg.clients, cfg.beta, cfg.minimum_samples)
    clients = list(range(cfg.clients))
    schedule = [random.sample(clients, count) if count != cfg.clients else clients
                for _ in range(cfg.rounds)]
    loader_options = {"num_workers": cfg.num_workers, "pin_memory": device.type == "cuda"}
    loaders = [
        DataLoader(Subset(train_set, indices), batch_size=cfg.batch_size,
                   shuffle=True, drop_last=True, **loader_options)
        for indices in groups
    ]
    test_loader = DataLoader(test_set, batch_size=cfg.test_batch_size, **loader_options)
    global_model = MobileNetV2(train_set.channels, train_set.classes).to(device).eval()
    global_model.requires_grad_(False)
    client_template = copy.deepcopy(global_model).requires_grad_(True)
    models = [copy.deepcopy(client_template) for _ in clients]
    del client_template
    seed_everything(cfg.seed)

    eligible = [name for name, layer in global_model.named_modules()
                if isinstance(layer, (nn.Conv2d, nn.Linear))]
    scores = {}
    momentum = {key: torch.zeros_like(weight) for key, weight in global_model.state_dict().items()}
    lr = cfg.lr
    history = []

    run_dir = output / cfg.dataset / cfg.method / cfg.variant
    run_dir.mkdir(parents=True, exist_ok=True)
    log = run_dir / f"{cfg.seed}.log"
    logging.basicConfig(
        level=logging.INFO, format="%(message)s", handlers=[
            logging.FileHandler(log, mode="x", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    run_config = {key: value for key, value in vars(cfg).items() if key != "archived_settings"}
    log.with_suffix(".json").write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")
    for round_index, selected_clients in enumerate(schedule):
        started = perf_counter()
        logging.info("round:%d", round_index)
        choose = max if cfg.variant == "cos" else min
        selected_layer = choose(scores, key=scores.get) if scores else None
        if selected_layer:
            logging.info("Feedback layer: %s", selected_layer)
        global_state = global_model.state_dict()
        local_states, batch_counts, losses = [], [], []
        for client in selected_clients:
            model = models[client]
            previous_model = copy.deepcopy(model).requires_grad_(False).eval() if cfg.method == "moon" else None
            model.load_state_dict(global_state)
            original = None
            feedback = None
            if selected_layer:
                original = model.get_submodule(selected_layer)
                feedback = Feedback(original)
                model.set_submodule(selected_layer, feedback)
            loader = loaders[client]
            losses.append(train_client(
                model, global_model, previous_model, loader, feedback, cfg, lr, device,
            ))
            if selected_layer:
                model.set_submodule(selected_layer, original)
            local_states.append(model.state_dict())
            batch_counts.append(len(loader))

        if cfg.variant != "bp":
            scores = layer_scores(eligible, local_states, global_state)
        weights = [batches / sum(batch_counts) for batches in batch_counts]
        aggregate = {}
        for state, weight in zip(local_states, weights):
            for name, value in state.items():
                if name in aggregate:
                    aggregate[name] += value * weight
                else:
                    aggregate[name] = value * weight
        if cfg.method == "fedavgM":
            for name, value in aggregate.items():
                delta = value - global_state[name]
                momentum[name] = cfg.server_momentum * momentum[name] + (1 - cfg.server_momentum) * delta
                aggregate[name] = global_state[name] + momentum[name]
        global_model.load_state_dict(aggregate)
        logging.info("At round: %d, avg_loss: %.4f, lr: %.6f", round_index, mean(losses), lr)
        logging.info("Round training seconds: %.6f", perf_counter() - started)
        history.append(accuracy(global_model, test_loader, device))
        logging.info(">> Global Model Test accuracy: %.6f", history[-1])
        lr *= cfg.lr_decay

    for k in (10, 30, 50):
        logging.info("acc%d: %.10f", k, mean(history[-k:]))


def main():
    parser = argparse.ArgumentParser(description="Run or verify the Table 1 FLFA experiments.")
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--config", type=Path, help="Run configuration from logs/")
    command.add_argument("--table", action="store_true", help="Verify Table 1 accuracy from the archived logs")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--device")
    parser.add_argument("--dataset", choices=("cifar10", "fmnist", "bloodmnist", "organcmnist", "organsmnist", "pathmnist"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()
    if args.table:
        report_table()
        return
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if args.dataset and args.dataset != cfg["dataset"]:
        cfg.update(dataset=args.dataset, rounds=500 if args.dataset == "cifar10" else 100)
    for key in ("seed", "rounds", "epochs"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    run(argparse.Namespace(**cfg), args.data, args.output, args.device)


if __name__ == "__main__":
    main()
