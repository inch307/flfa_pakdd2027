import argparse
import copy
import json
import logging
import random
from decimal import Decimal, ROUND_HALF_EVEN, ROUND_HALF_UP
from pathlib import Path
from statistics import mean, median
from time import perf_counter


ROOT = Path(__file__).resolve().parent
ROBUSTNESS_SETTINGS = {
    "resnet50": "ResNet-50",
    "shufflenet": "ShuffleNetV2",
    "mobilevit": "MobileViT",
    "beta_0.1": "Beta = 0.1",
    "200_clients": "200 clients",
    "15_local_epochs": "15 local epochs",
    "5_percent_participation": "5% participation",
}


def archived_accuracy(configs, last_rounds, rounding):
    scores = []
    reported = set()
    for config in configs:
        cfg = json.loads(config.read_text(encoding="utf-8"))
        log = config.with_suffix(".log")
        lines = log.read_text(encoding="utf-8").splitlines()
        rounds = [int(line.rsplit("round:", 1)[-1]) for line in lines
                  if line.rsplit(" ", 1)[-1].startswith("round:")]
        accuracies = [Decimal(line.split()[-1]) for line in lines
                      if ">> Global Model Test accuracy:" in line]
        if rounds != list(range(cfg["rounds"])) or len(accuracies) != len(rounds) or len(rounds) < last_rounds:
            raise ValueError(f"Incomplete round history in {log.relative_to(ROOT)}")
        scores.append(100 * mean(accuracies[-last_rounds:]))
        saved = cfg.get("archived_settings", {}).get("reported_accuracy")
        if saved is not None:
            reported.add(Decimal(saved))
    result = mean(scores)
    if reported:
        displayed = next(iter(reported))
        if len(reported) != 1 or abs(result - displayed) != Decimal(".005"):
            raise ValueError(f"Invalid rounding override for {configs[0].parent.relative_to(ROOT)}")
        return displayed
    return result.quantize(Decimal(".01"), rounding=rounding)


def report_table():
    logs = ROOT / "logs"
    groups = sorted(logs.glob("*/*/*/0.json"))
    if len(groups) != 96:
        raise ValueError(f"Expected 96 Table 1 cells, found {len(groups)}")
    print(f"{'Dataset':13} {'Method':9} {'Variant':10} {'Accuracy (%)':>12}")
    for config in groups:
        dataset, method, variant = config.parent.relative_to(logs).parts
        configs = [config.with_name(f"{seed}.json") for seed in range(3)]
        result = archived_accuracy(configs, 50 if dataset == "cifar10" else 10, ROUND_HALF_UP)
        print(f"{dataset:13} {method:9} {variant:10} {result:12.2f}")


def report_robustness():
    cells = {}
    log_count = 0
    logs = ROOT / "logs" / "robustness"
    groups = sorted({config.parent for config in logs.glob("*/*/*/*/*.json")})
    for group in groups:
        setting, dataset, method, variant = group.relative_to(logs).parts
        condition = "bp" if variant == "bp" else "flfa"
        configs = sorted(group.glob("*.json"))
        last_rounds = 50 if dataset == "cifar10" and setting not in ("shufflenet", "mobilevit") else 10
        pair = cells.setdefault((setting, dataset, method), {})
        if condition in pair:
            raise ValueError(f"Duplicate robustness cell for {group.relative_to(logs)}")
        pair[condition] = archived_accuracy(configs, last_rounds, ROUND_HALF_EVEN)
        log_count += len(configs)

    if log_count != 498 or len(cells) != 244 or any(set(pair) != {"bp", "flfa"} for pair in cells.values()):
        raise ValueError("Incomplete robustness or FedDyn archive")

    print(f"Verified {log_count} runs for {2 * len(cells)} reported accuracies.")
    print(f"{'Setting':18} {'Pairs':>6} {'Mean':>8} {'Median':>8} {'Min':>8} {'Max':>8}    (pp)")
    for setting, label in ROBUSTNESS_SETTINGS.items():
        gains = [pair["flfa"] - pair["bp"] for key, pair in cells.items() if key[0] == setting]
        stats = (mean(gains), median(gains), min(gains), max(gains))
        print(f"{label:18} {len(gains):6} " + " ".join(f"{value:+8.2f}" for value in stats))
    print("\nFedDyn       BP (%)  FLFA (%)")
    for (setting, dataset, _), pair in cells.items():
        if setting == "feddyn":
            print(f"{dataset:12} {pair['bp']:6.2f}  {pair['flfa']:8.2f}")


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
            torch.cat([(state[key] - global_state[key]).flatten() for key in keys])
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
    from model import build_model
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
    architecture = getattr(cfg, "model", "mobilenet")
    global_model = build_model(architecture, train_set.channels, train_set.classes).to(device).eval()
    global_model.requires_grad_(False)
    model = copy.deepcopy(global_model).requires_grad_(True)
    previous_models = {}
    previous_model = copy.deepcopy(global_model) if cfg.method == "moon" else None
    if previous_model is not None:
        initial_state = {name: value.to(device="cpu", copy=True)
                         for name, value in global_model.state_dict().items()}
    seed_everything(cfg.seed)

    eligible = [name for name, layer in global_model.named_modules()
                if isinstance(layer, (nn.Conv2d, nn.Linear))]
    feedback_selection = getattr(cfg, "feedback_selection", cfg.variant)
    if feedback_selection == "presampled":
        sampler = random.Random(cfg.seed)
        feedback_schedule = [sampler.choice(eligible) for _ in schedule]
    scores = {}
    momentum = {}
    client_histories = {}
    lr = cfg.lr
    history = []

    if getattr(cfg, "setting", None):
        output = output / "robustness" / cfg.setting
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
        if feedback_selection == "presampled":
            selected_layer = feedback_schedule[round_index]
        else:
            choose = max if feedback_selection == "cos" else min
            selected_layer = choose(scores, key=scores.get) if scores else None
        if selected_layer:
            logging.info("Feedback layer: %s", selected_layer)
        global_state = {name: value.cpu() for name, value in global_model.state_dict().items()}
        local_states, batch_counts, losses = [], [], []
        for client in selected_clients:
            if previous_model is not None:
                previous_model.load_state_dict(previous_models.get(client, initial_state))
            client_history = None
            if cfg.method == "feddyn":
                client_history = client_histories.get(client)
                if client_history is None:
                    client_history = {name: torch.zeros_like(global_state[name])
                                      for name, _ in global_model.named_parameters()}
                    client_histories[client] = client_history
            model.load_state_dict(global_state)
            original = None
            feedback = None
            if selected_layer:
                original = model.get_submodule(selected_layer)
                feedback = Feedback(original)
                model.set_submodule(selected_layer, feedback)
            loader = loaders[client]
            losses.append(train_client(
                model, global_model, previous_model, loader, feedback, cfg, lr, device, client_history,
            ))
            if selected_layer:
                model.set_submodule(selected_layer, original)
            state = {name: value.to(device="cpu", copy=True) for name, value in model.state_dict().items()}
            local_states.append(state)
            batch_counts.append(len(loader))
            if previous_model is not None:
                previous_models[client] = state
            if client_history is not None:
                for name, past in client_history.items():
                    past.sub_(cfg.alpha_feddyn * (state[name] - global_state[name]))

        if feedback_selection in ("cos", "cos_asc"):
            scores = layer_scores(eligible, local_states, global_state)
        weights = [batches / sum(batch_counts) for batches in batch_counts]
        aggregate = {}
        for state, weight in zip(local_states, weights):
            for name, value in state.items():
                if name in aggregate:
                    aggregate[name] += value * weight
                else:
                    aggregate[name] = value * weight
        if cfg.method == "feddyn":
            for name, _ in global_model.named_parameters():
                total = torch.zeros_like(global_state[name])
                for client in sorted(client_histories):
                    total.add_(client_histories[client][name])
                aggregate[name].sub_((1 / cfg.alpha_feddyn) * (total / cfg.clients))
        elif cfg.method == "fedavgM":
            for name, value in aggregate.items():
                delta = value - global_state[name]
                previous = momentum.get(name, 0)
                momentum[name] = cfg.server_momentum * previous + (1 - cfg.server_momentum) * delta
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
    parser = argparse.ArgumentParser(description="Run or verify the FLFA experiments.")
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--config", type=Path, help="Run configuration from logs/")
    command.add_argument("--table", action="store_true", help="Verify Table 1 accuracy from the archived logs")
    command.add_argument("--robustness", action="store_true", help="Recompute the robustness and FedDyn tables")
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
    if args.robustness:
        report_robustness()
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
