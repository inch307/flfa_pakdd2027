import torch
from torch import nn
from torch.nn import functional as F


METHODS = ("fedavg", "fedprox", "moon", "fedavgM", "fedsol", "fedrs", "fedlc", "fedacg", "feddyn")


def local_objective(model, global_model, previous_model, loader, cfg, device):
    method = cfg.method
    if method in ("fedrs", "fedlc"):
        subset = loader.dataset
        labels = torch.as_tensor(subset.dataset.labels[subset.indices], device=device)
        counts = labels.bincount(minlength=subset.dataset.classes)
        if method == "fedrs":
            factors = torch.where(counts > 0, 1.0, cfg.restricted_strength)
            return lambda x, y: F.cross_entropy(model(x)[1] * factors, y)
        offset = cfg.calibration_temp * counts.float().pow(-0.25)
        return lambda x, y: F.cross_entropy(model(x)[1] - offset, y)

    if method == "fedprox":
        reference = tuple(global_model.parameters())

        def proximal(x, y):
            loss = F.cross_entropy(model(x)[1], y)
            penalty = sum(cfg.mu / 2 * (p - ref).norm().square()
                          for p, ref in zip(model.parameters(), reference))
            return loss + penalty

        return proximal

    if method == "moon":
        def contrastive(x, y):
            features, logits = model(x)
            with torch.no_grad():
                positive, _ = global_model(x)
                negative, _ = previous_model(x)
            similarities = torch.stack(
                (F.cosine_similarity(features, positive, dim=-1),
                 F.cosine_similarity(features, negative, dim=-1)),
                dim=1,
            ) / cfg.temperature
            labels = torch.zeros_like(y)
            return F.cross_entropy(logits, y) + cfg.mu * F.cross_entropy(similarities, labels)

        return contrastive

    if method == "fedacg":
        reference = tuple(global_model.parameters())

        def lookahead(x, y):
            loss = F.cross_entropy(model(x)[1], y)
            penalty = sum(torch.norm(p - ref).square()
                          for p, ref in zip(model.parameters(), reference))
            return loss + cfg.beta_acg / 2 * penalty

        return lookahead

    return lambda x, y: F.cross_entropy(model(x)[1], y)


def fedsol_step(model, global_model, optimizer, x, y, radius, batch_norms):
    with torch.no_grad():
        target = F.softmax(global_model(x)[1] / 3, dim=1)
    output = F.log_softmax(model(x)[1] / 3, dim=1)
    divergence = F.kl_div(output, target, reduction="batchmean")
    params = tuple(model.parameters())
    gradients = torch.autograd.grad(divergence, params)
    norm = torch.stack([grad.norm(p=2) for grad in gradients]).norm(p=2)
    scale = radius / (norm + 1e-12)

    with torch.no_grad():
        original = [param.clone() for param in params]
        for param, reference, grad in zip(params, global_model.parameters(), gradients):
            perturbation = F.normalize((param - reference).abs(), p=2, dim=0) * grad * scale
            param.add_(perturbation)
        for layer, _ in batch_norms:
            layer.momentum = 0

    try:
        loss = F.cross_entropy(model(x)[1], y)
        loss.backward()
    finally:
        with torch.no_grad():
            for param, old_value in zip(params, original):
                param.copy_(old_value)
            for layer, momentum in batch_norms:
                layer.momentum = momentum

    optimizer.step()
    return divergence.item() + loss.item()


def train_client(model, global_model, previous_model, loader, feedback, cfg, lr, device,
                 client_history=None):
    model.train()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay,
    )
    objective = local_objective(model, global_model, previous_model, loader, cfg, device)
    batch_norms = [
        (layer, layer.momentum) for layer in model.modules() if isinstance(layer, nn.BatchNorm2d)
    ] if cfg.method == "fedsol" else []
    if client_history is not None:
        reference = dict(global_model.named_parameters())
        correction = [(parameter, reference[name], client_history[name].to(device))
                      for name, parameter in model.named_parameters()]
    total = 0.0
    for _ in range(cfg.epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device, dtype=torch.long)
            optimizer.zero_grad()
            if cfg.method == "fedsol":
                total += fedsol_step(model, global_model, optimizer, x, y, cfg.rho, batch_norms)
            else:
                loss = objective(x, y)
                loss.backward()
                if client_history is not None:
                    with torch.no_grad():
                        for parameter, global_parameter, past in correction:
                            if parameter.grad is not None:
                                parameter.grad.sub_(past)
                                parameter.grad.add_(cfg.alpha_feddyn * (parameter - global_parameter))
                optimizer.step()
                total += loss.item()
            if feedback is not None:
                feedback.rescale()
    model.zero_grad()
    return total / (cfg.epochs * len(loader))


@torch.no_grad()
def accuracy(model, loader, device):
    model.eval()
    correct = 0
    for x, y in loader:
        prediction = model(x.to(device))[1].argmax(dim=1)
        correct += (prediction == y.to(device)).sum().item()
    return correct / len(loader.dataset)
