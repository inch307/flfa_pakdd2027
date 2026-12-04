# Federated Learning with Feedback Alignment

This repository contains the MobileNetV2 experiments for Table 1 across six datasets and eight federated learning algorithms. The configurations select backpropagation, FLFA with the largest directional disagreement, or FLFA with the smallest eligible disagreement. FLFA rescales the selected layer's feedback weights to match the local weights' output-filter \(L_2\) norms after each local optimizer step.

The supported algorithms are FedAvg, FedProx, MOON, FedAvgM, FedSOL, FedRS, FedLC, and FedACG. `train.py` contains the client objectives and both steps of the FedSOL update. `main.py` handles aggregation and FedAvgM server momentum. `feedback.py` contains the FLFA backward pass and rescaling used with each algorithm.

## Run an experiment

Use Python 3.10 or 3.11. Install a CUDA build of PyTorch and torchvision compatible with your GPU if needed.

    python -m pip install -r requirements.txt
    python main.py --config logs/cifar10/fedavg/cos/0.json --device cuda:0

The data loaders download the dataset into `data/` on first use. Use `--data` to provide an existing dataset directory. New results are written under `runs/`. The device defaults to CUDA when available and CPU otherwise.

For a short end-to-end check, add `--rounds 2 --epochs 1 --output runs/smoke`.

## Table 1 archive

    python main.py --table

Each archived triplet contains seeds 0, 1 and 2. The table averages the last 50 round accuracies for CIFAR-10 and the last 10 for the other datasets, then averages across seeds. The archived logs retain the training and accuracy metrics, selected layers, and elapsed minutes from the first logged round. `table1.csv` records the relative training times as reported in the paper. The minute-resolution timestamps in the logs do not determine those training-time ratios.

The archive contains three runs for each of the 96 Table 1 configurations. The logs match 94 accuracy values to the reported precision. For the BloodMNIST and OrganCMNIST FedAvg baselines, seed 0 is a rerun with the compact runner and seeds 1 and 2 come from the original archive. The recomputed means are 59.85% and 68.74%. The original manuscript reports 59.26% and 66.78%. `table1.csv` records both values and marks these rows `rerun_seed0`. The reruns record per-round training seconds on the rerun server.

The compact runner keeps the Table 1 training paths and evaluates the standard test set. The archived CIFAR-10 FedAvg FLFA seed-0 run also evaluated CIFAR-10.1. Its standard CIFAR-10 accuracy history is included. Optional diagnostics and evaluation passes can affect random-number consumption when reproducing historic trajectories. Some FedAvgM configurations used the `fedavg` label with server momentum. The `archived_settings` fields record these differences where applicable. The reference FedACG routine took its lookahead snapshot from the current global model before local training, a convention preserved by the runner.
