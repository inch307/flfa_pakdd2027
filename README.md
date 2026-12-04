# Federated Learning with Feedback Alignment

This repository contains the MobileNetV2 experiments for Table 1 across six datasets and eight federated learning algorithms.

## Run an experiment

Use Python 3.10 or 3.11. Install a CUDA build of PyTorch and torchvision compatible with your GPU if needed.

    python -m pip install -r requirements.txt
    python main.py --config logs/cifar10/fedavg/cos/0.json --device cuda:0

The data loaders download the dataset into `data/` on first use. Use `--data` to provide an existing dataset directory. New results are written under `runs/`. The device defaults to CUDA when available and CPU otherwise.
