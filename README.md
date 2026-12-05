# Federated Learning with Feedback Alignment

Code and logs for Table 1, the robustness experiments, and the supplementary FedDyn results.

## Train one run

    python -m pip install -r requirements.txt
    python main.py --config logs/cifar10/fedavg/cos/0.json --device cuda:0
    python main.py --config logs/robustness/beta_0.1/cifar10/fedavg/cos_asc/0.json --device cuda:0

`--config` trains one run. Pick a JSON for the setting, dataset, algorithm, variant, and seed you want. For BP, use the JSON in the `bp/` folder. To try your own settings, copy a JSON, edit it, and pass its path to `--config`. Data go to `data/` and results go to `runs/` by default. Use `--output` to save a repeat run elsewhere.

## Recompute the tables

    python main.py --table
    python main.py --robustness

`--table` recalculates Table 1 accuracy. `--robustness` recalculates the robustness summary and FedDyn accuracy. Both read the archived logs without starting training.

## Archived runs

Filenames under `logs/` use the run seed.

- `.log` contains round-by-round accuracy and training loss.
- `.json` contains the configuration used to run the experiment.
- `.pkl` contains the saved numerical accuracy and loss histories and final summary metrics.

Three robustness text logs were incomplete. Their `.log` files were rebuilt from the full `.pkl` histories and are marked `saved_accuracy_history` in the paired JSON.