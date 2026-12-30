# Federated Packet Arrival Forecasting for OFDMA Resource Allocation

Code, configuration and results of the paper *Evaluating Federated Packet
Arrival Forecasting for OFDMA Resource Allocation Beyond Prediction Accuracy*.

Base stations (BSs) with finite buffers must decide how to share their resource
blocks (RBs) before the next packets arrive. This project asks whether
forecasting models trained with federated learning lead to fewer packet drops
than models trained on local data only, when both feed the same allocation
controller.

## Main findings

Change in packet drops relative to the local model, over 30 paired repetitions.
Negative values mean fewer drops.

| Forecasts used by the controller | Equal RBs | RBs proportional to traffic |
|---|---:|---:|
| FedAvg | +0.26% | **+7.20%** |
| FedAvg without its bias | −0.18% | +0.16% |
| Normalised FedAvg | −0.19% | +0.33% |
| Local, calibrated with the controller | **−2.62%** | **−3.04%** |
| Historical mean | +1.62% | +3.01% |
| No forecasts | +0.39% | +4.90% |
| Perfect forecast | −9.09% | −24.10% |

- The effect of FedAvg on drops follows the **bias** that it introduces, not its
  prediction error. Removing the bias removes the effect.
- Calibrating the forecasts with the controller reduces drops, although the
  prediction error increases.
- These gains are limited to weakly predictable traffic. With large buffers,
  the controller does as well without forecasts.

## How it works

1. **Training.** Each BS obtains a multilayer perceptron, trained either with
   FedAvg across three BSs or on its own data for the same number of epochs.
2. **Forecasting.** At the end of each transmission time interval (TTI), the BS
   forecasts the arrivals of the next three TTIs for each user.
3. **Allocation.** An integer linear programme assigns the RBs over this window,
   minimising drops first and queued packets second. It is solved exactly by
   enumeration, and only the decision for the next TTI is applied.

## Repository layout

| Path | Contents |
|---|---|
| `pytorchexample/` | Flower application: model, clients and server |
| `fl_downlink/` | Traffic, channel, forecasting, controllers and analysis |
| `fl_downlink/native/` | Exact enumeration in C, compiled on first use |
| `config/stage2/` | Experiment designs, declared before the recorded runs |
| `scripts/` | Command-line entry points |
| `notebooks/` | Development history, from the traffic model to the first controllers |
| `results/` | Stored outputs |
| `tests/` | Unit and integration tests |
| `docs/` | Installation, methodology and technical reports |

The results of the paper come from `scripts/stage2_scenarios.py`, with the design
in `config/stage2/eq40_scenarios_v1.json`. The other experiments are earlier
stages. Some of them, and part of `docs/`, use a previous formulation with energy
harvesting and a battery, which the paper does not include. The prefix `eq40`
refers to that formulation.

## Installation

The reference environment is Ubuntu on WSL2 with Python 3.11. The full
instructions are in [docs/installation.md](docs/installation.md).

```bash
sudo apt install -y git gcc curl
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc

git clone https://github.com/USUARIO/REPOSITORIO.git
cd REPOSITORIO
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -e .
uv pip install -r requirements/stage1-extras.txt
```

IBM ILOG CPLEX is optional. It is only used to check the enumeration.

## Reproducing the results

### From the stored outputs

This command rebuilds the tables from the stored drop counts in a few seconds,
without training any model:

```bash
python scripts/stage2_scenarios.py report
```

### From scratch

One scenario uses public measurements of three LTE base stations in Barcelona.
Download them next to this repository first:

```bash
git clone https://github.com/vperifan/Federated-Time-Series-Forecasting.git ../Federated-Time-Series-Forecasting
git -C ../Federated-Time-Series-Forecasting checkout 51b5e46cd60e5893f7e58a14ec500d0623a74f71
```

Then run every experiment into a new folder:

```bash
python scripts/stage2_scenarios.py all --out results/my_run              # with CPLEX
python scripts/stage2_scenarios.py all --out results/my_run --skip-check # without CPLEX
```

The complete run took less than three hours on an Intel Core i7-1355U. If it is
interrupted, the same command continues from what is finished. Use `--jobs` to
set the number of processes and `--seeds` to run only some repetitions.

Retraining may change the last digits of the model parameters from one processor
to another, so small differences in the drop counts are expected.

### Where each result is

All files are in `results/eq40_scenarios/`.

| Result in the paper | File |
|---|---|
| Comparison of the strategies | `report.txt`, blocks `main` |
| Effect of the bias | `report.txt`, rows `fedavg - bias` and `local + bias` |
| Constants added to the forecasts | `curve/main/synthetic/` |
| Results per base station | `stations.csv` |
| Limits of the results | `report.txt`, blocks `predictability`, `measured`, `longer window`, `large buffers` and `next TTI` |
| Transmission power and known channel | `report.txt`, blocks `low power` and `known channel` |
| Check against CPLEX and decision times | `verification/` |

In `report.txt`, the column `fewer than local %` has the opposite sign of the
paper: positive values mean fewer drops.

## Random seeds

Every experiment uses the same 30 dataset seeds. The second group had not been
used in any test before the design was declared.

| Group | Seeds |
|---|---|
| First | 7, 42, 123, 202, 777, 311, 418, 529, 634, 850, 956, 1061, 1168, 1285, 1391 |
| Confirmation | 3011, 3019, 3023, 3037, 3041, 3049, 3061, 3067, 3079, 3083, 3089, 3109, 3119, 3121, 3137 |

For the synthetic traffic, the FedAvg models of seeds 7, 42, 123, 202 and 777 were
trained with Flower. All other models were trained in process, with the same
client step, sample order and weighted average. On those five seeds, the
in-process FedAvg reproduced the forecasts of the Flower models to within 0.05
packets.

## Tests

```bash
python -m pytest tests/unit
```

The tests do not start Flower and do not need a CPLEX licence.

## Authors

Indigo Santos Tavares, Adrielly Santos Maranduba and Juno Vitorino Saraiva

Instituto Federal de Educação, Ciência e Tecnologia de Sergipe (IFS), Campus
Lagarto, Brazil

## Licence and acknowledgements

See [LICENSE](LICENSE). The Flower application was adapted from the PyTorch
quickstart example of [Flower](https://flower.ai). The Barcelona measurements
belong to their authors (Perifanis et al., *Computer Networks*, 2023) and are not
redistributed here.
