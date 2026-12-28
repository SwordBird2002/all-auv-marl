# auv-marl

**MARL methods for controlling a team of autonomous underwater vehicles (AUVs) in Python.**

This repository contains implementations of five multi-agent reinforcement learning (MARL) algorithms for controlling a group of AUVs. Repository rule: **one file — one learning method**. Each method comes with line-by-line comments and a companion document containing the formulas and a "formula → where in the code" table.

## Table of Contents

- [Supported Methods](#supported-methods)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Running on Simulators](#running-on-simulators)
- [Webots and MATLAB Compatibility](#webots-and-matlab-compatibility)
- [QMIX Specifics](#qmix-specifics)
- [Run Artifacts](#run-artifacts)
- [Requirements](#requirements)
- [License](#license)

## Supported Methods

| Method      | Code                 | Formulas / code mapping     | Status |
|-------------|----------------------|-----------------------------|--------|
| SAC         | `auv_marl/sac.py`    | `docs/formulas_sac.md`      | done   |
| MAPPO       | `auv_marl/mappo.py`  | `docs/formulas_mappo.md`    | done   |
| MADDPG      | `auv_marl/maddpg.py` | `docs/formulas_maddpg.md`   | done   |
| MATD3 / TD3 | `auv_marl/td3.py`    | `docs/formulas_td3.md`      | done   |
| QMIX        | `auv_marl/qmix.py`   | `docs/formulas_qmix.md`     | done   |

> Graph-based MARL methods (Graph-MARL) are not included in the repository, at the customer's request.

Shared core (environments, network primitives, CLI): `auv_marl/core.py`.

## Repository Structure

```text
auv-marl/
├── auv_marl/
│   ├── core.py            shared core: Mock/Webots/MATLAB environment adapters, MLP, normalization, CLI
│   ├── sac.py             SAC          (one file — one method)
│   ├── mappo.py           MAPPO        (one file — one method)
│   ├── maddpg.py          MADDPG       (one file — one method)
│   ├── td3.py             MATD3 / TD3  (one file — one method)
│   └── qmix.py            QMIX         (one file — one method; discrete action adapter)
├── docs/
│   ├── formulas_sac.md    SAC formulas    + "formula → code lines" table
│   ├── formulas_mappo.md  MAPPO formulas  + "formula → code lines" table
│   ├── formulas_maddpg.md MADDPG formulas + "formula → code lines" table
│   ├── formulas_td3.md    MATD3 formulas  + "formula → code lines" table
│   └── formulas_qmix.md   QMIX formulas   + "formula → code lines" table
├── configs/
│   └── env.example.json   example Webots / MATLAB environment configuration
├── runs/                  run metrics (created automatically)
├── requirements.txt       numpy, torch; optional: matlabengine (MATLAB)
└── README.md
```

## Installation

```bash
git clone https://github.com/<your-username>/auv-marl.git
cd auv-marl

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

Optional (for the MATLAB environment):

```bash
pip install matlabengine
```

## Quick Start

Smoke test without simulators (`mock` environment):

```bash
python -m auv_marl.sac     --env mock --episodes 50 --max-steps 100
python -m auv_marl.mappo   --env mock --episodes 50 --max-steps 100 --steps-per-update 100
python -m auv_marl.maddpg  --env mock --episodes 50 --max-steps 100
python -m auv_marl.td3     --env mock --episodes 50 --max-steps 100
python -m auv_marl.qmix    --env mock --episodes 50 --max-steps 100
```

Quick MADDPG / TD3 training test with a small buffer threshold (by default, threshold = `batch_size` × horizon):

```bash
python -m auv_marl.maddpg --env mock --episodes 3 --max-steps 20 \
    --batch-size 8 --hidden 32 32 --warmup-steps 20 --update-every 10

python -m auv_marl.td3 --env mock --episodes 3 --max-steps 20 \
    --batch-size 8 --hidden 32 32 --warmup-steps 20 --update-every 10
```

Quick QMIX test (the batch is a number of episodes; when episodes ≥ `batch_size`, training starts immediately):

```bash
python -m auv_marl.qmix --env mock --episodes 6 --max-steps 20 \
    --batch-size 4 --rnn-hidden-dim 16
```

## Running on Simulators

### Webots

```bash
python -m auv_marl.sac     --env webots --config configs/env.example.json --episodes 100
python -m auv_marl.mappo   --env webots --config configs/env.example.json --episodes 100
python -m auv_marl.maddpg  --env webots --config configs/env.example.json --episodes 100
python -m auv_marl.td3     --env webots --config configs/env.example.json --episodes 100
python -m auv_marl.qmix    --env webots --config configs/env.example.json --episodes 100
```

### MATLAB

Requires the MATLAB Engine API for Python: `pip install matlabengine`.

```bash
python -m auv_marl.sac     --env matlab --config configs/env.example.json --episodes 100
python -m auv_marl.mappo   --env matlab --config configs/env.example.json --episodes 100
python -m auv_marl.maddpg  --env matlab --config configs/env.example.json --episodes 100
python -m auv_marl.td3     --env matlab --config configs/env.example.json --episodes 100
python -m auv_marl.qmix    --env matlab --config configs/env.example.json --episodes 100
```

## Webots and MATLAB Compatibility

- **Webots.** `WebotsEnv` (in `auv_marl/core.py`) launches the console `webots.exe --mode=fast --batch` with the AUV world and the bridge controller `SupervisedController`. Observations and actions are exchanged through atomically written JSON files. The controller is plugged in via the `controller_cls` string in the environment config.
- **MATLAB.** `MatlabEnv` (in `auv_marl/core.py`) calls the functions `auv_reset(n_agents, seed)` and `auv_step(actions)` through `matlab.engine`. Function names and the `.m` files directory are set in the config.

## QMIX Specifics

AUV environments have continuous actions, so QMIX works through the discrete adapter `DiscreteActionEnv` (in `auv_marl/core.py`):

- command grid: `make_action_grid(action_low, action_high, levels)`;
- by default `--discrete-levels 3` → K = 3³ = 27 actions per AUV;
- the number of levels is changed with the `--discrete-levels` flag.

## Run Artifacts

- Run summary: `runs/<method>/seed_<seed>/summary.json`.
- Model weights: the `--checkpoint path.pt` flag.

## Requirements

| Component    | Version | Required              |
|--------------|---------|-----------------------|
| Python       | 3.10+   | yes                   |
| numpy        | 1.24+   | yes                   |
| torch        | 2.x     | yes                   |
| matlabengine | —       | optional (MATLAB)     |
| Webots       | R2023+  | optional (Webots)     |

## License

MIT. See the [LICENSE](LICENSE) file.
