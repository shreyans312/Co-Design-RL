# Co-Design-RL Repository Architecture

This repository implements joint **hardware sizing** (PV capacity in kWp, stationary battery capacity in kWh) and **hourly control** (battery & EV charge/discharge) for a building energy system simulated over 168-hour (1-week) stochastic episodes.

## High-Level System Architecture

```mermaid
flowchart TB
    subgraph DataLayer["Data and Stochastic Simulator (stochastic-model/)"]
        direction TB
        CFG["config.py - System physics, EV params, CAPEX/OPEX"]
        DATA["data.py - Synthetic 2026 hourly PV, load, tariffs"]
        CAUZ_PREP["prepare_cauz_dataset.py - cauz_building_2021_reconstructed.csv to cauz_dataset.csv"]
        CAUZ_MOD["cauz_model.py + cauz_model_params.json - Fitted stochastic Cauz generator"]
        STOCH["stochastic.py - Weekly episode and EV visit sampler"]
        SIM["simulator.py - EnergySystemSimulator (1-hour steps, 168 steps per episode, cost in CHF)"]

        CFG --> STOCH
        CFG --> SIM
        DATA --> STOCH
        STOCH --> SIM
    end

    subgraph CoreRL["Core RL and Design Modules"]
        direction TB
        RLCFG["rl_config.py - COMMON_CONFIG and VARIANTS (ppo_gmm, ppo_lognormal, ddpg_lognormal, ddpg_lognormal_improved)"]
        DIST["design_distributions.py - DesignMixture (Gaussian / Log-Normal)"]
        ALGO["rl_algorithms.py - StateEncoder (11-dim), PPOAgent, DDPGAgent, ReplayBuffer"]

        RLCFG --> DIST
        RLCFG --> ALGO
    end

    subgraph Trainers["Training Pipelines"]
        direction TB
        TR_MIX["train_rl.py (CoDesignTrainer) - Mixture-based co-design"]
        TR_FIX["train_fixed_design.py - Fixed-design custom PPO"]
        PS_CUDA["run_cauz_cuda.ps1 - Windows CUDA batch launcher"]

        TR_ENVPG["train_envpg.py (EnvPG, SplitCritic) - Continuous design-gradient co-design"]
        ENVPG_PPO["envpg_ppo.py - SB3 PPO rollout bridge"]

        TR_SB3_DDPG["train_sb3_ddpg.py - EnergySystemEnv + DDPGSplitLR"]
        TR_SB3_ENVPG["train_sb3_envpg.py - Fixed or finite-diff hybrid DDPG"]
        TR_SB3_PPO["train_sb3_fixed_ppo.py - Fixed-design SB3 PPO"]

        PS_CUDA --> TR_MIX
        TR_FIX --> TR_MIX
        ENVPG_PPO --> TR_ENVPG
        TR_SB3_DDPG --> TR_SB3_ENVPG
        TR_SB3_DDPG --> TR_SB3_PPO
        TR_SB3_ENVPG --> TR_SB3_PPO
        TR_SB3_PPO -.->|optional warm-start checkpoint| TR_ENVPG
    end

    subgraph OutputsEval["Evaluation, Outputs and Analysis"]
        direction TB
        RUNS["runs/ - Checkpoints (.pt / .zip), training.csv, configs"]
        EVAL["evaluate_ddpg_candidates.py and evaluate_fixed_checkpoints.py"]
        TESTS["Unit Tests - test_rl.py, test_ddpg_*.py, test_envpg*.py"]
        NB["Analysis Notebooks - results_analysis.ipynb, fixed_design_*.ipynb"]

        RUNS --> EVAL
        RUNS --> NB
    end

    SIM --> Trainers
    CAUZ_PREP -->|reconstructed CSV| TR_MIX
    CAUZ_PREP -->|reconstructed CSV| TR_SB3_DDPG
    CAUZ_MOD -->|fitted generator| TR_SB3_DDPG
    CoreRL --> Trainers
    Trainers --> RUNS
    TR_MIX --> EVAL
```

The default inputs are synthetic 2026 hourly data. `train_rl.py` and standalone `train_sb3_ddpg.py` can also load the reconstructed Cauz CSV. Standalone SB3 DDPG additionally exposes the fitted Cauz generator. `train_envpg.py` and the SB3 fixed-PPO and fixed/hybrid DDPG runners use synthetic 2026 data.

## Co-Design Training Approaches

The codebase includes mixture and EnvPG co-design, alongside fixed-design controllers and a finite-difference DDPG hybrid.

```mermaid
flowchart LR
    subgraph A["1. Mixture Co-Design (train_rl.py)"]
        direction TB
        A1["DesignMixture (Gaussian / Log-Normal components)"] -->|"sample design"| A2["EnergySystemSimulator (168h episode rollouts)"]
        A2 -->|"transitions"| A3["PPOAgent / DDPGAgent (11-dim StateEncoder)"]
        A3 -->|"actions in [-1, 1]^2"| A2
        A2 -->|"episode return / frozen-actor score"| A1
    end

    subgraph B["2. EnvPG Co-Design (train_envpg.py + envpg_ppo.py)"]
        direction TB
        B1["Normalized PV and battery design within positive capacity bounds"] -->|"nominal and perturbed rollouts"| B2["EnergySystemSimulator (168h episode rollouts)"]
        B2 -->|"transitions"| B3["Stochastic SB3 PPO and two-copy SplitCritic"]
        B3 -->|"learned direct cost gradient + policy score term"| B1
    end

    subgraph C["3. SB3 Fixed and Hybrid Baselines (train_sb3_*.py)"]
        direction TB
        C1["EnergySystemEnv (Gymnasium, fixed PV and Battery per block)"] -->|"11-dim obs, reward"| C2["SB3 DDPGSplitLR / PPO"]
        C2 -->|"actions"| C1
        C1 -.->|"hybrid mode: finite-diff gradients (train_sb3_envpg.py)"| C1
    end
```

The EnvPG diagram shows the model-free SB3 PPO with split critic path. The critic receives 10 state features, the action, and separate current and future copies of the design. SB3 PPO uses 12 inputs from scratch, including the two design variables. Warm-starting from the fixed-design PPO checkpoint maps the state and design to the checkpoint's 11-input layout. During joint training, PPO and the EnvPG critic both assign zero continuation after hour 168. The separate `--replay-direct` option uses simulator replay and is mutually exclusive with `--split-critic`.

## Module Summary

| Area | Files | Responsibility |
|---|---|---|
| **Simulator & Data** | [`stochastic-model/config.py`](stochastic-model/config.py), [`data.py`](stochastic-model/data.py), [`stochastic.py`](stochastic-model/stochastic.py), [`simulator.py`](stochastic-model/simulator.py) | Physical bounds, annualized CAPEX/OPEX economics, synthetic 2026 profile generation, stochastic EV schedules, and hourly step simulation. |
| **Cauz 2021 Data** | [`stochastic-model/prepare_cauz_dataset.py`](stochastic-model/prepare_cauz_dataset.py), [`cauz_model.py`](stochastic-model/cauz_model.py) | Converts reconstructed 2021 building data into `cauz_dataset.csv` and provides an AR(1)-copula stochastic generator (`cauz_model_params.json`). |
| **RL Core** | [`rl_config.py`](rl_config.py), [`design_distributions.py`](design_distributions.py), [`rl_algorithms.py`](rl_algorithms.py) | Experiment presets (`VARIANTS`), parameterized mixture distributions over designs (`DesignMixture`), `StateEncoder`, custom `PPOAgent`, and `DDPGAgent`. |
| **Training Scripts** | [`train_rl.py`](train_rl.py), [`train_fixed_design.py`](train_fixed_design.py), [`train_envpg.py`](train_envpg.py), [`envpg_ppo.py`](envpg_ppo.py), [`train_sb3_ddpg.py`](train_sb3_ddpg.py), [`train_sb3_envpg.py`](train_sb3_envpg.py), [`train_sb3_fixed_ppo.py`](train_sb3_fixed_ppo.py) | CLI entry points for mixture co-design, EnvPG gradient-based co-design, and Stable-Baselines3 fixed/hybrid baselines. `envpg_ppo.py` supplies the PPO rollout bridge. |
| **Eval & Tooling** | [`evaluate_ddpg_candidates.py`](evaluate_ddpg_candidates.py), [`evaluate_fixed_checkpoints.py`](evaluate_fixed_checkpoints.py), [`run_cauz_cuda.ps1`](run_cauz_cuda.ps1) | Post-training candidate/checkpoint evaluation and CUDA batch orchestration. |
| **Tests & Notebooks** | [`test_rl.py`](test_rl.py), [`test_ddpg_training.py`](test_ddpg_training.py), [`test_ddpg_candidates.py`](test_ddpg_candidates.py), [`test_envpg.py`](test_envpg.py), [`test_envpg_ppo.py`](test_envpg_ppo.py), [`results_analysis.ipynb`](results_analysis.ipynb), [`fixed_design_analysis.ipynb`](fixed_design_analysis.ipynb), [`fixed_design_convergence.ipynb`](fixed_design_convergence.ipynb) | Unit test suites for simulator, RL updates, and EnvPG/PPO integration, plus Jupyter notebooks for plotting results in `runs/`. |

`results_analysis.ipynb` loads the retained mixture results in `runs/`. The two fixed-design notebooks use historical custom PPO runs, sweeps, and ablations. A fresh clone needs those artifacts or equivalent reruns to execute those notebooks in full.
