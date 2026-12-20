# Co-Design-RL

Joint sizing and control of a building PV system and battery using a stochastic hourly simulator. The default dataset is synthetic 2026 data. One episode is 168 simulated hours.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p runs
```

The EnvPG experiments used SB3 2.9.0. To match the runtime when reusing a saved PPO checkpoint, run `python -m pip install "stable-baselines3==2.9.0"`.

## PPO + EnvPG

First train fixed-design PPO at 6.6 kWp PV and 4.5 kWh battery, or reuse an existing `latest.zip`.

```bash
python -u train_sb3_fixed_ppo.py runs/sb3_fixed_ppo_seed42 \
  2>&1 | tee runs/sb3_fixed_ppo_seed42.log
```

Start joint training from that checkpoint.

```bash
python -u train_envpg.py --sb3-ppo --split-critic \
  --ppo-checkpoint runs/sb3_fixed_ppo_seed42/latest.zip \
  --ppo-extra nominal --warmup 0 --common-design-eval \
  --perturbation-std 0.5 --output-directory runs/envpg_finite_week_seed42 \
  2>&1 | tee runs/envpg_finite_week_seed42.log
```

The fixed-design PPO run uses 2,688,000 hourly steps. The joint run defaults to 500 iterations, with 16 nominal PPO episodes and 24 perturbed critic episodes per iteration. PPO uses minibatches of 64 and four epochs per rollout. The building-specific split critic learns from sampled transitions. PPO and the design critic both use zero continuation at the end of each week during joint training.

## Baselines

```bash
python -u train_rl.py --model all --output-directory runs/mixture_baselines
python -u train_sb3_envpg.py fixed runs/sb3_ddpg_fixed_seed42
```

The mixture trainer runs `ddpg_lognormal`, `ddpg_lognormal_improved`, `ppo_gmm`, and `ppo_lognormal`. Pass a single model name for an individual run. The historical synthetic design sweep is in [references/synthetic_2026_frozen_ddpg_grid](references/synthetic_2026_frozen_ddpg_grid/).

See the [standalone SB3 DDPG guide](README_train_sb3_ddpg.md) and the [Cauz data experiment](experiments/cauz_2021/README.md) for those setups. On Windows, the legacy batch launchers under `runs/` use the active Python environment.

## Logs and results

```bash
tail -n 20 -f runs/envpg_finite_week_seed42.log
python -m unittest test_envpg test_envpg_ppo
jupyter lab results_analysis.ipynb
```

Use a fresh output directory and log filename for each run. EnvPG saves the configuration, training CSV, final and validation-best checkpoints, and per-scenario final assessment. The notebook covers the mixture runs. Keep completed comparisons and their configurations together. When committing results, stage the specific run files you intend to publish.
