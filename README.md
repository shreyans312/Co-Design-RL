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

The repo includes a fixed-design PPO checkpoint at 6.6 kWp PV and 4.5 kWh battery. To train a fresh checkpoint, use a new output directory and update the checkpoint path in the joint training command.

```bash
python -u train_sb3_fixed_ppo.py runs/sb3_fixed_ppo_new \
  2>&1 | tee runs/sb3_fixed_ppo_new.log
```

Start joint training from that checkpoint.

```bash
python -u train_envpg.py --sb3-ppo --split-critic \
  --ppo-checkpoint runs/sb3_fixed_ppo_seed42/latest.zip \
  --ppo-extra nominal --warmup 0 \
  --perturbation-std 0.5 --output-directory runs/envpg_finite_week_seed42 \
  2>&1 | tee runs/envpg_finite_week_seed42.log
```

The fixed-design PPO run uses 2,688,000 hourly steps. The joint run defaults to 500 iterations, with 16 nominal PPO episodes and 24 perturbed critic episodes per iteration. PPO uses minibatches of 64 and four epochs per rollout. The building-specific split critic learns from sampled transitions. PPO and the design critic both use zero continuation at the end of each week during joint training.

### Experimental tariff critic

Add `--tariff-critic` to the joint command above and choose a fresh output directory. This replaces the split critic's immediate-cost MLP with a piecewise-affine regression fitted by L-BFGS on the same 24 perturbed weeks. The neural continuation head still uses TD. `cost_fit_rmse_chf` is in-sample hourly error. The fitted coefficients are stored in the critic checkpoint.

This is a building-specific structural prior: affine capacity charges, an import/export tariff hinge, capacity-scaled battery power, and saturating storage actions with a shared charge/discharge action scale per device. Coefficients are learned from observed costs. The head uses no simulator calls or derivative labels. Revisit the features if the tariffs, storage constraints, or observation encoding change. Rarely sampled action regimes can remain poorly identified.

Run `python -m unittest test_envpg_cost` for a synthetic known-slope check. `python evaluate_envpg_cost.py` compares the first warm-start update on identical samples, then reports a separate 64-week training-split diagnostic. This estimates **mean signed direct slope error** over a tapered Gaussian neighborhood in normalized design coordinates, correcting for the design-dependent action distribution. Week-level standard errors are conditional on the fit. Errors may cancel; this does not validate the exact nominal derivative, the policy term, or convergence.

### Experimental Taylor split critic

Use `--taylor-critic --gc-weight 1` with the joint command above and a fresh output directory. Use `--gc-weight 0` for Taylor alone. This replaces the immediate-cost head with a nominal value and a learned slope times the current-minus-future design in normalized units. Continuation still uses TD. This factorization assumes capacity-invariant encoded transitions at fixed action.

The regularizer uses cost residuals on existing perturbed transitions, corrected for the latent policy score and tapered at design bounds. It tests a constant and the ten state features. `gc_loss` is a cross product of two minibatch moment estimates and may be negative; `cost_mse` is the immediate prediction loss. Neither measures pointwise gradient accuracy. Run `python -m unittest test_envpg_taylor` for analytical checks.

Use `python evaluate_envpg_cost.py --taylor-checkpoints RUN/best_checkpoint.pt RUN/checkpoint.pt` for a matched GC ablation. It refits fresh Taylor critics with weights 0 and 1 on identical randomized samples at each frozen policy and design, then evaluates held-out residual moments.

### Orthogonal EnvPG (experimental)

See [O-EnvPG: estimator and proofs](ORTHOGONAL_ENVPG.md). In the joint command above, replace `--perturbation-std 0.5` with `--orthogonal-radius 0.04`, use `--warmup 20`, and choose a fresh output directory. The direct estimate is corrected before fitting the auxiliary networks; the policy score uses nominal finite-week returns.

For other environments, `orthogonal_envpg.py` provides `collect_pulse`, `estimate_design_gradient`, and `auxiliary_loss`. Supply environment callbacks and nominal policy-score rollouts. `python -m unittest test_orthogonal_envpg` exercises the general path with three design variables and design-dependent transitions.

## Baselines

```bash
python -u train_rl.py --model all --output-directory runs/mixture_baselines
python -u train_sb3_envpg.py fixed runs/sb3_ddpg_fixed_seed42
```

The mixture trainer runs `ddpg_lognormal`, `ddpg_lognormal_improved`, `ppo_gmm`, and `ppo_lognormal`. Pass a single model name for an individual run.

For a fixed-design PPO continuation using the joint collector, add `--fixed-ppo-design PV BATTERY` to the warm-start command with a fresh output directory. It runs 16 PPO weeks per iteration with zero week-end continuation and skips all EnvPG critic rollouts and updates.

See the [standalone SB3 DDPG guide](README_train_sb3_ddpg.md) and the [Cauz data experiment](experiments/cauz_2021/README.md) for those setups. For Windows CUDA experiments, use `run_cauz_cuda.ps1`.

## Logs and results

```bash
tail -n 20 -f runs/envpg_finite_week_seed42.log
python -m unittest test_envpg test_envpg_ppo
jupyter lab results_analysis.ipynb
```

Use a fresh output directory and log filename for each run. EnvPG saves the configuration, training CSV, final and validation-best checkpoints, and per-scenario final assessment. The notebook covers the mixture runs. Keep completed comparisons and their configurations together. When committing results, stage the specific run files you intend to publish.

## Saved baselines

The four mixture baselines under `runs/` each include a PyTorch `checkpoint.pt`. The fixed-design SB3 baselines under `runs/sb3_fixed_ppo_seed42/` and `runs/sb3_envpg_seed42/fixed/` include `latest.zip` and validation-selected `best.zip`. SB3 archives contain policy weights and can be loaded with the corresponding algorithm's `load()` method. Exploratory runs are kept locally.
