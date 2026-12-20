"""Matched SB3 control and simulator-assisted deterministic design optimisation."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import stable_baselines3 as sb3
import torch
from stable_baselines3.common.noise import NormalActionNoise

from train_sb3_ddpg import DDPGSplitLR, EnergySystemEnv, EnergySystemSimulator

BOUNDS = np.array([12., 20.])
INITIAL = np.array([6.6, 4.5])
HOURS = 168
BLOCK = 32 * HOURS
GAMMA = .99
WEIGHTS = GAMMA ** np.arange(HOURS)
WEIGHTS /= WEIGHTS.sum()


def set_design(env, x):
    env.system_config["design"].update(pv_capacity_kwp=float(x[0]), battery_capacity_kwh=float(x[1]))
    env.design = np.asarray(x, dtype=np.float32)
    env.simulator = EnergySystemSimulator(env.system_config)


def episodes(model, env, x, seeds, replay=None):
    set_design(env, x)
    env.episode_seeds = list(seeds)
    env._episode_count = 0
    costs = np.empty((len(seeds), HOURS))
    actions = np.empty((*costs.shape, 2), np.float32)
    for i in range(len(seeds)):
        state, _ = env.reset()
        for t in range(HOURS):
            action = model.predict(state, deterministic=True)[0] if replay is None else replay[i, t]
            actions[i, t] = action
            state, reward, end, truncated, _ = env.step(action)
            if (end or truncated) != (t == HOURS - 1):
                raise RuntimeError("Unexpected episode length")
            costs[i, t] = -reward
    return costs, actions


def gradients(model, probe, x, seeds, h=.05):
    # Matched finite differences with and without a policy response
    _, actions = episodes(model, probe, x, seeds)
    direct, total = [], []
    for axis in range(2):
        low, high = x.copy(), x.copy()
        low[axis] = max(.01, x[axis] - h)
        high[axis] = min(BOUNDS[axis], x[axis] + h)
        width = (high[axis] - low[axis]) / BOUNDS[axis]
        for replay, result in ((actions, direct), (None, total)):
            plus, _ = episodes(model, probe, high, seeds, replay)
            minus, _ = episodes(model, probe, low, seeds, replay)
            result.append(((plus - minus) * WEIGHTS).sum(1).mean() / width)
    return np.array(direct), np.array(total)


def controller(env):
    return DDPGSplitLR("MlpPolicy", env, seed=42, device="cpu", gamma=GAMMA,
                       actor_learning_rate=1e-4, critic_learning_rate=1e-3,
                       learning_starts=512, buffer_size=100000, batch_size=256, tau=.005,
                       action_noise=NormalActionNoise(np.zeros(2), .2 * np.ones(2)),
                       policy_kwargs={"net_arch": [256, 256]})


def learn_block(model, env, x, steps=BLOCK):
    # SB3 auto-resets at the horizon, so discard that observation when the design changes
    if not np.array_equal(env.design, x.astype(np.float32)):
        if env.episode_seeds is not None:
            env._episode_count -= 1
        set_design(env, x)
        model.set_env(env, force_reset=True)
    model.learn(total_timesteps=steps, reset_num_timesteps=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fixed", "hybrid"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    env, probe, val = [EnergySystemEnv(*INITIAL, split=s, seed=42) for s in ("train", "train", "validation")]
    env.episode_seeds = np.random.default_rng(42).integers(0, 2**31-1, size=16001).tolist()
    model = controller(env)
    z = torch.nn.Parameter(torch.tensor(INITIAL / BOUNDS))
    opt = torch.optim.Adam([z], lr=.01)
    settings = dict(mode=args.mode, steps=500*BLOCK, seed=42, data_seed=42, dataset="synthetic",
                    initial=INITIAL.tolist(), gamma=GAMMA, warmup_blocks=25, design_lr=.01,
                    validation_seed=1000042, assessment_seed=70000000, perturbation=.05,
                    extra_training_episodes_per_update=72 if args.mode=="hybrid" else 0,
                    torch=str(torch.__version__), sb3=sb3.__version__)
    (out/"configuration.json").write_text(json.dumps(settings, indent=2))
    best = np.inf
    x = INITIAL.copy()
    with (out/"training.csv").open("x", newline="") as file:
        log = csv.writer(file)
        log.writerow(["iteration","steps","pv","battery","training_cost","validation_cost",
                      "direct_pv","direct_battery","policy_pv","policy_battery","total_pv","total_battery",
                      "next_pv","next_battery"])
        for k in range(501):
            train_cost = ""
            if k:
                learn_block(model, env, x)
                train_cost = -np.mean([a["r"] for a in list(model.ep_info_buffer)[-32:]])
            cost = ""
            if k % 5 == 0:
                costs, _ = episodes(model, val, x, range(1000042, 1000074))
                cost = costs.sum(1).mean()
                print(f"{k}/500 steps={model.num_timesteps} PV={x[0]:.3f} battery={x[1]:.3f} validation={cost:.3f}", flush=True)
                model.evaluated_design = x.tolist()
                model.save(out/"latest")
                if cost < best:
                    best = cost
                    model.save(out/"best")
            diag = [""] * 6
            if args.mode == "hybrid" and 25 <= k < 500:
                start = 90000000 + 8*k
                direct, total = gradients(model, probe, x, range(start, start+8))
                diag = [*direct, *(total-direct), *total]
                opt.zero_grad()
                z.grad = torch.tensor(total)
                torch.nn.utils.clip_grad_norm_([z], .5, error_if_nonfinite=True)
                opt.step()
                with torch.no_grad():
                    z.copy_(z.clamp(max=1).maximum(torch.tensor(.01/BOUNDS)))
            next_x = z.detach().numpy() * BOUNDS
            log.writerow([k, model.num_timesteps, *x, train_cost, cost, *diag, *next_x])
            file.flush()
            x = next_x
    seeds = range(70000000, 70000320)
    costs, _ = episodes(model, val, x, seeds)
    np.savetxt(out/"assessment.csv", np.column_stack([list(seeds),costs.sum(1)]),
               delimiter=",", header="seed,cost_chf", comments="")
    print("Final assessment", costs.sum(1).mean(), flush=True)


if __name__ == "__main__":
    main()
