"""Fixed-design SB3 PPO comparison against the completed SB3 DDPG run."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import stable_baselines3 as sb3
import torch

from rl_config import PPO_CONFIG
from train_sb3_ddpg import EnergySystemEnv
from train_sb3_envpg import BLOCK, GAMMA, HOURS, INITIAL, episodes

SEED = 42
VALIDATION = range(1_000_042, 1_000_074)
ASSESSMENT = range(70_000_000, 70_000_320)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--iterations", type=int, default=500)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    torch.set_num_threads(1)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    training_seeds = np.random.default_rng(SEED).integers(0, 2**31 - 1, BLOCK // HOURS * args.iterations + 1)
    train = EnergySystemEnv(*INITIAL, seed=SEED, episode_seeds=training_seeds.tolist())
    val = EnergySystemEnv(*INITIAL, split="validation", seed=SEED)
    config = PPO_CONFIG["algorithm"]
    ppo = dict(n_steps=8 * HOURS, batch_size=config["minibatch_size"], n_epochs=config["epochs"],
               learning_rate=config["learning_rate"], gamma=GAMMA, gae_lambda=config["gae_lambda"],
               clip_range=config["clip_ratio"], vf_coef=config["value_coefficient"],
               ent_coef=config["entropy_coefficient"])
    model = sb3.PPO("MlpPolicy", train, seed=SEED, device="cpu", **ppo,
                    policy_kwargs={"net_arch": list(config["hidden_sizes"]), "activation_fn": torch.nn.Tanh})
    metadata = dict(design=INITIAL.tolist(), seed=SEED, dataset_seed=SEED, dataset="synthetic",
                    steps=args.iterations * BLOCK, ppo=ppo, hidden_sizes=config["hidden_sizes"],
                    validation_seed=VALIDATION.start, assessment_seed=ASSESSMENT.start,
                    ddpg_reference="runs/sb3_envpg_seed42/fixed", sb3=sb3.__version__, torch=str(torch.__version__))
    (out / "configuration.json").write_text(json.dumps(metadata, indent=2))

    best = float("inf")
    with (out / "training.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["iteration", "steps", "training_cost", "validation_cost", "charge_fraction", "discharge_fraction"])
        for iteration in range(args.iterations + 1):
            training_cost = ""
            if iteration:
                model.learn(BLOCK, reset_num_timesteps=False, log_interval=None)
                training_cost = -np.mean([a["r"] for a in list(model.ep_info_buffer)[-32:]])
            metrics = ["", "", ""]
            if iteration % 5 == 0 or iteration == args.iterations:
                costs, actions = episodes(model, val, INITIAL, VALIDATION)
                cost = costs.sum(1).mean()
                charge = np.mean(actions[:, :, 0] < -.05)
                discharge = np.mean(actions[:, :, 0] > .05)
                metrics = [cost, charge, discharge]
                print(f"{iteration}/{args.iterations} steps={model.num_timesteps} validation={cost:.3f} "
                      f"charge_requests={charge:.1%} discharge_requests={discharge:.1%}", flush=True)
                model.save(out / "latest")
                if cost < best:
                    best = cost
                    model.save(out / "best")
            writer.writerow([iteration, model.num_timesteps, training_cost, *metrics])
            file.flush()

    for label in ("latest", "best"):
        checkpoint = sb3.PPO.load(out / label, device="cpu")
        costs, _ = episodes(checkpoint, val, INITIAL, ASSESSMENT)
        weekly_costs = costs.sum(1)
        np.savetxt(out / f"assessment_{label}.csv", np.column_stack([list(ASSESSMENT), weekly_costs]),
                   delimiter=",", header="seed,cost_chf", comments="")
        print(f"{label} assessment: {weekly_costs.mean():.3f} CHF/week", flush=True)


if __name__ == "__main__":
    main()
