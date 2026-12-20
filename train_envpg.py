"""Continuous-action PV adaptation of EnvPG (arXiv:2607.12590v2)."""

import argparse
from copy import deepcopy
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rl_algorithms import StateEncoder, _mlp, _squashed_log_prob
from rl_config import COMMON_CONFIG
from train_rl import (
    EnergySystemSimulator, build_system_config, generate_episode_scenario,
    get_default_config, load_experiment_dataset,
)


BOUNDS = np.array([12.0, 20.0])
LEARNING_RATES = dict(actor=3e-4, critic=1e-4, design=1e-2)
COMMON_DESIGNS = ((7.5, 4.5), (7.5, 12.0), (7.5, 20.0))
COMMON_EVAL_SEED = 72_000_000
COMMON_EVAL_COUNT = 32
COMMON_EVAL_INTERVAL = 50
REFERENCE = "https://github.com/asrivastava93/paper-envpg-implementation/tree/6af12665d3c02e7712550bbc15c4867046111cfa"


class SplitCritic(nn.Module):
    """Fractional SOC transitions depend on state and action alone at positive capacities."""
    def __init__(self):
        super().__init__()
        self.cost = _mlp(14, (128, 128), 1, "relu")
        self.continuation = _mlp(14, (128, 128), 1, "tanh")

    def parts(self, state, action, current, future):
        immediate = self.cost(torch.cat((state, action, current), -1))
        remaining = self.continuation(torch.cat((state, action, future), -1))
        return immediate.squeeze(-1), remaining.squeeze(-1)

    def forward(self, inputs):
        immediate, remaining = self.parts(*inputs.split((10, 2, 2, 2), dim=-1))
        return (immediate + remaining).unsqueeze(-1)


class EnvPG:
    def __init__(self, system, data, seed, gamma, use_ppo=False, split_critic=False, ppo_extra="none", ppo_checkpoint=None, perturbation_std=0.5):
        self.system, self.data, self.gamma = system, data, gamma
        self.encoder = StateEncoder(system, COMMON_CONFIG)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.ppo_extra = ppo_extra
        self.ppo_checkpoint = ppo_checkpoint
        self.perturbation_std = perturbation_std
        self.capacity_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
        self.ppo = None
        if use_ppo:
            from envpg_ppo import make_ppo
            ppo_episodes = 8 if ppo_extra == "none" else 16
            self.ppo = make_ppo(seed, gamma, system["simulation"]["episode_hours"], ppo_episodes, ppo_checkpoint)
            self.actor = self.ppo.policy
        else:
            self.actor = _mlp(12, (128, 128), 4, "tanh")
        self.split_critic = split_critic
        self.critic = SplitCritic() if split_critic else _mlp(16, (128, 128), 1, "tanh")
        self.target = deepcopy(self.critic).requires_grad_(False)
        initial = system["design"]
        self.design = nn.Parameter(torch.tensor(
            [initial["pv_capacity_kwp"], initial["battery_capacity_kwh"]], dtype=torch.float32
        ) / torch.tensor(BOUNDS, dtype=torch.float32))
        self.optimizers = {
            "actor": self.actor.optimizer if use_ppo else torch.optim.Adam(self.actor.parameters(), lr=LEARNING_RATES["actor"]),
            "critic": torch.optim.Adam(self.critic.parameters(), lr=LEARNING_RATES["critic"]),
            "design": torch.optim.Adam([self.design], lr=LEARNING_RATES["design"]),
        }

    def policy(self, state, design):
        if self.ppo is not None:
            from envpg_ppo import distribution
            return distribution(self.ppo, torch.cat((state, design), dim=-1))
        mean, log_std = self.actor(torch.cat((state, design), dim=-1)).chunk(2, dim=-1)
        return torch.distributions.Normal(mean, log_std.clamp(-5, 1).exp())

    def bounded_action(self, latent):
        return latent.clamp(-1, 1) if self.ppo_checkpoint else latent.tanh()

    @staticmethod
    def q(network, state, action, current, future):
        return network(torch.cat((state, action, current, future), dim=-1)).squeeze(-1)

    def features(self, sim, state):
        # Hold physical state coordinates fixed when differentiating either design input
        encoded = self.encoder.encode(state, BOUNDS)
        encoded[3] = sim.episode_data.iloc[sim.current_step]["pv_per_kwp"]
        encoded[2] = state["battery_soc_kwh"] / state["battery_capacity_kwh"]
        progress = sim.current_step / len(sim.episode_data)
        return np.array([*encoded[:9], progress], dtype=np.float32)

    @torch.no_grad()
    def rollout(self, design, seed, split="train", perturb=False, replay=None):
        capacities = design.numpy() * BOUNDS
        config = build_system_config(self.system, capacities)
        scenario = generate_episode_scenario(self.data, config, split=split, seed=seed)
        simulator = EnergySystemSimulator(config)
        state = simulator.reset(scenario)
        transitions = []
        while not simulator.done:
            features = self.features(simulator, state)
            current = design
            if perturb:
                # Local Gaussian perturbation in physical capacity units
                current = torch.as_tensor(
                    np.clip(capacities + self.rng.normal(0, self.perturbation_std, size=2), 0.01, BOUNDS) / BOUNDS,
                    dtype=torch.float32,
                )
                simulator.config["design"]["pv_capacity_kwp"], simulator.config["design"]["battery_capacity_kwh"] = (
                    current.numpy() * BOUNDS
                )
                fraction = state["battery_soc_kwh"] / state["battery_capacity_kwh"]
                simulator.battery_soc_kwh = fraction * simulator.config["design"]["battery_capacity_kwh"]
            if replay is None:
                policy = self.policy(torch.from_numpy(features), current)
                latent = policy.sample() if split == "train" else policy.mean
            else:
                latent = torch.from_numpy(replay[simulator.current_step])
            action = self.bounded_action(latent)
            state, reward, done, _ = simulator.step(action.numpy())
            if split == "train":
                following = np.zeros_like(features) if done else self.features(simulator, state)
                transitions.append(np.concatenate((
                    features, latent.numpy(), current.numpy(), following, [-reward, float(done)]
                )))
        return simulator.cumulative_cost_chf, np.array(transitions, dtype=np.float32)

    @torch.no_grad()
    def replay_gradient(self, nominal, first_seed, delta=0.05):
        # With invariant transitions the expected direct entropy score is zero
        # Replay only physical costs and keep the soft Q in the policy term
        weights = self.gamma ** np.arange(nominal.shape[1])
        gradient = []
        for axis in range(2):
            values = []
            positions = []
            for direction in (-1, 1):
                trial = self.design.detach().clone()
                trial[axis] = (trial[axis] + direction * delta / BOUNDS[axis]).clamp(0.01 / BOUNDS[axis], 1)
                positions.append(float(trial[axis]))
                costs = []
                for i, episode in enumerate(nominal):
                    _, trace = self.rollout(trial, first_seed + i, replay=episode[:, 10:12])
                    if not np.allclose(trace[:, :10], episode[:, :10], atol=2e-6, rtol=0):
                        raise RuntimeError("Fixed-action replay changed state coordinates")
                    costs.append(np.average(trace[:, -2], weights=weights))
                values.append(np.mean(costs))
            gradient.append((values[1] - values[0]) / (positions[1] - positions[0]))
        return self.design.new_tensor(gradient)

    def step(self, name, loss, parameters):
        self.optimizers[name].zero_grad()
        loss.backward()
        norm = nn.utils.clip_grad_norm_(parameters, 0.5, error_if_nonfinite=True)
        self.optimizers[name].step()
        return float(norm)

    def extra_actor_rollouts(self, design, first_seed):
        if self.ppo_extra == "none":
            raise ValueError("Extra PPO rollouts are disabled")
        trajectories, costs, batteries = [], [], []
        for i in range(8):
            candidate = design.clone()
            if self.ppo_extra in ("battery", "large-battery"):
                minimum = 10.0 if self.ppo_extra == "large-battery" and i >= 4 else 0.01
                candidate[1] = self.capacity_rng.uniform(minimum, BOUNDS[1]) / BOUNDS[1]
            cost, trace = self.rollout(candidate, first_seed + i)
            trajectories.append(trace)
            costs.append(cost)
            batteries.append(float(candidate[1]) * BOUNDS[1])
        return np.stack(trajectories), costs, batteries

    def log_density(self, normal, latent):
        if self.ppo_checkpoint:
            # Score of the underlying Gaussian sample before deterministic clipping
            return normal.log_prob(latent).sum(-1)
        if self.ppo is None:
            return _squashed_log_prob(normal, latent)
        from envpg_ppo import bounded_log_prob
        return bounded_log_prob(normal.log_prob(latent).sum(-1), latent)

    def update(self, perturbed, nominal, alpha, critic_steps, update_design, direct=None, actor_extra=None):
        if self.split_critic and direct is not None:
            raise ValueError("Split critic learns both terms from sampled transitions")
        design = self.design.detach().clone()
        transitions = torch.from_numpy(perturbed.reshape(-1, 26))
        losses = []
        for _ in range(critic_steps):
            batch = transitions[torch.randint(len(transitions), (512,))]
            state, latent, current, successor, cost, terminal = batch.split((10, 2, 2, 10, 1, 1), dim=-1)
            future = design.expand_as(current)
            with torch.no_grad():
                log_prob = self.log_density(self.policy(state, current), latent)
                next_policy = self.policy(successor, future)
                next_latent = next_policy.sample((4,))
                next_q = self.q(self.target, successor.expand(4, -1, -1), self.bounded_action(next_latent),
                                future.expand(4, -1, -1), future.expand(4, -1, -1))
                if self.split_critic:
                    next_q = next_q + alpha * self.log_density(next_policy, next_latent)
                continuation = self.gamma * (1 - terminal[:, 0]) * next_q.mean(dim=0)
            if self.split_critic:
                immediate, remaining = self.critic.parts(state, self.bounded_action(latent), current, future)
                loss = (immediate - cost[:, 0]).square().mean() + (remaining - continuation).square().mean()
            else:
                prediction = self.q(self.critic, state, self.bounded_action(latent), current, future)
                target = cost[:, 0] + alpha * log_prob + continuation
                loss = (prediction - target).square().mean()
            self.step("critic", loss, self.critic.parameters())
            losses.append(float(loss.detach()))
            with torch.no_grad():
                for old, new in zip(self.target.parameters(), self.critic.parameters()):
                    old.lerp_(new, 0.005)

        trajectory = torch.from_numpy(nominal)
        weights = (self.gamma ** torch.arange(trajectory.shape[1])).repeat(len(trajectory))
        flat = trajectory.flatten(0, 1)
        state, latent = flat[:, :10], flat[:, 10:12]
        future = design.expand(len(state), -1)
        with torch.no_grad():
            q_fixed = self.q(self.critic, state, self.bounded_action(latent), future, future)
            policy = self.policy(state, future)
            alternative_latent = policy.sample((4,))
            alternatives = self.bounded_action(alternative_latent)
            baseline = self.q(self.critic, state.expand(4, -1, -1), alternatives,
                              future.expand(4, -1, -1), future.expand(4, -1, -1)).mean(dim=0)
            if self.split_critic:
                # The explicit entropy derivative averages to zero under the policy
                q_fixed += alpha * self.log_density(policy, latent)
                baseline += alpha * self.log_density(policy, alternative_latent).mean(0)
        if self.ppo is not None:
            from envpg_ppo import fill_buffer
            actor_trajectory = trajectory
            if actor_extra is not None:
                actor_trajectory = torch.cat((trajectory, torch.from_numpy(actor_extra)))
            fill_buffer(self.ppo, actor_trajectory, alpha)
        else:
            actor_loss = (weights * (q_fixed - baseline) * _squashed_log_prob(
                self.policy(state, future), latent
            )).sum() / weights.sum()

        gradient_norm = 0.0
        self.diagnostics = [""] * 6
        self.policy_gradient = ["", ""]
        if update_design:
            current = self.design.expand_as(future)
            # Eq. 22: differentiate current Q and policy log density with future design held fixed
            predicted = self.q(self.critic, state, self.bounded_action(latent), current, future)
            score = (q_fixed - baseline) * self.log_density(self.policy(state, current), latent)
            learned, = torch.autograd.grad((weights * predicted).sum() / weights.sum(), self.design)
            policy_term, = torch.autograd.grad((weights * score).sum() / weights.sum(), self.design)
            self.policy_gradient = policy_term.tolist()
            design_gradient = (learned if direct is None else direct) + policy_term
            self.diagnostics = learned.tolist() + (["", ""] if direct is None else direct.tolist()) + design_gradient.tolist()
            optimizer = self.optimizers["design"]
            optimizer.zero_grad()
            self.design.grad = design_gradient
            gradient_norm = float(nn.utils.clip_grad_norm_([self.design], 0.5, error_if_nonfinite=True))
            optimizer.step()
            with torch.no_grad():
                minimum = torch.as_tensor(0.01 / BOUNDS, dtype=self.design.dtype)
                self.design.copy_(self.design.clamp(max=1).maximum(minimum))

        if self.ppo is None:
            self.step("actor", actor_loss, self.actor.parameters())
        else:
            self.ppo.train()
        return float(np.mean(losses)), gradient_norm

    def evaluate(self, count, seed):
        design = self.design.detach()
        return [self.rollout(design, seed + i, split="validation")[0] for i in range(count)]

    def log_common_designs(self, output, iteration):
        with output.open("a", newline="") as file:
            writer = csv.writer(file)
            if file.tell() == 0:
                writer.writerow(["iteration", "pv_capacity_kwp", "battery_capacity_kwh", "scenario_seed", "cost_chf"])
            for pv, battery in COMMON_DESIGNS:
                design = self.design.new_tensor(np.array([pv, battery]) / BOUNDS)
                costs = [self.rollout(design, seed, split="validation")[0]
                         for seed in range(COMMON_EVAL_SEED, COMMON_EVAL_SEED + COMMON_EVAL_COUNT)]
                print(f"Common design {iteration}: PV={pv:.1f} battery={battery:.1f} cost={np.mean(costs):.3f}", flush=True)
                writer.writerows((iteration, pv, battery, COMMON_EVAL_SEED + i, cost)
                                 for i, cost in enumerate(costs))

    def save(self, output, iteration):
        torch.save({
            "iteration": iteration, "actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
            "target": self.target.state_dict(), "design": self.design.detach(),
            "optimizers": {name: optimizer.state_dict() for name, optimizer in self.optimizers.items()},
        }, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--sb3-ppo", action="store_true")
    parser.add_argument("--ppo-checkpoint", type=Path)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--replay-direct", action="store_true")
    variants.add_argument("--split-critic", action="store_true")
    parser.add_argument("--ppo-extra", choices=("none", "nominal", "battery", "large-battery"), default="none")
    parser.add_argument("--common-design-eval", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--critic-steps", type=int, default=100)
    parser.add_argument("--perturbation-std", type=float, default=0.5)
    parser.add_argument("--validation-episodes", type=int, default=32)
    parser.add_argument("--assessment-episodes", type=int, default=320)
    parser.add_argument("--assessment-seed", type=int, default=70_000_000)
    args = parser.parse_args()
    if not np.isfinite(args.perturbation_std) or args.perturbation_std <= 0:
        parser.error("--perturbation-std must be finite and positive")
    if args.ppo_checkpoint and not (args.sb3_ppo and args.split_critic):
        parser.error("--ppo-checkpoint requires --sb3-ppo --split-critic")
    if args.ppo_extra != "none" and not args.split_critic:
        parser.error("--ppo-extra requires the model-free --split-critic variant")
    if args.split_critic and not args.sb3_ppo:
        parser.error("--split-critic requires --sb3-ppo")
    if min(args.iterations, args.critic_steps, args.validation_episodes, args.assessment_episodes) <= 0 or args.warmup < 0:
        parser.error("Counts must be positive and warmup nonnegative")
    torch.set_num_threads(1)
    system = get_default_config()
    if args.ppo_checkpoint:
        from train_sb3_envpg import INITIAL
        system = build_system_config(system, INITIAL)
    dataset_options = dict(dataset="synthetic", dataset_days=365, dataset_seed=42)
    run = EnvPG(system, load_experiment_dataset(dataset_options), args.seed, gamma=0.99, use_ppo=args.sb3_ppo, split_critic=args.split_critic, ppo_extra=args.ppo_extra, ppo_checkpoint=args.ppo_checkpoint, perturbation_std=args.perturbation_std)
    output = args.output_directory
    output.mkdir(parents=True, exist_ok=False)
    settings = {
        **vars(args), "output_directory": str(output), "ppo_checkpoint": str(args.ppo_checkpoint) if args.ppo_checkpoint else None, **dataset_options, "system": system,
        "battery_state": "fraction throughout", "gradient_units": "normalised design coordinates",
        "replay_step_physical": 0.05 if args.replay_direct else None,
        "extra_replays_per_design_update": 32 if args.replay_direct else 0,
        "reference": REFERENCE, "gamma": run.gamma, "learning_rates": LEARNING_RATES,
        "episodes_per_iteration": 32, "perturbed_episodes": 24, "nominal_episodes": 8,
        "validation_seed": 1_000_042, "capacity_bounds": [[0.01, 0.01], BOUNDS.tolist()],
        "perturbation_std_physical": args.perturbation_std, "initial_alpha": 0.05, "alpha_decay": 0.99,
        "terminal": "finite 168-hour horizon", "ppo_time_limit_bootstrap": False, "validation_policy": "tanh of Gaussian location",
    }
    if args.sb3_ppo:
        import stable_baselines3
        from rl_config import PPO_CONFIG
        settings.update(ppo=PPO_CONFIG["algorithm"], sb3_version=stable_baselines3.__version__,
                        actor_method="SB3 PPO with entropy in sampled rewards",
                        direct_estimator="paired_fixed_actions" if args.replay_direct else "critic",
                        replay_check_interval=None if args.replay_direct else 25,
                        replay_step_physical=0.05, extra_episodes_per_check=0 if args.replay_direct else 32)
        settings["learning_rates"] = dict(LEARNING_RATES, actor=run.ppo.learning_rate)
    if args.split_critic:
        settings.update(direct_estimator="learned immediate cost", replay_check_interval=None,
                        replay_step_physical=None, extra_episodes_per_check=0)
    if args.ppo_checkpoint:
        settings.update(initial_alpha=0.0, actor_method="Warm-started SB3 PPO with clipped Gaussian actions",
                        validation_policy="clipped Gaussian location")
    use_extra = args.ppo_extra != "none"
    if args.common_design_eval:
        settings.update(common_designs=COMMON_DESIGNS, common_evaluation_seed=COMMON_EVAL_SEED,
                        common_evaluation_episodes=COMMON_EVAL_COUNT, common_evaluation_interval=COMMON_EVAL_INTERVAL)
    if use_extra:
        distributions = {
            "nominal": [[8, "current design"]],
            "battery": [[8, [0.01, 20.0]]],
            "large-battery": [[4, [0.01, 20.0]], [4, [10.0, 20.0]]],
        }
        settings.update(episodes_per_iteration=40, ppo_episodes=16,
                        extra_actor_episodes=8, extra_actor_seed_offset=32,
                        extra_battery_distribution=distributions[args.ppo_extra])
    (output / "configuration.json").write_text(json.dumps(settings, indent=2))
    best = float("inf")
    with (output / "training.csv").open("w", newline="") as file:
        fields = ["iteration", "training_cost_chf", "nominal_cost_chf", "critic_loss", "design_gradient_norm",
                  "pv_capacity_kwp", "battery_capacity_kwh", "validation_cost_chf",
                  "critic_grad_pv", "critic_grad_battery", "replay_grad_pv", "replay_grad_battery",
                  "total_grad_pv", "total_grad_battery"]
        if args.sb3_ppo:
            fields.extend(["policy_grad_pv", "policy_grad_battery", "ppo_kl", "ppo_clip_fraction",
                           "ppo_steps", "gradient_at_pv", "gradient_at_battery"])
        if use_extra:
            fields.extend(["extra_actor_cost", "extra_battery_min", "extra_battery_mean", "extra_battery_max"])
        writer = csv.writer(file)
        writer.writerow(fields)
        for iteration in range(args.iterations + 1):
            train = [""] * 4
            diagnostics = [""] * 6
            extra = [""] * 7 if args.sb3_ppo else []
            extra_stats = [""] * 4 if use_extra else []
            if iteration:
                design = run.design.detach().clone()
                seeds = args.seed + (iteration - 1) * 10_000
                perturbed = [run.rollout(design, seeds + i, perturb=True) for i in range(24)]
                nominal = [run.rollout(design, seeds + 24 + i) for i in range(8)]
                traces = np.stack([x[1] for x in nominal])
                direct = run.replay_gradient(traces, seeds + 24) if args.replay_direct and iteration > args.warmup else None
                check = args.sb3_ppo and not args.split_critic and direct is None and iteration > args.warmup and iteration % 25 == 0
                if check:
                    reference = run.replay_gradient(traces, seeds + 24)
                actor_extra = None
                if use_extra:
                    actor_extra, extra_costs, batteries = run.extra_actor_rollouts(design, seeds + 32)
                    extra_stats = [np.mean(extra_costs), min(batteries), np.mean(batteries), max(batteries)]
                loss, norm = run.update(np.stack([x[1] for x in perturbed]), traces,
                                        (0.0 if args.ppo_checkpoint else 0.05 * 0.99 ** (iteration - 1)), args.critic_steps, iteration > args.warmup, direct, actor_extra)
                diagnostics = run.diagnostics
                if args.sb3_ppo:
                    if check:
                        diagnostics[2:4] = reference.tolist()
                    metrics = run.ppo.logger.name_to_value
                    extra = [*run.policy_gradient, metrics["train/approx_kl"], metrics["train/clip_fraction"],
                             run.ppo.num_timesteps, *(design.numpy() * BOUNDS)]
                train = [np.mean([x[0] for x in perturbed + nominal]), np.mean([x[0] for x in nominal]), loss, norm]
            pv, battery = run.design.detach().numpy() * BOUNDS
            validation = ""
            if iteration % 5 == 0 or iteration == args.iterations:
                validation = float(np.mean(run.evaluate(args.validation_episodes, 1_000_042)))
                print(f"{iteration}/{args.iterations} PV={pv:.3f} battery={battery:.3f} validation={validation:.3f} CHF/week", flush=True)
                run.save(output / "checkpoint.pt", iteration)
                if validation < best:
                    best = validation
                    run.save(output / "best_checkpoint.pt", iteration)
            writer.writerow([iteration, *train, pv, battery, validation, *diagnostics, *extra, *extra_stats])
            file.flush()
            if args.common_design_eval and (iteration % COMMON_EVAL_INTERVAL == 0 or iteration == args.iterations):
                run.log_common_designs(output / "common_design_evaluation.csv", iteration)

    costs = run.evaluate(args.assessment_episodes, args.assessment_seed)
    with (output / "assessment.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["scenario_seed", "cost_chf"])
        writer.writerows((args.assessment_seed + i, cost) for i, cost in enumerate(costs))
    (output / "assessment.json").write_text(json.dumps({
        "iteration": args.iterations, "scenarios": len(costs), "mean_cost_chf": float(np.mean(costs)),
        "pv_capacity_kwp": pv, "battery_capacity_kwh": battery, "assessment_seed": args.assessment_seed,
    }, indent=2))
    print(f"Final assessment: {np.mean(costs):.3f} CHF/week", flush=True)


if __name__ == "__main__":
    main()
