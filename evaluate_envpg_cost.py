"""Matched cost-head checks on fresh, randomized training samples."""

import argparse
from pathlib import Path

import numpy as np
import torch

from train_envpg import BOUNDS, EnvPG, build_system_config, get_default_config, load_experiment_dataset
from train_sb3_envpg import INITIAL


def check_slopes(run, rows):
    """Check average partial derivatives over the perturbation neighborhood.

    For residual e = prediction - observed cost and a taper w vanishing at
    the integration boundaries, integration by parts gives
    E[w * partial_z e] = E[e * (w * ((z-d)/sd**2 - partial_z log pi) - w')].
    Condition on the pre-perturbation state; the latent action is held fixed
    in the partial derivative. The policy score corrects for action selection.
    This is not a pointwise check at d or a check of the full policy gradient.
    """
    x = torch.from_numpy(rows).flatten(0, 1)
    z = x[:, 12:14].clone().requires_grad_()
    latent = x[:, 10:12]
    logp = run.log_density(run.policy(x[:, :10], z), latent)
    score, = torch.autograd.grad(logp.sum(), z)
    sd = run.perturbation_std / torch.tensor(BOUNDS)
    d = run.design.detach()
    if torch.any((d - 4 * sd <= .01 / torch.tensor(BOUNDS)) | (d + 4 * sd >= 1)):
        raise ValueError("The check requires an interior four-sigma neighborhood")
    u = (z.detach() - d) / sd
    w = (1 - (u / 4).square()).relu()
    dw = torch.where(w > 0, -u / 8, 0.) / sd
    factor = w * (u / sd - score) - dw
    features = torch.cat((x[:, :10], run.bounded_action(latent), z.detach()), dim=1)

    @torch.no_grad()
    def report(head):
        residual = head(features).flatten() - x[:, -2]
        moments = (residual[:, None] * factor).reshape(*rows.shape[:2], 2).mean(1)
        weights = w.reshape(*rows.shape[:2], 2).mean(1)
        error = moments.mean(0) / weights.mean(0)
        se = (moments - weights * error).std(0) / (len(rows) ** .5 * weights.mean(0))
        print(f"Hourly RMSE: {residual.square().mean().sqrt():.7g} CHF; "
              f"mean slope error (PV, battery): {error.tolist()}; week SE: {se.tolist()}")
        return moments, weights

    return report


def compare_taylor(data, checkpoint_paths):
    for path in checkpoint_paths:
        runs = [EnvPG(build_system_config(get_default_config(), INITIAL), data, 42, .99, use_ppo=True,
                      split_critic=True, ppo_extra="nominal", ppo_checkpoint="runs/sb3_fixed_ppo_seed42/latest.zip",
                      taylor_critic=True, gc_weight=weight) for weight in (0., 1.)]
        if path.is_file():
            snapshot = torch.load(path, map_location="cpu", weights_only=True)
            for run in runs:
                run.actor.load_state_dict(snapshot["actor"])
                run.design.detach().copy_(snapshot["design"])
            print(f"{path} (iteration {snapshot['iteration']})")
        else:
            raise FileNotFoundError(path)

        source = runs[0]
        d = source.design.detach().clone()

        def collect(start, count, perturb=False):
            return np.stack([source.rollout(d, i, perturb=perturb)[1] for i in range(start, start + count)])

        batches = [collect(102_000_000 + 24 * i, 24, True) for i in range(5)]
        source.rng = np.random.default_rng(103_000_000)
        torch.manual_seed(103_000_000)
        report = check_slopes(source, collect(103_000_000, 64, True))
        torch_state = torch.get_rng_state()
        moments = []
        for run in runs:
            torch.set_rng_state(torch_state)
            # Keep rollout policy and design fixed throughout the critic fit.
            for rows in batches:
                run.update(rows, None, 0., 100, False, update_actor=False)

            def predict(inputs):
                current = inputs[:, 12:14]
                return run.critic.cost(inputs[:, :10], inputs[:, 10:12], current, d.expand_as(current))

            print(f"GC weight {run.gc_weight:g}", end=" — ")
            weekly, weights = report(predict)
            moments.append(weekly)
        paired = moments[1] - moments[0]
        shift = paired.mean(0) / weights.mean(0)
        se = (paired - weights * shift).std(0) / (len(paired) ** .5 * weights.mean(0))
        print(f"Paired slope shift (GC minus no GC): {shift.tolist()}; week SE: {se.tolist()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--taylor-checkpoints", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = load_experiment_dataset(dict(dataset="synthetic", dataset_days=365, dataset_seed=42))
    if args.taylor_checkpoints:
        compare_taylor(data, args.taylor_checkpoints)
        return
    system = build_system_config(get_default_config(), INITIAL)

    def make_run(tariff):
        return EnvPG(system, data, 42, .99, use_ppo=True, split_critic=True, ppo_extra="nominal",
                     ppo_checkpoint="runs/sb3_fixed_ppo_seed42/latest.zip", tariff_critic=tariff)

    tariff_run = make_run(True)
    mlp_run = make_run(False)
    d = mlp_run.design.detach().clone()

    def collect(start, count, perturb=False):
        return np.stack([mlp_run.rollout(d, i, perturb=perturb)[1] for i in range(start, start + count)])

    perturbed = collect(42, 24, True)
    nominal = collect(66, 8)
    extra = collect(74, 8)
    torch_state = torch.get_rng_state()
    numpy_state = np.random.get_state()
    # Use a separate stream for both the scenarios and perturbations.
    mlp_run.rng = np.random.default_rng(101_000_000)
    torch.manual_seed(101_000_000)
    report = check_slopes(mlp_run, collect(101_000_000, 64, True))
    for label, run in (("MLP", mlp_run), ("Tariff", tariff_run)):
        torch.set_rng_state(torch_state)
        np.random.set_state(numpy_state)
        run.update(perturbed, nominal, 0., 100, True, actor_extra=extra)
        print(label, "nominal direct gradient:", run.diagnostics[:2])
        report(run.critic.cost)


if __name__ == "__main__":
    main()
