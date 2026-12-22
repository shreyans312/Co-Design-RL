"""Dense randomized interventions for the invariant-state building environment."""

import torch
from torch import nn

from envpg_ppo import discounted_cost_to_go, fill_buffer, policy_observations
from orthogonal_envpg import auxiliary_loss, corrected_gradient
from rl_algorithms import _mlp


class OrthogonalAuxiliaries(nn.Module):
    """Neither head sees the random direction or the intervened design."""
    def __init__(self):
        super().__init__()
        self.baseline = _mlp(16, (128, 128), 1, "relu")
        self.gradient = _mlp(16, (128, 128), 2, "tanh")

    def forward(self, inputs):
        return self.baseline(inputs).squeeze(-1), self.gradient(inputs)


def week_means(values, gamma):
    weights = gamma ** torch.arange(values.shape[1], device=values.device, dtype=values.dtype)
    return (values * weights[None, :, None]).sum(1) / weights.sum()


def update_orthogonal(run, perturbed, nominal, steps, update_design, actor_extra):
    """Estimate with pre-batch heads, then fit them for the next iteration."""
    design = run.design.detach().clone()
    center = run.intervention_center(design)
    radius = run.orthogonal_radius
    probes = torch.from_numpy(perturbed)
    weeks = torch.from_numpy(nominal)
    if actor_extra is not None:
        weeks = torch.cat((weeks, torch.from_numpy(actor_extra)))
    for rows in (probes, weeks):
        if not rows[:, -1, 25].all() or rows[:, :-1, 25].any():
            raise ValueError("O-EnvPG requires complete weeks")
    if not torch.allclose(weeks[..., 12:14], design.expand_as(weeks[..., 12:14])):
        raise ValueError("O-EnvPG policy scores require nominal designs")
    direction = probes[..., 26:28]
    if not torch.allclose(probes[..., 12:14], center + radius * direction):
        raise ValueError("Interventions must come from the current sampling ball")
    costs = probes[..., 24]
    inputs = torch.cat((probes[..., :10], run.bounded_action(probes[..., 10:12]),
                        design.expand_as(direction), center.expand_as(direction)), dim=-1)
    with torch.no_grad():
        baseline, prediction = run.critic(inputs)
        estimates = corrected_gradient(costs, direction, radius, baseline, prediction)
        direct_weeks = week_means(estimates, run.gamma)
        direct = direct_weeks.mean(0)
        predicted = week_means(prediction, run.gamma).mean(0)

    # Score the latent actions at fixed observations with a per-row design leaf.
    state, latent = weeks[..., :10], weeks[..., 10:12]
    z = design.expand_as(latent).requires_grad_()
    with torch.no_grad():
        obs = policy_observations(run.ppo, torch.cat((state, z), dim=-1))
        reward_value = run.actor.predict_values(obs.flatten(0, 1)).reshape(weeks.shape[:2])
        advantage = discounted_cost_to_go(weeks[..., 24], run.gamma) + reward_value
    logp = run.log_density(run.policy(state, z), latent)
    score, = torch.autograd.grad(logp.sum(), z)
    score_weeks = week_means(score * advantage.unsqueeze(-1), run.gamma)
    policy = score_weeks.mean(0)
    total = direct + policy
    run.diagnostics = direct.tolist() + ["", ""] + total.tolist()
    run.policy_gradient = policy.tolist()
    run.orthogonal_metrics = [*predicted.tolist(), *(direct - predicted).tolist(),
                              *direct_weeks.std(0, unbiased=False).tolist(),
                              *score_weeks.std(0, unbiased=False).tolist(), *(center - design).tolist()]
    fill_buffer(run.ppo, weeks, 0.)
    norm = run.apply_design_gradient(total) if update_design else 0.

    x, y, u = inputs.flatten(0, 1), costs.flatten(), direction.flatten(0, 1)
    losses = []
    for _ in range(steps):
        idx = torch.randint(len(y), (512,), generator=run.aux_rng)
        b, g = run.critic(x[idx])
        loss = auxiliary_loss(y[idx], u[idx], radius, b, g)
        run.step("critic", loss, run.critic.parameters())
        losses.append(loss.item())
    run.ppo.train()
    return sum(losses) / len(losses), norm
