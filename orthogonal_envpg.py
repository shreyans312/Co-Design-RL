"""Environment-independent finite-horizon O-EnvPG sampling and estimation."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


def ball_center(design, lower, radius, upper=1.):
    """A feasible Euclidean ball in the supplied coordinates, without clipping draws."""
    lo = torch.as_tensor(lower, dtype=design.dtype, device=design.device)
    hi = torch.as_tensor(upper, dtype=design.dtype, device=design.device)
    if not np.isfinite(radius) or radius <= 0 or torch.any(hi - lo < 2 * radius):
        raise ValueError("Intervention radius must fit inside the design box")
    return design.maximum(lo + radius).minimum(hi - radius)


def corrected_gradient(cost, direction, radius, baseline, gradient):
    dimension = direction.shape[-1]
    residual = cost - baseline - radius * (direction * gradient).sum(-1)
    return gradient + (dimension / radius) * direction * residual.unsqueeze(-1)


def auxiliary_loss(cost, direction, radius, baseline, gradient):
    """Fit the two heads after estimation, or on an independent training batch."""
    return corrected_gradient(cost, direction, radius, baseline, gradient).square().sum(-1).mean()


def sphere_direction(rng, design):
    if design.ndim != 1 or not design.numel():
        raise ValueError("Expected a nonempty design vector")
    direction = rng.standard_normal(design.numel())
    while not np.any(direction):
        direction = rng.standard_normal(design.numel())
    return design.new_tensor(direction / np.linalg.norm(direction))


@dataclass(frozen=True)
class PulseSample:
    time: int
    state: Any
    action: Any
    direction: torch.Tensor
    cost_to_go: float
    time_weight: float


def collect_pulse(reset, act, step, nominal, center, radius, horizon, gamma, rng):
    """One design intervention on a fresh trajectory; never replay a transition.

    reset(nominal) returns the initial state, act(state, nominal) samples an
    action, and step(action, current_design) returns (next_state, cost, done).
    State/action records must be stable snapshots. The environment must support
    changing the current design without resetting its evolving state. A call
    returns None when the sampled time lands beyond early termination (zero
    contribution, which must be included in the episode denominator).
    """
    if horizon < 1 or not 0 < gamma <= 1 or not np.isfinite(radius) or radius <= 0:
        raise ValueError("Expected a positive horizon and radius, and gamma in (0, 1]")
    if center.shape != nominal.shape:
        raise ValueError("The center and nominal design must have the same shape")
    weights = gamma ** np.arange(horizon, dtype=float)
    probabilities = weights / weights.sum()
    time = int(rng.choice(horizon, p=probabilities))
    state = reset(nominal)
    sample = None
    cost_to_go = 0.
    for t in range(horizon):
        action = act(state, nominal)
        current = nominal
        if t == time:
            direction = sphere_direction(rng, nominal)
            current = center + radius * direction
            sample = (state, action, direction)
        state, cost, done = step(action, current)
        if t >= time:
            cost_to_go += gamma ** (t - time) * float(cost)
        if done:
            break
    if sample is None:
        return None
    return PulseSample(time, *sample, cost_to_go, float(weights[time] / (weights.sum() * probabilities[time])))


def pulse_gradient(sample, radius, design, predict):
    """Normalized direct contribution for one episode, using fixed auxiliaries.

    predict(state, action, time) returns a baseline and slope, with the nominal
    design and intervention center supplied by the caller if needed.
    """
    if sample is None:
        return torch.zeros_like(design)
    baseline, gradient = predict(sample.state, sample.action, sample.time)
    return sample.time_weight * corrected_gradient(design.new_tensor(sample.cost_to_go), sample.direction,
                                                  radius, baseline, gradient)


def nominal_policy_gradient(costs, scores, baseline, gamma):
    """One nominal episode's score contribution divided by its horizon weight.

    Pass arrays padded to the common horizon with zero costs and scores after
    termination. Baselines are fixed prior to observing each action.
    """
    gradient = torch.zeros_like(scores[0])
    cost_to_go = costs.new_zeros(())
    weights = gamma ** torch.arange(len(costs), device=costs.device, dtype=costs.dtype)
    for t in reversed(range(len(costs))):
        cost_to_go = costs[t] + gamma * cost_to_go
        gradient += weights[t] * (cost_to_go - baseline[t]) * scores[t]
    return gradient / weights.sum()


@torch.no_grad()
def estimate_design_gradient(pulses, nominal_weeks, design, radius, gamma, predict):
    """Combine direct and policy terms for a frozen controller and design.

    Each nominal record is (costs, design_scores, baseline). Use independent
    episodes and do not train either auxiliary on the current batch first.
    Returns (total, direct, policy) before any clipping or optimizer step.
    """
    direct = torch.stack([pulse_gradient(sample, radius, design, predict) for sample in pulses]).mean(0)
    policy = torch.stack([nominal_policy_gradient(costs, scores, baseline, gamma)
                          for costs, scores, baseline in nominal_weeks]).mean(0)
    return direct + policy, direct, policy
