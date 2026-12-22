"""Local Taylor cost and Gaussian residual moments for the split EnvPG critic."""

import torch
from torch import nn

from rl_algorithms import _mlp


class TaylorCost(nn.Module):
    def __init__(self, nominal):
        super().__init__()
        self.nominal = nominal
        self.slope = _mlp(14, (128, 128), 2, 'relu')

    def forward(self, state, action, current, future):
        center = torch.cat((state, action, future), dim=-1)
        correction = (self.slope(center) * (current - future)).sum(dim=-1)
        return self.nominal(center).squeeze(-1) + correction


@torch.no_grad()
def moment_features(state, current, center, sd, lower, score):
    """Stein factors in SD units, conditional on the pre-perturbation state.

    With u=(z-center)/sd, integration by parts gives the weight
    w*(u - sd*partial_z log pi) - partial_u w. The taper w and its derivative
    vanish at both bounds, excluding atoms from clipping the Gaussian.
    """
    u = (current - center) / sd
    left = (current - lower) / sd
    right = (1 - current) / sd
    distance = torch.minimum(left, right).clamp(0, 1)
    taper = distance.square() * (3 - 2 * distance)
    derivative = 6 * distance * (1 - distance) * torch.sign(right - left)
    factor = taper * (u - sd * score) - derivative
    # Constant plus state tests reduce cancellation across operating conditions.
    tests = torch.cat((torch.ones_like(state[:, :1]), state), dim=1)
    return (tests.unsqueeze(-1) * factor.unsqueeze(1)).flatten(1)


def consistency_loss(residual, features):
    # Estimate squared full-buffer moments with independent minibatch halves
    # (sampling with replacement). The cross product can be negative per batch.
    first, second = (residual[:, None] * features).chunk(2)
    return first.mean(0).dot(second.mean(0)) / (features.shape[1] // 2)
