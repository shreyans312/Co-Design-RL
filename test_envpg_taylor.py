import unittest

import torch
from torch import nn

from envpg_taylor import TaylorCost, consistency_loss, moment_features


class TaylorTests(unittest.TestCase):
    def test_action_score_and_clipped_boundary(self):
        torch.set_num_threads(1)
        rng = torch.Generator().manual_seed(27)
        center = torch.tensor([.05, .95])
        z = (center + .1 * torch.randn(100000, 2, generator=rng)).clamp(0, 1)
        noise = torch.randn(z.shape, generator=rng)
        action = (z - center) * 10 + noise
        features = moment_features(z.new_zeros(len(z), 10), z, center, .1, 0., 10 * noise)[:, :2]
        # At fixed action the derivative of action alone is zero, even though
        # the distribution of actions changes strongly with design.
        torch.testing.assert_close((features * action).mean(0), torch.zeros(2), atol=.02, rtol=0)
        self.assertTrue((features[(z == 0) | (z == 1)] == 0).all())

    def test_gradient_recovery(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        head = TaylorCost(nn.Linear(14, 1))
        opt = torch.optim.Adam(head.parameters(), lr=.005)
        states = torch.zeros(512, 10)
        action = torch.zeros(512, 2)
        center = torch.full_like(action, .5)
        expected = torch.tensor([1.2, -.7])
        for _ in range(120):
            z = (center + .1 * torch.randn_like(action)).clamp(0, 1)
            residual = head(states, action, z, center) - (.3 + (z - center) @ expected)
            features = moment_features(states, z, center, .1, 0., action)
            loss = residual.square().mean() + consistency_loss(residual, features)
            opt.zero_grad()
            loss.backward()
            opt.step()
        current = center.clone().requires_grad_()
        gradient, = torch.autograd.grad(head(states, action, current, center).sum(), current)
        torch.testing.assert_close(gradient.mean(0), expected, atol=.025, rtol=0)
