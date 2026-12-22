import unittest

import torch

from envpg_cost import TariffCost


class CostGradientTests(unittest.TestCase):
    def test_recovers_partial_slopes_from_costs_alone(self):
        # Synthetic tariffs and unrelated coefficients; labels include no slopes.
        rng = torch.Generator().manual_seed(73)
        x = torch.rand(5000, 14, generator=rng)
        x[:, 7] = 0  # no vehicle in this test system
        x[:, 10:12] = x[:, 10:12] * 2 - 1
        x[:, 5] += 0.3
        x[:, 6] *= 0.1
        power = torch.minimum(7 * x[:, 10].relu(), 6 * x[:, 2])
        power -= torch.minimum(7 * (-x[:, 10]).relu(), 11 * (1 - x[:, 2]))
        net = 8 * x[:, 4] - 13 * x[:, 3] * x[:, 12] - power * x[:, 13]
        tariff = torch.where(net > 0, x[:, 5], x[:, 6])
        costs = 0.04 + 0.32 * x[:, 12] + 0.18 * x[:, 13] + tariff * net
        head = TariffCost()
        head.fit(x[:4000], costs[:4000])
        held_out = x[4000:].requires_grad_()
        gradient, = torch.autograd.grad(head(held_out).sum(), held_out)
        expected = torch.stack((0.32 - 13 * x[:, 3] * tariff, 0.18 - power * tariff), dim=1)
        torch.testing.assert_close(gradient[:, 12:], expected[4000:], atol=1e-4, rtol=1e-4)
