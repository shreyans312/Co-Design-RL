import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from stable_baselines3 import PPO

from envpg_orthogonal import OrthogonalAuxiliaries
from orthogonal_envpg import ball_center, corrected_gradient
from train_envpg import EnvPG, get_default_config, load_experiment_dataset
from train_sb3_ddpg import EnergySystemEnv


class OrthogonalTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        angle = torch.arange(64, dtype=torch.float64) * (2 * torch.pi / 64)
        self.u = torch.stack((angle.cos(), angle.sin()), dim=1)

    def test_smoothed_cubic_and_population_loss_with_wrong_heads(self):
        # Uniform disk E[v_1^2]=1/4. Smoothing x_1^3 adds 3h^2/4 to its slope.
        h = .2
        x, y = (torch.tensor([.5, .3], dtype=torch.float64) + h * self.u).T
        costs = x**3 + 2 * y
        truth = costs.new_tensor([.75 + 3 * h**2 / 4, 2.])
        b = costs.new_tensor(1.7, requires_grad=True)
        g = costs.new_tensor([-2., 3.], requires_grad=True)
        estimates = corrected_gradient(costs, self.u, h, b, g)
        torch.testing.assert_close(estimates.mean(0), truth)
        db, dg = torch.autograd.grad(estimates.square().sum(1).mean(), (b, g))
        torch.testing.assert_close(dg, 2 * (g - truth))
        torch.testing.assert_close(db, 8 * (b - costs.mean()) / h**2)

    def test_feasible_sphere_and_zero_variance_affine_case(self):
        h = .04
        lower = self.u.new_tensor([.01 / 12, .01 / 20])
        m = ball_center(self.u.new_tensor([1., .001]), lower, h)
        z = m + h * self.u
        self.assertTrue(((z >= lower - 1e-12) & (z <= 1.)).all())
        slope = self.u.new_tensor([-.7, .15])
        estimates = corrected_gradient(z @ slope, self.u, h, m @ slope, slope)
        torch.testing.assert_close(estimates, slope.expand_as(z))

    def test_learns_slope_without_derivative_labels(self):
        torch.manual_seed(17)
        heads = OrthogonalAuxiliaries()
        optimizer = torch.optim.Adam(heads.parameters(), lr=.003)
        slope = torch.tensor([.7, -.4])
        context = torch.ones(512, 16)
        h = .15

        def estimate(u):
            costs = .3 + h * (u @ slope)
            return corrected_gradient(costs, u, h, *heads(context))

        held_out = torch.nn.functional.normalize(torch.randn(512, 2), dim=1)
        before = estimate(held_out).detach().var(0).sum()
        for _ in range(200):
            u = torch.nn.functional.normalize(torch.randn(512, 2), dim=1)
            loss = estimate(u).square().sum(-1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        self.assertLess(estimate(held_out).detach().var(0).sum(), before * .01)
        torch.testing.assert_close(heads(context)[1][0], slope, atol=.08, rtol=0)

    def test_dense_nominal_sampling_and_pre_fit_correction(self):
        with TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "ppo.zip"
            PPO("MlpPolicy", EnergySystemEnv(6., 8.), n_steps=4, batch_size=4, seed=42).save(checkpoint)
            data = load_experiment_dataset(dict(dataset="synthetic", dataset_days=365, dataset_seed=42))
            run = EnvPG(get_default_config(), data, 42, .99, use_ppo=True, split_critic=True,
                        ppo_checkpoint=checkpoint, orthogonal_radius=.04)
            d = run.design.detach().clone()
            torch.manual_seed(5)
            probes = np.stack([run.rollout(d, 42, perturb=True)[1]])
            torch.manual_seed(5)
            nominal = np.stack([run.rollout(d, 42 + i)[1] for i in range(8)])
            np.testing.assert_allclose(probes[0, :, :12], nominal[0, :, :12], atol=2e-6)
            self.assertFalse(np.allclose(probes[0, :, 24], nominal[0, :, 24]))
            for param in run.critic.parameters():
                param.detach().zero_()
            expected = np.average(50 * probes[0, :, 26:] * probes[0, :, 24:25],
                                  axis=0, weights=.99 ** np.arange(168))
            actor_before = run.actor.action_net.weight.detach().clone()
            run.update(probes, nominal, 0., 3, True)
            np.testing.assert_allclose(run.diagnostics[:2], expected, atol=1e-5)
            self.assertFalse(torch.equal(run.design, d))
            self.assertFalse(torch.equal(run.actor.action_net.weight, actor_before))
            self.assertTrue(any(p.detach().abs().sum() > 0 for p in run.critic.parameters()))
