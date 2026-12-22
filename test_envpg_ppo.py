import unittest

import numpy as np
import torch

from train_envpg import EnvPG, get_default_config, load_experiment_dataset
from envpg_ppo import fill_buffer


class PPOIntegration(unittest.TestCase):
    def test_finite_week_cost_to_go_does_not_cross_resets(self):
        from envpg_ppo import discounted_cost_to_go

        costs = torch.tensor([[1., 2., 4.], [12., 0., 8.]])
        torch.testing.assert_close(discounted_cost_to_go(costs, .5),
                                   torch.tensor([[3., 4., 4.], [14., 4., 8.]]))

    def test_nominal_policy_and_gradient(self):
        torch.set_num_threads(1)
        data = load_experiment_dataset(dict(dataset="synthetic", dataset_days=365, dataset_seed=42))
        run = EnvPG(get_default_config(), data, 42, .99, use_ppo=True)
        d = run.design.detach().clone()
        nominal = np.stack([run.rollout(d, i)[1] for i in range(8)])
        perturbed = np.stack([run.rollout(d, 10, perturb=True)[1]])
        fill_buffer(run.ppo, torch.tensor(nominal), .05)
        buf = run.ppo.rollout_buffer
        np.testing.assert_array_equal(np.flatnonzero(buf.episode_starts), np.arange(8) * 168)
        s = torch.tensor(nominal[0, :64, :10])
        a = torch.tensor(nominal[0, :64, 10:12])
        logp = run.policy(s, d.expand(64, 2)).log_prob(a).sum(-1)
        torch.testing.assert_close(logp.detach(), torch.tensor(buf.log_probs[:64, 0]))
        def objective(x):
            z = x.expand(64, 2)
            return (run.q(run.critic, s, a.tanh(), z, d.expand_as(z)) +
                    run.log_density(run.policy(s, z), a)).mean()
        grad, = torch.autograd.grad(objective(run.design), run.design)
        for i, delta in enumerate(.002 * torch.eye(2)):
            fd = (objective(d + delta) - objective(d - delta)) / .004
            self.assertAlmostEqual(float(grad[i]), fd.item(), delta=.0003)
        old = run.actor.action_net.weight.detach().clone()
        run.update(perturbed, nominal, .05, 2, True)
        self.assertFalse(torch.equal(old, run.actor.action_net.weight))
        self.assertFalse(torch.equal(d, run.design))
        self.assertTrue(np.isfinite(run.diagnostics[-2:]).all())

    def test_paired_ppo_design_step(self):
        torch.set_num_threads(1)
        data = load_experiment_dataset(dict(dataset="synthetic", dataset_days=365, dataset_seed=42))
        run = EnvPG(get_default_config(), data, 42, .99, use_ppo=True)
        d = run.design.detach().clone()
        nominal = np.stack([run.rollout(d, i)[1] for i in range(8)])
        perturbed = np.stack([run.rollout(d, 15, perturb=True)[1]])
        before = torch.get_rng_state()
        direct = run.replay_gradient(nominal, 0)
        torch.testing.assert_close(direct, run.replay_gradient(nominal, 0, .025), atol=.01, rtol=.01)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        run.update(perturbed, nominal, .05, 2, True, direct)
        np.testing.assert_allclose(run.diagnostics[4:], direct.numpy() + run.policy_gradient, atol=1e-6)
        np.testing.assert_allclose(run.diagnostics[2:4], direct.numpy())
        self.assertFalse(np.allclose(run.diagnostics[:2], direct.numpy()))
        np.testing.assert_array_equal(np.sign((d-run.design.detach()).numpy()), np.sign(run.diagnostics[4:]))

    def test_split_critic(self):
        torch.set_num_threads(1)
        data = load_experiment_dataset(dict(dataset="synthetic", dataset_days=365, dataset_seed=42))
        run = EnvPG(get_default_config(), data, 42, .99, use_ppo=True, split_critic=True)
        d = run.design.detach().clone()
        nominal = np.stack([run.rollout(d, i)[1] for i in range(8)])
        with torch.no_grad():
            run.actor.action_net.weight.zero_()
        torch.manual_seed(42)
        first = run.rollout(d, 123, perturb=True)[1]
        torch.manual_seed(42)
        second = run.rollout(d, 123, perturb=True)[1]
        self.assertFalse(np.array_equal(first[:, 12:14], second[:, 12:14]))
        np.testing.assert_allclose(first[:, :12], second[:, :12], atol=2e-6)
        np.testing.assert_allclose(first[:, 14:24], second[:, 14:24], atol=2e-6)
        rows = torch.tensor(first)
        state, action = rows[:, :10], rows[:, 10:12].tanh()
        current = run.design.expand(len(rows), 2)
        future = d.expand_as(current)
        cost, remaining = run.critic.parts(state, action, current, future)
        q = run.q(run.critic, state, action, current, future)
        torch.testing.assert_close(q, cost + remaining)
        torch.testing.assert_close(torch.autograd.grad(q.mean(), run.design)[0],
                                   torch.autograd.grad(cost.mean(), run.design)[0])
        run.update(np.stack([first, second]), nominal, .05, 2, True)
        self.assertEqual(run.diagnostics[2:4], ["", ""])
        np.testing.assert_allclose(run.diagnostics[4:], np.add(run.diagnostics[:2], run.policy_gradient), atol=1e-6)

    def test_checkpoint_policy_has_zero_week_end_continuation(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path

        from stable_baselines3 import PPO
        from train_sb3_ddpg import EnergySystemEnv
        from envpg_ppo import make_ppo

        torch.set_num_threads(1)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "policy.zip"
            PPO("MlpPolicy", EnergySystemEnv(6.6, 4.5, seed=42), device="cpu",
                n_steps=4, batch_size=4).save(path)
            ppo = make_ppo(42, .99, 2, 2, checkpoint=path)
            with torch.no_grad():
                ppo.policy.value_net.weight.zero_()
                ppo.policy.value_net.bias.fill_(10)
            trajectory = torch.zeros(2, 2, 26)
            trajectory[:, :, -2] = 2
            trajectory[:, -1, -1] = 1
            fill_buffer(ppo, trajectory, alpha=0)
            np.testing.assert_allclose(ppo.rollout_buffer.rewards[:, 0], [-2] * 4)
            np.testing.assert_allclose(ppo.rollout_buffer.returns[[1, 3], 0], [-2, -2])
