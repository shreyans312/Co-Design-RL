import unittest
import numpy as np
import torch
from train_envpg import EnvPG, get_default_config, load_experiment_dataset, BOUNDS


class EnvPGTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        data = load_experiment_dataset(dict(dataset="synthetic", dataset_days=365, dataset_seed=42))
        self.run_model = EnvPG(get_default_config(), data, 42, .99)

    def test_capacity_and_replay(self):
        r = self.run_model
        for capacities in ([6, 8], [12, .01], [.01, 20]):
            d = torch.tensor(np.array(capacities) / BOUNDS, dtype=torch.float32)
            r.design.data.copy_(d)
            episodes = []
            for seed in (66, 67):
                cost, trace = r.rollout(d, seed)
                episodes.append(trace)
                self.assertEqual(len(trace), 168)
                self.assertAlmostEqual(cost, r.rollout(d, seed, replay=trace[:, 10:12])[0], places=6)
                _, pert = r.rollout(d, seed, perturb=True)
                self.assertTrue(np.all(pert[:, 2] >= r.system["battery"]["minimum_soc_fraction"] - 1e-6))
                self.assertTrue(np.all(pert[:, 2] <= 1))
                np.testing.assert_allclose(pert[:-1, 14:24], pert[1:, :10])
            batch = np.stack(episodes)
            grad = r.replay_gradient(batch, 66)
            self.assertTrue(torch.isfinite(grad).all())
            if capacities == [6, 8]:
                second = r.replay_gradient(batch, 66, delta=.025)
                print("Direct derivatives at 0.05 and 0.025", grad, second)
                self.assertTrue(torch.allclose(grad, second, atol=.01))
                actor = [p.detach().clone() for p in r.actor.parameters()]
                r.update(batch, batch, .05, 2, False)
                self.assertTrue(torch.equal(d, r.design))
                self.assertTrue(any(not torch.equal(a,b) for a,b in zip(actor,r.actor.parameters())))
                r.update(batch, batch, .05, 2, True, grad)
                self.assertFalse(torch.equal(d, r.design))
                self.assertTrue(np.isfinite(r.diagnostics).all())
