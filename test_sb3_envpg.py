import unittest
import numpy as np
import torch
from train_sb3_envpg import EnergySystemEnv, INITIAL, HOURS, controller, learn_block, gradients, BOUNDS


class TestHybrid(unittest.TestCase):
    def test_reset(self):
        torch.set_num_threads(1)
        env = EnergySystemEnv(*INITIAL, seed=42, episode_seeds=[21,22,23])
        model = controller(env)
        learn_block(model, env, INITIAL, HOURS)
        learn_block(model, env, np.array([7., 6.]), HOURS)
        self.assertEqual(env._episode_count, 3)
        np.testing.assert_allclose(model.replay_buffer.observations[[167,168],0,-2:],
                                   np.array([INITIAL, [7.,6.]])/BOUNDS)
        self.assertEqual(model.num_timesteps, 336)

    def test_fixed_actions(self):
        class Idle:
            def predict(self, state, deterministic):
                return np.zeros(2), None
        env = EnergySystemEnv(*INITIAL, seed=42)
        for x in (INITIAL, np.array([12.,.01])):
            direct, total = gradients(Idle(), env, x, [120])
            np.testing.assert_allclose(direct, total)
            self.assertGreater(total[1], 0)
