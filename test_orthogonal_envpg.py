import unittest

import numpy as np
import torch

from orthogonal_envpg import collect_pulse, estimate_design_gradient, pulse_gradient


class GeneralEnvPGTests(unittest.TestCase):
    def test_three_dimensional_design_dependent_transition(self):
        # All direct sensitivity is delayed: z changes the successor, not
        # immediate cost. The actor also depends on the nominal design.
        rng = np.random.default_rng(112)
        design = torch.tensor([.3, .4, .6], dtype=torch.float64)
        slope = design.new_tensor([.2, -.35, .6])
        radius, gamma = .2, .8
        nominal_prob = .2 + .5 * design[1].item()
        state = (0, 0.)
        realized = []

        def reset(nominal):
            nonlocal state
            state = (0, 0.)
            realized.clear()
            return state

        def act(s, nominal):
            torch.testing.assert_close(nominal, design)
            return int(rng.random() < nominal_prob) if s[0] == 0 else 0

        def step(action, current):
            nonlocal state
            realized.append(current)
            if state[0] == 0:
                # Distribution shifts with the current design; the mean slope
                # stays analytical with this zero-mean transition noise.
                state = (1, float(slope @ current) + rng.normal(scale=.015))
                return state, float(action), False
            return (2, 0.), state[1], True

        def predict(s, a, t):
            # Deliberately wrong slope; the correction must recover the truth.
            return (.1 + a if t == 0 else s[1]), design.new_full((3,), .05)

        pulses, nominal = [], []
        for i in range(3500):
            pulse = collect_pulse(reset, act, step, design, design, radius, 2, gamma, rng)
            if i < 10:
                torch.testing.assert_close(realized[1 - pulse.time], design)
                torch.testing.assert_close(realized[pulse.time], design + radius * pulse.direction)
            pulses.append(pulse)
            a = int(rng.random() < nominal_prob)
            scores = design.new_zeros((2, 3))
            scores[0, 1] = .5 * (a - nominal_prob) / (nominal_prob * (1 - nominal_prob))
            nominal.append((design.new_tensor([a, slope @ design]), scores, design.new_zeros(2)))
        total, direct, policy = estimate_design_gradient(pulses, nominal, design, radius, gamma, predict)
        expected_direct = gamma * slope / (1 + gamma)
        expected_policy = design.new_tensor([0., .5, 0.]) / (1 + gamma)
        torch.testing.assert_close(direct, expected_direct, atol=.04, rtol=0)
        torch.testing.assert_close(policy, expected_policy, atol=.04, rtol=0)
        torch.testing.assert_close(total, expected_direct + expected_policy, atol=.05, rtol=0)

    def test_early_termination_is_zero_when_intervention_not_reached(self):
        rng = np.random.default_rng(18)
        design = torch.tensor([.5])
        for _ in range(10):
            sample = collect_pulse(lambda _: None, lambda *_: 0, lambda *_: (None, 1., True),
                                   design, design, .1, 4, 1., rng)
            if sample is None:
                torch.testing.assert_close(pulse_gradient(sample, .1, design, None), torch.zeros_like(design))
                break
        else:
            self.fail("No episode ended before its sampled intervention")
