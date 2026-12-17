"""Q_BC = V + log pi + H with use_bc_density=True; V alone (Flow Matching BC) without it."""
import unittest

import jax
import numpy as np

from backend.agents.q2rl_robosuite import Q2RLAgent_RS


class DensitySwitchTest(unittest.TestCase):
    def make(self, **kwargs):
        return Q2RLAgent_RS.create(
            jax.random.PRNGKey(0), np.zeros(19, np.float32), np.full(35, 0.5, np.float32), encoder_def=None,
            critic_network_kwargs={"hidden_dims": [8]}, policy_network_kwargs={"hidden_dims": [8]}, **kwargs)

    def test_density_enters_target_and_gate(self):
        obs, bc = np.zeros(19, np.float32), np.full(35, 0.5, np.float32)
        batch = dict(observations=np.stack([obs] * 2), actions=np.stack([bc] * 2), rewards=np.zeros(2, np.float32),
                     mc_returns=np.array([-2., 3.], np.float32), bc_probs=np.array([-5., 1.], np.float32),
                     bc_entropy=np.array([2., 4.], np.float32))
        for flow in ({}, {"flow_steps": 2}):
            for on in (True, False):
                with self.subTest(on=on, **flow):
                    agent = self.make(use_bc_density=on, **flow)
                    _, m = agent.qest_critic_loss_fn(batch, agent.state.params, jax.random.PRNGKey(1))
                    self.assertAlmostEqual(float(m["target_qs"]), 1.5 if on else 0.5, places=5)
                    self.assertAlmostEqual(float(m["log_probs"]), -2.0 if on else 0.0, places=5)
                    for lp, pick_bc in ((1e4, True), (-1e4, False)):
                        action, info = agent.sample_actions(obs, bc, bc_log_prob=lp, bc_entropy=1.0, argmax=True, log=True)
                        self.assertAlmostEqual(float(info["bc_q"] - info["v"]), lp + 1.0 if on else 0.0, places=1)
                        if on:
                            self.assertEqual(bool(info["bc_actions"]), pick_bc)
                            self.assertEqual(np.allclose(action, bc), pick_bc)

    def test_missing_density_is_an_error_when_on(self):
        with self.assertRaises(AssertionError):
            self.make(use_bc_density=True).sample_actions(np.zeros(19, np.float32), np.zeros(35, np.float32), argmax=True, log=True)


if __name__ == "__main__":
    unittest.main()
