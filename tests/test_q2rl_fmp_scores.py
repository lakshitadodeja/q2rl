"""Check the Flow Matching BC score in state-based Q2RL."""

import unittest

import jax
import numpy as np

from backend.agents.q2rl_robosuite import Q2RLAgent_RS


class FlowBCScoreTest(unittest.TestCase):
    def setUp(self):
        self.obs = np.zeros(19, dtype=np.float32)
        self.action = np.full(7, 0.5, dtype=np.float32)
        self.rng = jax.random.PRNGKey(0)
        self.agent = Q2RLAgent_RS.create(
            self.rng,
            self.obs,
            self.action,
            encoder_def=None,
            critic_network_kwargs={"hidden_dims": [8]},
            policy_network_kwargs={"hidden_dims": [8]},
        )

    def test_q_estimation_ignores_old_bc_density_fields(self):
        batch = {
            "observations": np.stack([self.obs] * 2),
            "actions": np.stack([self.action] * 2),
            "rewards": np.array([0.0, 1.0], dtype=np.float32),
            "mc_returns": np.array([-2.0, 3.0], dtype=np.float32),
            "bc_probs": np.array([-50.0, -10.0], dtype=np.float32),
            "bc_entropy": np.array([2.0, 4.0], dtype=np.float32),
        }
        _, metrics = self.agent.qest_critic_loss_fn(batch, self.agent.state.params, self.rng)
        self.assertAlmostEqual(float(metrics["target_qs"]), 0.5)
        self.assertEqual(float(metrics["log_probs"]), 0.0)
        self.assertEqual(float(metrics["entropy"]), 0.0)

    def test_gate_depends_on_bc_value_alone(self):
        chosen, metrics = self.agent.sample_actions(
            self.obs, self.action, argmax=True, log=True
        )
        legacy_chosen, legacy_metrics = self.agent.sample_actions(
            self.obs, self.action, bc_log_prob=-1e6, bc_entropy=1e5, argmax=True, log=True
        )
        np.testing.assert_array_equal(chosen, legacy_chosen)
        value = self.agent.forward_value_critic(self.obs, train=False)
        self.assertAlmostEqual(float(metrics["bc_q"]), float(value))
        self.assertAlmostEqual(float(legacy_metrics["bc_q"]), float(value))
        self.assertEqual(float(legacy_metrics["bc_entropy"]), 0.0)


if __name__ == "__main__":
    unittest.main()
