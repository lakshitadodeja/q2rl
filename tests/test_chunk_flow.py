"""Regression checks for the differentiable Q-guided chunk sampler."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from backend.agents.q2rl_robosuite import Q2RLAgent_RS


class ChunkFlowTest(unittest.TestCase):
    def setUp(self):
        self.key = jax.random.PRNGKey(3)
        self.obs = jnp.ones((4, 19))
        self.actions = jnp.zeros((4, 35))
        self.agent = Q2RLAgent_RS.create(
            self.key, self.obs[0], self.actions[0], encoder_def=None, flow_steps=10, bc_weight=0.3,
            critic_network_kwargs={"hidden_dims": [16]},
            policy_network_kwargs={"hidden_dims": [16]},
        )

    def test_q_gradient_reaches_flow_without_bc_loss(self):
        agent = self.agent.replace(config={**self.agent.config, "bc_weight": 0.})
        batch = dict(observations=self.obs, bc_actions=self.actions)
        loss = agent.loss_fns(batch)["actor"]
        grads, _ = jax.grad(loss, has_aux=True)(agent.state.params, self.key)
        leaves = jax.tree_util.tree_leaves(grads["modules_actor"])
        self.assertTrue(all(np.isfinite(x).all() for x in leaves))
        self.assertGreater(sum(float(jnp.linalg.norm(x)) for x in leaves), 0.)
        for grad in jax.tree_util.tree_leaves(grads["modules_critic"]):
            np.testing.assert_array_equal(grad, 0.)
        samples, _ = agent.forward_policy_and_sample(self.obs, self.key, repeat=3)
        self.assertEqual(samples.shape, (4, 3, 35))
        self.assertLessEqual(float(jnp.max(jnp.abs(samples))), 1.)

    def test_online_matching_uses_bc_even_when_rl_executed(self):
        batch = dict(observations=self.obs, actions=self.actions, bc_actions=self.actions + 0.5)
        params = self.agent.state.params
        loss, info = self.agent.flow_loss(batch, params, self.key, warmup=False)
        warmup, _ = self.agent.flow_loss(batch, params, self.key, warmup=True)
        reference, _ = self.agent.flow_loss(
            {**batch, "actions": batch["bc_actions"]}, params, self.key, warmup=True
        )
        self.assertNotAlmostEqual(float(warmup), float(reference))
        np.testing.assert_allclose(info["flow_matching_loss"], reference)
        np.testing.assert_allclose(info["weighted_fm_loss"], 0.3 * reference)
        np.testing.assert_allclose(info["weighted_q_loss"], -0.7 * info["predicted_q_actor"])
        np.testing.assert_allclose(loss, info["weighted_fm_loss"] + info["weighted_q_loss"])

    def test_flow_q_weight_only_rescales_online_q_gradient(self):
        batch = dict(observations=self.obs, actions=self.actions, bc_actions=self.actions + 0.5)
        params = self.agent.state.params

        def measure(weight, warmup=False):
            agent = self.agent.replace(config={**self.agent.config, "flow_q_weight": weight})

            def objective(p):
                return agent.flow_loss(batch, p, self.key, warmup=warmup)

            (loss, info), grad = jax.value_and_grad(objective, has_aux=True)(params)
            return loss, info, grad["modules_actor"]

        fm, info, g_fm = measure(0.)
        self.assertNotIn("predicted_q_actor", info)
        self.assertEqual(float(info["weighted_q_loss"]), 0.)
        np.testing.assert_allclose(fm, .3 * info["flow_matching_loss"])
        original, _, g_full = measure(.7)
        warmup, _, _ = measure(0., warmup=True)
        for weight in (.07, .14, .7):
            loss, info, grads = measure(weight)
            ratio = weight / .7
            np.testing.assert_allclose(loss, fm + ratio * (original - fm), rtol=1e-5)
            np.testing.assert_allclose(info["weighted_q_loss"], -weight * info["predicted_q_actor"])
            np.testing.assert_allclose(measure(weight, warmup=True)[0], warmup)
            expected = jax.tree_util.tree_map(lambda a, b: a + ratio * (b - a), g_fm, g_full)
            for actual, target in zip(jax.tree_util.tree_leaves(grads), jax.tree_util.tree_leaves(expected)):
                np.testing.assert_allclose(actual, target, rtol=2e-5, atol=2e-5)

    def test_random_and_zero_noise(self):
        obs = self.obs[0]
        sample = self.agent.sample_actions_og
        action, _ = sample(obs, seed=self.key)
        self.assertEqual(action.shape, (35,))
        self.assertTrue(np.isfinite(action).all())
        self.assertLessEqual(np.abs(action).max(), 1.)
        np.testing.assert_array_equal(action, sample(obs, seed=self.key)[0])
        self.assertFalse(np.array_equal(action, sample(obs, seed=jax.random.PRNGKey(9))[0]))
        zero, _ = sample(obs, argmax=True)
        np.testing.assert_array_equal(zero, sample(obs, argmax=True, seed=self.key)[0])
        self.assertFalse(np.array_equal(action, zero))
        with self.assertRaisesRegex(ValueError, "PRNG key"):
            sample(obs)

    def test_td_samples_one_action_per_next_state(self):
        batch = {"next_observations": self.obs, "rewards": jnp.zeros(len(self.obs))}
        actions, _ = self.agent._compute_next_actions(batch, self.key)
        other, _ = self.agent._compute_next_actions(batch, jax.random.PRNGKey(7))
        self.assertEqual(actions.shape, (4, 35))
        self.assertFalse(np.array_equal(actions, other))

    def test_gate_scores_the_same_single_sample_it_can_execute(self):
        obs, bc = self.obs[0], self.actions[0]
        for deterministic in (False, True):
            with self.subTest(deterministic=deterministic):
                seed = None if deterministic else self.key
                candidate = self.agent.flow_actions(obs, seed, self.agent.state.params)
                score = self.agent.forward_critic(obs, candidate, train=False).min()
                value = self.agent.forward_value_critic(obs, train=False)
                chosen, info = self.agent.sample_actions(
                    obs, bc, seed=seed, argmax=deterministic, log=True
                )
                np.testing.assert_allclose(info["rl_q"], score, atol=1e-6)
                np.testing.assert_allclose(chosen, candidate if score > value else bc, atol=1e-6)
