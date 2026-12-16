from types import SimpleNamespace
import unittest
from unittest.mock import patch
from gym.spaces import Box
import jax
import numpy as np

from main.q2rl import q2rl_state_chunks as chunks


class ToyEnv:
    def __init__(self, success):
        self.success = success
        self.action_space = Box(-1., 1., (1,))
        self.observation_space = Box(-10., 10., (10,))

    def reset(self):
        self.steps = 0
        return np.zeros(10), {}

    def step(self, action):
        self.steps += 1
        at_end = self.steps == 3
        return np.full(10, self.steps), float(action[0]), at_end, at_end and self.success, {}


class ToyPolicy:
    def __init__(self):
        horizon = SimpleNamespace(action_horizon=4, observation_horizon=2)
        self.policy = SimpleNamespace(algo_config=SimpleNamespace(horizon=horizon), action_queue=[])
        self.histories = []

    def start_episode(self):
        self.policy.action_queue.clear()

    def __call__(self, ob):
        if not self.policy.action_queue:
            self.histories.append(ob["object"].flatten().tolist())
            self.policy.action_queue.extend([np.array([x]) for x in (1., 2., 3., 4.)])
        return self.policy.action_queue.pop(0)


class TestChunkTransitions(unittest.TestCase):
    def test_flow_defaults(self):
        self.assertEqual(chunks.FLAGS["flow_steps"].default, 10)
        self.assertEqual(chunks.FLAGS["flow_sampling"].default, "random")

    def test_evaluation_draws_are_paired_and_independent_of_collection(self):
        env = chunks.ChunkEnv(ToyEnv(True), ToyPolicy(), horizon=2)
        draws = []

        def sample(obs, *, bc_action, seed, argmax, log):
            self.assertTrue(log)
            self.assertEqual(argmax, seed is None)
            draws.append(None if seed is None else tuple(np.asarray(seed).tolist()))
            return np.zeros_like(bc_action), {"bc_actions": 0.}

        agent = SimpleNamespace(sample_actions=sample)
        rollout_key, _ = jax.random.split(jax.random.PRNGKey(0))
        eval_key = jax.random.PRNGKey(100000)
        env.reset()
        row, *_ = chunks.decision(env, agent, actor_key=chunks.indexed_key(rollout_key, 0))
        np.testing.assert_array_equal(row["actions"], [0., 0.])
        np.testing.assert_array_equal(row["bc_actions"], [1., 2.])
        next_train_key = chunks.indexed_key(rollout_key, 1)
        with patch.object(chunks, "FLAGS", SimpleNamespace(n_eval_trajs=2)):
            for _ in range(2):
                chunks.evaluate(env, agent, actor_key=eval_key)
        # Two episodes of two decisions each, repeated for the next checkpoint.
        self.assertEqual(len(draws), 9)
        self.assertEqual(draws[1:5], draws[5:9])
        self.assertEqual(len(set(draws[:5])), 5)
        self.assertEqual(draws[4], tuple(jax.random.fold_in(jax.random.fold_in(eval_key, 1), 1).tolist()))
        env.reset()
        chunks.decision(env, agent, actor_key=chunks.indexed_key(rollout_key, 1))
        self.assertEqual(draws[-1], tuple(next_train_key.tolist()))
        self.assertNotIn(draws[-1], draws[:-1])
        chunks.decision(env, agent)
        self.assertIsNone(draws[-1])

    def test_primitive_history_and_short_final_chunk(self):
        for success in (True, False):
            policy = ToyPolicy()
            env = chunks.ChunkEnv(ToyEnv(success), policy, horizon=2, discount=.5)
            env.reset()
            first, _, done, _, _ = chunks.decision(env, None)
            self.assertFalse(done)
            final, _, done, _, _ = chunks.decision(env, None)
            self.assertTrue(done)
            self.assertEqual(policy.histories, [[0., 0.], [1., 2.]])
            self.assertEqual((first["rewards"], first["discounts"]), (2., .25))
            self.assertEqual((final["length"], final["rewards"], final["discounts"]), (1, 1., .5))
            self.assertEqual(final["masks"], float(not success))
            env.reset()
            env.propose()
            self.assertEqual(policy.histories[-1], [0., 0.])
