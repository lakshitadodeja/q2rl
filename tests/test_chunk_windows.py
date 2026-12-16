"""Q-chunking data path: ActionChunkWrapper -> per-step returns -> overlapping windows -> buffer.

Run from outside the repo root: PYTHONPATH=<repo>/diffusion_q2rl_lift/pypath USE_FLAX=0 python <repo>/tests/test_chunk_windows.py
"""
import sys

import gym
import numpy as np
from absl import flags

import backend.envs.env_common as env_common
from backend.common.dp_bc_query import ActionChunkWrapper
from backend.data.chunk_windows import overlapping_chunk_transitions
from backend.data.replay_buffer import ReplayBuffer_Q2RL

F = flags.FLAGS
for name, define, value in (("env", flags.DEFINE_string, "lift"), ("reward_scale", flags.DEFINE_float, 5.0),
                            ("reward_bias", flags.DEFINE_float, -1.0)):
    if name not in F:
        define(name, value, "")
F(sys.argv[:1])
H, G, D = 5, 0.99, 7


class Env:
    """Counts steps; success (truncated) at step `succeed`, timeout (terminated) at 300."""
    action_space = gym.spaces.Box(-1, 1, (D,), np.float32)
    observation_space = gym.spaces.Box(-np.inf, np.inf, (3,), np.float64)

    def __init__(self, succeed=None):
        self.succeed = succeed

    def reset(self):
        self.t = 0
        return np.full(3, 0.0), {}

    def step(self, a):
        self.t += 1
        ok = self.t == self.succeed
        return np.full(3, float(self.t)), (4.0 if ok else -1.0), self.t == 300, ok, {}


def run(succeed, overlap):
    env, rng = ActionChunkWrapper(Env(succeed), H, G), np.random.default_rng(0)
    ob, _ = env.reset()
    steps, chunks, done = [], {}, False
    while not done:
        a = rng.uniform(-1, 1, H * D).astype(np.float32)
        nob, r, term, trunc, _ = env.step(a)
        chunks[len(steps)] = dict(observations=ob, next_observations=nob, actions=a, rewards=r,
                                  masks=1.0 - trunc, dones=float(term or trunc), bc_probs=2.0,
                                  bc_entropy=3.0, bc_actions=a + 1)
        for s in env.last_chunk_steps:
            s["masks"] = 1.0 - s["truncated"]
            steps.append(s)
        ob, done = nob, term or trunc
    ret = env_common.calc_return_to_go("lift", [s["rewards"] for s in steps], [s["masks"] for s in steps], G)
    buf = ReplayBuffer_Q2RL(env.observation_space, env.action_space, 1000, seed=0, discount=G ** H, with_bc_valid=overlap)
    if overlap:
        new = overlapping_chunk_transitions(steps, chunks, H, G)
        starts = [t.pop("start") for t in new]
    else:
        starts, new = list(chunks), list(chunks.values())
    aligned = {t: dict(c) for t, c in chunks.items()}
    for t in new:
        buf.insert(t, traj_mc_returns=ret[starts] if t is new[-1] else None)
    return buf, starts, steps, aligned


for succeed in (None, 43, 45, 3):
    n = succeed or 300
    buf, starts, steps, aligned = run(succeed, True)
    d = {k: v[:len(buf)] for k, v in buf.dataset_dict.items()}
    last = (n - 1) // H * H
    assert starts == sorted(set(range(max(0, n - H + 1))) | {last}), starts
    for i, t in enumerate(starts):
        m = min(H, n - t)
        assert d["observations"][i][0] == t and d["next_observations"][i][0] == t + m
        assert np.array_equal(d["actions"][i][:m * D], np.concatenate([s["actions"] for s in steps[t:t + m]]))
        assert np.isclose(d["rewards"][i], sum(G ** j * steps[t + j]["rewards"] for j in range(m)))
        assert d["masks"][i] == (0.0 if succeed and t + m == n else 1.0)
        expect = -100.0 if succeed is None else sum(G ** j * steps[t + j]["rewards"] for j in range(n - t))
        assert np.isclose(d["mc_returns"][i], expect, atol=1e-3), (t, d["mc_returns"][i], expect)
        assert d["bc_valid"][i] == (t % H == 0)
        if t in aligned:   # identical to the transition of the executed chunk
            for k in ("observations", "next_observations", "actions", "rewards", "masks", "bc_actions", "bc_probs"):
                assert np.allclose(d[k][i], aligned[t][k]), (t, k)
    assert len(buf._allow_idxs) == len(starts) and d["dones"].sum() == 1
    b2, s2, _, _ = run(succeed, False)
    print(f"succeed={succeed}: {len(b2)} aligned -> {len(buf)} overlapping transitions, return at start {d['mc_returns'][0]:.2f}")
    assert s2 == list(range(0, n, H)) and "bc_valid" not in b2.dataset_dict
print("ALL PASSED")
