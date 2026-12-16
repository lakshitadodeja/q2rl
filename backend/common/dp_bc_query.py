"""Adapter that lets a robomimic Diffusion Policy checkpoint stand in for Q2RL's GMM BC policy.

Q2RL calls ``bc_query(ob=<single-frame robomimic obs>, log_prob=True)`` and expects
``(action, log_prob, entropy)``. A robomimic Diffusion Policy differs in three ways:

1. No tractable log-prob / entropy. Q2RL uses them in
   ``target_q_bc = mc_returns + bc_probs + bc_entropy`` and ``bc_q = v + bc_log_prob +
   bc_entropy`` (backend/agents/q2rl_robosuite.py). ``logprob_estimator`` chooses:

   - ``"none"`` (default): both are 0.0, so the two terms reduce to the Monte Carlo return
     and V (V_BC gating, phase 1). The action comes from the policy exactly as before.
   - ``"gaussian"`` / ``"kde"`` (DemoSpeedup-style sampling estimate): for the current
     observation, ``num_samples + 1`` action chunks are denoised in one batch. Sample 0 is
     the executed BC action; the other ``num_samples`` give the distribution of the current
     step's action, fitted either as a diagonal Gaussian or as a Gaussian KDE (Scott's-rule
     bandwidth per dimension). The executed action is scored under that fit (held out, so it
     is not scored under a fit that includes itself) and the fit's entropy is returned.
     Both are in nats, in the environment's action space, like the GMM BC's values.
     Each batch element has independent noise, so the executed action has the same
     distribution as with ``"none"``.
2. Observation history. The policy was trained with ``observation_horizon`` (To) stacked
   frames; robomimic normally gets them from FrameStackWrapper. Here the last To frames are
   kept and the first frame of an episode is repeated, as FrameStackWrapper does on reset.
3. Action chunking. The policy predicts ``prediction_horizon`` actions (starting one step in
   the past) and executes ``action_horizon`` of them, starting at the current step, from a
   queue before replanning. ``exec_horizon`` overrides how many are executed at inference;
   ``exec_horizon=1`` predicts the chunk and executes only its first action, i.e. replans
   every step (the setting agreed for the Diffusion/Flow Q2RL experiments). ``drop_plan()``
   empties the queue so the next query replans (--dp_replan_on_rl_action).

Each instance must belong to exactly one environment: call ``reset()`` whenever that
environment resets (``ResetsBC`` does this automatically). The finetune env and the eval
env therefore need separate instances, each with its own loaded policy, because the action
queue lives inside the policy object. With an estimator, the queue is this object's own
plan of sampled chunks instead of the policy's queue.

Q-chunking (``chunk_h`` > 1): every call starts a new plan and returns the first ``chunk_h``
actions of the chunk flattened to one (chunk_h * D,) vector, executed open loop by
``ActionChunkWrapper`` as one MDP step. log pi and H are then those of the whole chunk: the
fit is over the chunk_h * D flattened sample vectors (for the diagonal Gaussian this equals
the sum of the per-step terms). The wrapper feeds the observations between chunk starts to
``observe()`` so the policy's frame history stays one frame per environment step.
"""
import collections

import numpy as np
import torch

from backend.envs.wrappers.robosuite_state import RobosuiteStateWrapper


LOG_2PI = np.log(2.0 * np.pi)
LOGPROB_ESTIMATORS = ("none", "gaussian", "kde")


def _logsumexp(x, axis):
    m = np.max(x, axis=axis, keepdims=True)
    return np.squeeze(m, axis) + np.log(np.sum(np.exp(x - m), axis=axis))


def gaussian_logprob_entropy(action, samples, min_std):
    """Diagonal-Gaussian fit to ``samples`` (N, D): log-density of ``action`` (D,) and entropy, nats."""
    mu = samples.mean(axis=0)
    var = np.maximum(samples.var(axis=0, ddof=1), min_std ** 2)
    log_prob = -0.5 * np.sum(LOG_2PI + np.log(var) + (action - mu) ** 2 / var)
    entropy = 0.5 * np.sum(1.0 + LOG_2PI + np.log(var))
    return float(log_prob), float(entropy)


def kde_logprob_entropy(action, samples, min_std, bandwidth=None):
    """Gaussian KDE over ``samples`` (N, D): log-density of ``action`` and entropy, nats.

    Bandwidth per dimension: ``bandwidth`` if given, else Scott's rule
    ``std_d * N ** (-1 / (D + 4))`` with ``std_d`` floored at ``min_std``. The entropy is the
    leave-one-out resubstitution estimate ``-mean_i log p_{-i}(x_i)``.
    """
    n, d = samples.shape
    if bandwidth is None:
        h = np.maximum(samples.std(axis=0, ddof=1), min_std) * n ** (-1.0 / (d + 4))
    else:
        h = np.full(d, float(bandwidth))
    log_norm = -0.5 * d * LOG_2PI - np.sum(np.log(h))

    def log_kernels(x):  # (M, D) -> (M, N)
        z = (x[:, None, :] - samples[None, :, :]) / h
        return -0.5 * np.sum(z ** 2, axis=-1) + log_norm

    log_prob = _logsumexp(log_kernels(action[None]), axis=1)[0] - np.log(n)
    k = log_kernels(samples)
    np.fill_diagonal(k, -np.inf)
    entropy = -np.mean(_logsumexp(k, axis=1) - np.log(n - 1))
    return float(log_prob), float(entropy)


class DiffusionBCQuery:
    def __init__(self, rollout_policy, observation_horizon, exec_horizon=None,
                 logprob_estimator="none", num_samples=10, min_std=1e-2, kde_bandwidth=None,
                 chunk_h=1):
        self.policy = rollout_policy            # robomimic RolloutPolicy
        self.To = int(observation_horizon)
        self._frames = collections.deque(maxlen=self.To)
        algo_cfg = rollout_policy.policy.algo_config
        self.chunk_h = int(chunk_h)
        if self.chunk_h > 1:
            assert exec_horizon in (None, self.chunk_h), "with chunk_h, exec_horizon must equal it"
            exec_horizon = self.chunk_h
        if exec_horizon is not None:
            # Only the number of executed actions changes; the network still predicts the
            # same chunk. The action queue is rebuilt with this length on every reset().
            assert 1 <= exec_horizon <= algo_cfg.horizon.action_horizon, exec_horizon
            with algo_cfg.values_unlocked():
                algo_cfg.horizon.action_horizon = int(exec_horizon)
        self.exec_horizon = int(algo_cfg.horizon.action_horizon)
        assert logprob_estimator in LOGPROB_ESTIMATORS, logprob_estimator
        self.estimator = logprob_estimator
        self.num_samples = int(num_samples)
        self.min_std = float(min_std)
        self.kde_bandwidth = kde_bandwidth
        if self.estimator != "none":
            assert self.num_samples >= 2, "need at least 2 samples to fit a distribution"
        self._plan = None       # (num_samples + 1, exec_horizon, D) sampled chunks, env space
        self._plan_idx = 0

    def reset(self):
        """Start a new episode: clear the action queue and the observation history."""
        self.policy.start_episode()
        self._frames.clear()
        self._plan = None

    def drop_plan(self):
        """Discard the remaining planned actions; the next query replans."""
        self.policy.policy.action_queue.clear()
        self._plan = None

    def observe(self, ob):
        """Add an observation the policy saw but was not queried on (inside an executed chunk)."""
        self._stacked(ob)

    def _stacked(self, ob):
        if not self._frames:
            self._frames.extend([ob] * self.To)
        else:
            self._frames.append(ob)
        return {k: np.stack([f[k] for f in self._frames]) for k in ob}

    def _unnormalize(self, ac):
        """Normalized actions (..., D) -> environment actions, as RolloutPolicy.__call__ does."""
        stats = self.policy.action_normalization_stats
        if stats is None:
            return ac
        import robomimic.utils.obs_utils as ObsUtils
        import robomimic.utils.python_utils as PyUtils

        train_cfg = self.policy.policy.global_config.train
        keys = train_cfg.action_keys
        for k in keys:
            assert train_cfg.action_config[k].get("format", None) != "rot_6d", k
        shapes = {k: stats[k]["offset"].shape[1:] for k in stats}
        flat = ac.reshape(-1, ac.shape[-1])
        d = PyUtils.vector_to_action_dict(flat, action_shapes=shapes, action_keys=keys)
        d = ObsUtils.unnormalize_dict(d, normalization_stats=stats)
        return PyUtils.action_dict_to_vector(d, action_keys=keys).reshape(ac.shape)

    def _sample_plan(self, stacked_ob, n=None):
        """Denoise n (default num_samples + 1) chunks for one observation in one batch: (n, Ta, D)."""
        algo = self.policy.policy
        ob = self.policy._prepare_observation(stacked_ob)   # {k: (1, To, ...)}
        n = self.num_samples + 1 if n is None else n
        ob = {k: v.expand(n, *v.shape[1:]).contiguous() for k, v in ob.items()}
        with torch.no_grad():
            chunks = algo._get_action_trajectory(obs_dict=ob)  # (n, Ta, D), normalized
        return self._unnormalize(chunks.detach().cpu().numpy().astype(np.float64))

    def _call_chunk(self, ob, log_prob):
        """Q-chunking: a new plan every call; returns the flattened (chunk_h * D,) chunk."""
        plan = self._sample_plan(self._stacked(ob), n=1 if self.estimator == "none" else None)
        flat = plan[:, : self.chunk_h].reshape(plan.shape[0], -1)   # (n, chunk_h * D)
        action = flat[0].astype(np.float32)
        if not log_prob:
            return action
        if self.estimator == "none":
            return action, 0.0, 0.0
        if self.estimator == "gaussian":
            lp, ent = gaussian_logprob_entropy(flat[0], flat[1:], self.min_std)
        else:
            lp, ent = kde_logprob_entropy(flat[0], flat[1:], self.min_std, self.kde_bandwidth)
        return action, lp, ent

    def __call__(self, ob, log_prob=True, goal=None):
        if self.chunk_h > 1:
            assert goal is None, "goal-conditioned policies are not supported with chunk_h"
            return self._call_chunk(ob, log_prob)
        if self.estimator == "none":
            action = self.policy(ob=self._stacked(ob), goal=goal)
            if not log_prob:
                return action
            # V_BC only: Diffusion Policy has no tractable action log-probability or
            # entropy, so both are 0. This is NOT the true value (see the module docstring).
            return action, 0.0, 0.0

        assert goal is None, "goal-conditioned policies are not supported with an estimator"
        stacked = self._stacked(ob)
        if self._plan is None or self._plan_idx >= self._plan.shape[1]:
            self._plan = self._sample_plan(stacked)
            self._plan_idx = 0
        step = self._plan[:, self._plan_idx]                 # (N + 1, D)
        self._plan_idx += 1
        action = step[0].astype(np.float32)
        if not log_prob:
            return action
        if self.estimator == "gaussian":
            lp, ent = gaussian_logprob_entropy(step[0], step[1:], self.min_std)
        else:
            lp, ent = kde_logprob_entropy(step[0], step[1:], self.min_std, self.kde_bandwidth)
        return action, lp, ent


def raw_robosuite_env(rm_env):
    """Return the robosuite environment inside a robomimic env from ``env_from_checkpoint``.

    Newer robomimic (0.5.0 @ d309eae) wraps the env in FrameStackWrapper when the policy uses
    frame stacking (Diffusion Policy: 2 frames), so ``rm_env.env`` is robomimic's EnvRobosuite,
    not the robosuite env Q2RL expects. Q2RL's ignore_done / reward_shaping / horizon settings
    must go on the robosuite env, otherwise they silently have no effect. Frame stacking is
    handled by DiffusionBCQuery instead, so skipping the wrapper is safe.
    """
    from robomimic.envs.env_robosuite import EnvRobosuite

    e = rm_env
    while not isinstance(e, EnvRobosuite):
        e = e.env
    return e.env


class ActionChunkWrapper:
    """Runs a flattened chunk of h actions as one environment step (Q-chunking).

    ``step(action)`` executes the h actions in order and returns the observation after the last
    one, the in-chunk discounted reward sum ``sum_i discount**i * r_i``, and the flags of the
    last executed step; a chunk stops early when the episode ends. ``info["chunk_env_steps"]``
    is the number of environment steps executed. The agent's discount must be discount**h.
    ``last_chunk_steps`` lists those steps as dicts (observations, next_observations, actions,
    rewards, terminated, truncated), for per-step returns and overlapping chunk windows.
    The observations after steps 1..h-1 go to ``bc_query.observe`` (converted by ``to_bc_obs``)
    so the Diffusion Policy's frame history keeps one frame per environment step.
    """

    def __init__(self, env, h, discount, bc_query=None, to_bc_obs=None):
        import gym

        self.env, self.h, self.discount = env, int(h), float(discount)
        self.bc_query, self.to_bc_obs = bc_query, to_bc_obs
        base = env.action_space
        self.base_dim = int(base.shape[0])
        self.action_space = gym.spaces.Box(np.tile(base.low, self.h), np.tile(base.high, self.h),
                                           dtype=base.dtype)
        self.observation_space = env.observation_space
        self._ob = None
        self.last_chunk_steps = []

    def reset(self, *args, **kwargs):
        out = self.env.reset(*args, **kwargs)
        self._ob = out[0]
        return out

    def step(self, action):
        acts = np.asarray(action).reshape(self.h, self.base_dim)
        total = 0.0
        steps = []
        for i, a in enumerate(acts):
            ob, r, terminated, truncated, info = self.env.step(a)
            steps.append(dict(observations=self._ob, next_observations=ob, actions=a, rewards=r,
                              terminated=terminated, truncated=truncated))
            self._ob = ob
            total += (self.discount ** i) * r
            if terminated or truncated:
                break
            if i < self.h - 1 and self.bc_query is not None:
                self.bc_query.observe(self.to_bc_obs(ob))
        info = dict(info) if isinstance(info, dict) else {}
        info["chunk_env_steps"] = i + 1
        self.last_chunk_steps = steps
        return ob, total, terminated, truncated, info

    def __getattr__(self, name):
        return getattr(self.env, name)


class ResetsBC(RobosuiteStateWrapper):
    """RobosuiteStateWrapper that also resets its BC query object on every env reset."""

    def __init__(self, env, bc_query, **kwargs):
        self.bc_query = bc_query
        super().__init__(env, **kwargs)

    def reset(self, seed=None, options=None):
        self.bc_query.reset()
        return super().reset(seed=seed, options=options)
