"""Q2RL's BC query interface on the pinned robomimic 0.5.0 framework."""

import numpy as np
import torch
import torch.distributions as D

from robomimic.algo.bc import BC_GMM, BC_RNN_GMM
from robomimic.utils import tensor_utils as TensorUtils

from backend.common.bc_consistent_query import consistent_query_bc, legacy_gmm_entropy


@torch.no_grad()
def propose_chunk(policy, observation, horizon):
    """Replan once and consume only the requested prefix of the action queue."""
    policy.policy.action_queue.clear()
    return np.concatenate([policy(ob=observation) for _ in range(horizon)])


class FlowMatchingBCPolicy:
    """Query a frozen flow policy for the state-based Q2RL experiment."""

    def __init__(self, policy, *, replan_each_step=False):
        self.policy = policy
        self.replan_each_step = replan_each_step

    def start_episode(self):
        self.policy.start_episode()

    @torch.no_grad()
    def __call__(self, ob, log_prob=False):
        if self.replan_each_step:
            action = propose_chunk(self.policy, ob, 1)
        else:
            action = self.policy(ob=ob)
        if log_prob:
            # The shared evaluator still expects these two BC fields.
            return action, 0.0, 0.0
        return action


class RobomimicPolicyAdapter:
    """Keep density queries outside upstream RolloutPolicy.

    Action-only calls also work for Flow / Diffusion and retain their queues.
    Density queries currently support non-tanh MLP and RNN GMM BC only.
    """

    def __init__(self, policy, *, fix_logprob_entropy=True,
                 old_gmm_entropy=False, require_density=False):
        self.policy = policy
        self.fix_logprob_entropy = fix_logprob_entropy
        self.old_gmm_entropy = old_gmm_entropy
        if require_density:
            self.validate_density_support()

    def validate_density_support(self):
        algo = self.policy.policy
        if not isinstance(algo, (BC_GMM, BC_RNN_GMM)):
            raise NotImplementedError(
                f"Q2RL density queries do not support {type(algo).__name__}. "
                "Use action-only rollout for Flow / Diffusion. A probability estimator "
                "is unavailable; the state-based Flow Matching Q2RL pipeline uses only the BC value term."
            )
        if getattr(algo.nets["policy"], "use_tanh", False):
            raise NotImplementedError("Q2RL density queries do not yet support tanh GMMs.")
        if self.policy.action_normalization_stats is not None:
            raise NotImplementedError(
                "Q2RL density queries require unnormalized actions; transformed "
                "actions need a matching density transformation."
            )

    def start_episode(self):
        self.policy.start_episode()

    def __call__(self, ob, log_prob=False):
        if not log_prob:
            # Upstream 0.5.0 has no log_prob keyword, including log_prob=False.
            with torch.no_grad():
                return self.policy(ob=ob)
        self.validate_density_support()
        with torch.no_grad():
            if self.fix_logprob_entropy:
                return consistent_query_bc(
                    self.policy, ob, old_gmm_entropy=self.old_gmm_entropy
                )
            return self._legacy_query(ob)

    def _legacy_query(self, ob):
        """Preserve --nofix_logprob_entropy's two-pass GMM ablation.

        Matches the old bundled BC_GMM / BC_RNN implementation (d565ab0):
        RNN actions use carried state, scores use a fresh-state forward pass,
        log probabilities are clipped, and entropy uses the legacy formula.
        """
        algo = self.policy.policy
        net = algo.nets["policy"]
        obs = self.policy._prepare_observation(ob)
        if isinstance(algo, BC_RNN_GMM):
            action = algo.get_action(obs_dict=obs)
            obs_to_score = algo._open_loop_obs if algo._rnn_is_open_loop else obs
            dist = net.forward_train(TensorUtils.to_sequence(obs_to_score), goal_dict=None)
        else:
            dist = net.forward_train(obs, goal_dict=None)
            action = algo.get_action(obs_dict=obs)
        if not isinstance(dist, D.MixtureSameFamily):
            raise TypeError("Legacy Q2RL scoring requires a Gaussian mixture.")
        log_prob = dist.log_prob(action).clamp(min=-100, max=1e20)
        entropy = legacy_gmm_entropy(dist)
        return (
            TensorUtils.to_numpy(action).reshape(-1).astype(np.float32),
            TensorUtils.to_numpy(log_prob).reshape(1).astype(np.float32),
            TensorUtils.to_numpy(entropy).reshape(1).astype(np.float32),
        )
