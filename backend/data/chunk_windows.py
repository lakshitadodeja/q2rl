"""Overlapping chunk transitions for Q-chunking.

The agent acts in chunks of h actions, but the critic can learn from the h-step window that
starts at ANY environment step, not only from the windows that line up with executed chunks.
This is how the Q-chunking code samples its replay buffer
(https://github.com/colinqiyangli/qc, utils/datasets.py: sample_sequence).
"""
import numpy as np


def overlapping_chunk_transitions(steps, chunks, h, discount):
    """Turn one finished episode into chunk transitions, one per usable start step.

    steps:  per environment step, dict(observations, next_observations, actions (D,), rewards,
            masks); masks is 0 where the critic must not bootstrap.
    chunks: {start step: dict(actions (h*D,), bc_actions (h*D,), bc_probs, bc_entropy)} for the
            chunks the agent chose.

    Windows that would run past the end of the episode are left out, because their missing
    actions do not exist. The one exception is the last executed chunk when the episode ended
    inside it: its full chosen chunk is known, so it is kept.

    ``bc_valid`` is 1 where bc_actions is a real BC proposal for that observation (the starts in
    ``chunks``) and 0 elsewhere; the actor's BC loss must skip the latter.
    """
    n = len(steps)
    out = []
    for t in range(n):
        chunk = chunks.get(t)
        if t + h > n and chunk is None:
            continue
        window = steps[t : t + h]
        if chunk is not None:
            actions = chunk["actions"]
        else:
            actions = np.concatenate([s["actions"] for s in window])
        out.append(dict(
            observations=window[0]["observations"],
            next_observations=window[-1]["next_observations"],
            actions=actions,
            rewards=sum(discount ** i * s["rewards"] for i, s in enumerate(window)),
            masks=float(min(s["masks"] for s in window)),
            dones=0.0,
            bc_probs=chunk["bc_probs"] if chunk is not None else 0.0,
            bc_entropy=chunk["bc_entropy"] if chunk is not None else 0.0,
            bc_actions=chunk["bc_actions"] if chunk is not None else np.zeros_like(actions),
            bc_valid=1.0 if chunk is not None else 0.0,
            start=t,
        ))
    out[-1]["dones"] = 1.0    # closes the episode in the replay buffer
    return out
