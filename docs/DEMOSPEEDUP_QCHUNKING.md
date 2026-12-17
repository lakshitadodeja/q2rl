# DemoSpeedup + Q-chunking: common branch

Merges three lines of work: `diffusion`, DemoSpeedup-style log pi + H for the Diffusion Policy, and
`Flow-Matching` (Q-chunking with Gaussian or Flow RL actors). Both trainers are kept and share one
agent, `backend/agents/q2rl_robosuite.py`.

| | Diffusion Policy trainer | Flow Matching trainer |
|---|---|---|
| Entry point | `main/q2rl/q2rl_robosuite_diffusion.py --chunk_h=5 --chunk_overlap=True` | `main/q2rl/q2rl_state_chunks.py --chunk_horizon=5` |
| Q of the BC action | V + log pi + H (`--dp_bc_logprob=gaussian` or `kde`; `none` = V) | V |
| RL actor | Gaussian | Gaussian or Flow |
| Chunk given to the agent | flat, 5 x 7 = 35 | flat, 5 x 7 = 35 |
| Online replay buffer | 5-step window from every environment step | executed chunks only |
| Bootstrap discount | 0.99^5 | 0.99^(steps executed) |
| Returns | from per-step rewards | from per-step rewards |
| Wrapper | `ActionChunkWrapper` in `backend/common/dp_bc_query.py` | `ActionChunkWrapper` in `backend/envs/wrappers/action_chunk.py` |

## The one semantic conflict

`Flow-Matching` removed log pi + H from the shared agent, which would silently turn DemoSpeedup off.
The agent now has a config switch, `use_bc_density`:

- `False` (default): Q_BC = V, whatever density values are passed. Flow Matching behaviour is unchanged.
- `True` (set by the Diffusion Policy trainer): Q_BC = V + log pi + H, in Q estimation and in the gate.

`tests/test_bc_density_switch.py` covers both settings.

## Still separate

- The two chunk wrappers and replay buffers do the same job and could become one.
- The Flow RL actor is not connected to the Diffusion Policy trainer.
- The Flow Matching trainer has no log pi + H estimate.
