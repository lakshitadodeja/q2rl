# Seed 0 results

Q2RL with the full-data Diffusion Policy (epoch 8) as the BC policy on robomimic Lift (state).
The policy predicts 16 actions and executes only the first one, re-predicting every step. The run
has 500k online steps and is evaluated every 20k steps on 20 episodes. Setup:
[`../../README.md`](../../README.md).

**Interactive page:** [open in the browser](https://raw.githack.com/lakshitadodeja/q2rl/diffusion/diffusion_q2rl_lift/results/seed0/index.html)
(no login; hover a chart to read each evaluation). The page is [`index.html`](index.html) in this folder.

![Success rate, BC action fraction, Q values and episode length over 500k online steps](q2rl_dp_lift_seed0.png)

## Summary

| Online step | Success rate | BC action fraction | Avg. episode length | Q of RL action | Q of BC action |
|---|---|---|---|---|---|
| 0 (before RL training) | 0.45 | 0.79 | 230 | -86.9 | -83.7 |
| 20k | 0.50 | 0.19 | 187 | -60.9 | -84.8 |
| 40k | 0.75 | 0.21 | 115 | -44.5 | -78.1 |
| 60k | 0.90 | 0.10 | 76 | -33.8 | -74.4 |
| 80k | 1.00 | 0.00 | 39 | -24.1 | -81.5 |
| 160k | 0.95 | 0.04 | 49 | -23.5 | -76.5 |
| 480k (last evaluation) | 1.00 | 0.00 | 34 | -19.5 | -73.7 |

- The base Diffusion Policy alone reaches 53% (16/30) with the same one-action execution.
- Success reaches 100% at 80k online steps. Of the 20 evaluations after that, 19 are 100% and one
  (160k) is 95%, i.e. one failure in 20 episodes.
- Q2RL picks the BC action less and less as the RL action's Q rises above the BC action's. From
  80k on it almost always picks the RL action (0–4% BC).
- Episodes end on success, so the average length falls from 230 steps to about 35.
- The 0k evaluation comes after Q estimation but before any online update, with Q2RL already choosing
  between the BC and RL actions. That is why it differs from the 53% of the base policy alone; with
  20 episodes, the uncertainty near 50% is about ±11 points.
- The last evaluation is at 480k: the run ends at 500k without evaluating there.
- One seed only so far.

## Files

| File | Contents |
|---|---|
| [`q2rl_dp_lift_seed0_eval.csv`](q2rl_dp_lift_seed0_eval.csv) | All 25 evaluations. `online_step` is the logged `step` minus 30,000 (the 100 × 300 initial rollout steps) |
| [`metrics_part1_job9539649.jsonl`](metrics_part1_job9539649.jsonl) | Every logged metric of part 1 (online steps 0–300k), as written by the run |
| [`metrics_part2_job9550900.jsonl`](metrics_part2_job9550900.jsonl) | The same for part 2 (300k–500k), resumed from part 1's saved state |
| [`q2rl_dp_lift_seed0_jobs.csv`](q2rl_dp_lift_seed0_jobs.csv) | The two Slurm jobs: start, end, hours, GPU |
| [`../../base_policy_eval/dp_base_exec1_screen.csv`](../../base_policy_eval/dp_base_exec1_screen.csv) | The base-policy screen of the eight full-data checkpoints (30 episodes each) |

Run time: 65.6 h for part 1 (RTX A5000) and 40.4 h for part 2 (RTX 3090), 106 h in total. Part 2
continued from part 1's saved state (networks, optimizer, replay buffer, step count, RNG states);
the 16 steps of the episode still running when the state was saved were dropped.
