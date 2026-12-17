# Q2RL compatibility with the Flow / Diffusion robomimic framework

The bundled framework is robomimic 0.5.0, based on commit
`d309eaecc18acf4152a830a895a6984b8ac71b05`. This change adapts Q2RL's
robosuite entry points to that existing framework. It does not replace the
upstream training or checkpoint code.

## Changes

- Load a frozen `flow_policy` checkpoint as the BC policy for Lift and Can.
  The BC value alone defines the BC score in Q estimation and action gating.
  The BC log-probability and entropy fields are both zero.
- Give Q2RL a single state from the underlying RoboSuite simulator. The Flow
  policy tracks its own observation history and steps through its action queue
  once per environment step.
- Reset BC history on each training / evaluation episode, and use a separate
  checkpoint-loaded policy for evaluation so it cannot change training history.
- Pass raw images to `RolloutPolicy`, which scales and changes their layout
  once. Share the observation mapping between collection and evaluation.
- Add `--record_video=False` for headless checks. Low-dimensional runs with
  both rendering and video disabled do not request an offscreen renderer.
- Align Hugging Face Hub to 0.23.4, required by the bundled framework and
  diffusers 0.11.1. Pin OpenCV to 4.11.0.86 for the NumPy 1.26.4 environment.
  Regenerate `uv.lock`: it previously still described robomimic 0.3.0 and
  omitted diffusers. Lock resolution is not proof of a full CUDA installation.

The warmup target is the Monte Carlo return from FMP rollouts. At evaluation
and during online interaction, the gate compares the learned BC value with
the RL critic's value for the RL action. The Gaussian actor retains its own
log-probability and entropy calculations. The separate image entry point
still uses the legacy density adapter.

## Installation and CPU checks

Use a separate checkout and environment. The root dependency profile describes
the original Linux / CUDA Q2RL environment (robosuite 1.4.1, MuJoCo 3.1.6).
It is not the Oscar v15 environment (robosuite 1.5.1, MuJoCo 3.2.3).
Do not sync this profile into an environment used by a running experiment.
Simulator and dataset versions must be checked separately from robomimic.

For a new Linux checkout with uv:

```bash
uv sync --locked --python 3.10
source .venv/bin/activate
export PYTHONPATH="$PWD/robomimic:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export USE_FLAX=0
python -m unittest discover -s tests -p test_robomimic_compat.py -v
python scripts/compat/check_robomimic.py --report results/compat/imports.json
```

If using a separately prepared environment, install the local package there
with `python -m pip install --no-deps -e ./robomimic` after satisfying its
dependencies. Verify both `robomimic.__file__` and installed package metadata;
the diagnostic rejects a source / installed-version mismatch.

## Real checkpoint and short rollout checks

Run in an allocated CPU compute session using a trusted local Flow Matching
checkpoint and its matching simulator version.

```bash
USE_FLAX=0 python scripts/compat/check_robomimic.py \
  --checkpoint /absolute/path/to/flow.pth \
  --rollouts 2 --horizon 40 --report results/compat/flow_rollouts.json
```

The diagnostic covers model loading and short rollouts. To exercise the
state-based Q2RL replay, warmup, gating, online updates and evaluation, run
this smoke check in the same environment. Use the original five-seed launchers
only as records of the old GMM experiments.

```bash
export PYTHONPATH="$PWD/robomimic:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export USE_FLAX=0 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= MUJOCO_GL=disable
python -m main.q2rl.q2rl_robosuite \
  --config=experiments/configs/train_config.py:robosuite_q2rl \
  --env=lift --resume_path_bc=/absolute/path/to/flow.pth --group=fmp-smoke \
  --get_new_rollouts --num_eval_rollouts=1 --num_q_est_steps=1 \
  --num_online_steps=4 --max_traj_length=2 --batch_size=2 \
  --replay_buffer_capacity=64 --eval_interval=1 --n_eval_trajs=1 \
  --render=False --record_video=False --debug \
  --save_dir=results/compat/fmp-smoke
```

Start warmup by collecting FMP rollouts. If you save those rollouts with
`--replay_path`, the file records the checkpoint's SHA-256 digest so a
later run can verify it is using data from the same FMP.

## State-based chunk policies

Use `main.q2rl.q2rl_state_chunks` for chunked Q2RL with a frozen Flow
Matching checkpoint. For a short local comparison, set `PYTHON` to the
interpreter for this environment and use a new output directory.

```bash
COMPARE_ACTORS=1 bash scripts/flow/compare_state_chunks.sh \
  /absolute/path/to/can.pth results/can-chunks can --seed=0 --bc_weight=0.3
```

Both arms execute up to five actions per decision. The Gaussian arm uses its
mode for gating. The Flow arm defaults to `--flow_steps=10 --flow_sampling=random`.
It proposes one random chunk for each gate decision during collection and
evaluation. Use `--flow_sampling=zero` for a deterministic Flow proposal.
Both settings use fresh noise for online actor updates and TD targets. Only
the environment interaction uses the gate. Evaluation starts from seed
`100000 + seed` and indexes Flow draws by episode and decision.

Flow warmup fits collected BC actions. Online matching targets the frozen
BC proposal even when the gate selects the RL action. Squared velocity
errors are summed across chunk coordinates and averaged across samples.
Online JSONL metrics report the latest update at each evaluation point.
`weighted_fm_loss` and `weighted_q_loss` sum to `actor_loss`. The Q term
includes the minus sign. With `--flow_q_weight=0`, the trainer skips the
actor Q calculation and omits `predicted_q_actor`. See the
[online objectives](../README.md#training-and-evaluation) for the defaults.

## Validation scope

Local CPU checks cover chunk execution, gradients, observation handling,
and the two actor paths. The short Can checks use a local epoch 30 checkpoint.
The formal training configuration uses Can epoch 28. Reproducing hardware
timings and success rates requires full runs on the target simulator stack.
