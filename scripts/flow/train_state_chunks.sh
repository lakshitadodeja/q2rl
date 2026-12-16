#!/usr/bin/env bash
# Run one low-dimensional Q2RL experiment from the repository root.
set -euo pipefail
usage() {
    echo "Usage: bash $0 {lift|can} {gaussian|flow} CHECKPOINT NEW_RUN_DIR SEED [FLOW_Q_WEIGHT]" >&2
    exit 2
}
[[ $# == 5 || $# == 6 ]] || usage
task=$1
actor=$2
checkpoint=$3
out=$4
seed=$5
[[ $seed =~ ^[0-9]+$ ]] || usage
case "$task" in
    lift) isolation=--noisolate_fmp ;;
    can) isolation=--isolate_fmp ;;
    *) usage ;;
esac
args=(--rl_actor="$actor")
case "$actor" in
    gaussian) [[ $# == 5 ]] || usage ;;
    flow)
        args+=(--flow_steps=10 --flow_sampling=random)
        if [[ $# == 6 ]]; then args+=(--flow_q_weight="$6"); fi
        ;;
    *) usage ;;
esac
[[ -f "$checkpoint" && -r "$checkpoint" ]] || { echo "Cannot read $checkpoint" >&2; exit 1; }
mkdir -p "$(dirname "$out")"
mkdir "$out"
out=$(cd "$out" && pwd -P)
export PYTHONPATH="$PWD/robomimic:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export USE_FLAX=0 MUJOCO_GL=disable XLA_PYTHON_CLIENT_PREALLOCATE=false
export FMP_FAILURE_DIR="$out"
exec "${PYTHON:-python}" -u -m main.q2rl.q2rl_state_chunks \
    --config=experiments/configs/train_config.py:robosuite_q2rl \
    --env="$task" --seed="$seed" "$isolation" "${args[@]}" \
    --resume_path_bc="$checkpoint" --chunk_horizon=5 --record_video=False \
    --max_traj_length=300 --num_eval_rollouts=100 --num_q_est_steps=20000 \
    --num_online_steps=500000 --eval_interval=20000 --n_eval_trajs=20 \
    --save_interval=50000 --replay_buffer_capacity=550000 \
    --batch_size=256 --utd=4 --reward_scale=5 --bc_weight=0.3 \
    --progress_path="$out/progress.jsonl" --save_dir="$out/agent"
