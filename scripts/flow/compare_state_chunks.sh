#!/usr/bin/env bash
# Run the two arms sequentially on the same device. Output directory must be new.
set -eu
checkpoint=$1
out=$2
task=${3:-can}
mkdir "$out"
out=$(cd "$out" && pwd)
export PYTHONPATH="$PWD/robomimic:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export USE_FLAX=0
# Default to the original horizon comparison. Set COMPARE_ACTORS=1 for h=5.
arms=(1 4)
if [[ ${COMPARE_ACTORS:-0} == 1 ]]; then
    arms=(gaussian flow)
fi
for arm in "${arms[@]}"; do
    h=$arm
    label=h$arm
    actor=gaussian
    if [[ $arm == gaussian || $arm == flow ]]; then
        h=5
        label=$arm
        actor=$arm
    fi
    "${PYTHON:-python}" -m main.q2rl.q2rl_state_chunks \
        --rl_actor="$actor" --env="$task" --resume_path_bc="$checkpoint" --chunk_horizon="$h" \
        --config=experiments/configs/train_config.py:robosuite_q2rl \
        --num_eval_rollouts=2 --num_q_est_steps=32 --num_online_steps=600 \
        --max_traj_length=300 --n_eval_trajs=3 --eval_interval=600 \
        --batch_size=64 --utd=4 --reward_scale=5 --record_video=False \
        --save_dir="$out/agent-$label" --progress_path="$out/$label.jsonl" \
        "${@:4}" >"$out/$label.log" 2>&1
done
