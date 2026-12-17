# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
import hashlib
import json
import math
import os
import time
from functools import partial
from pathlib import Path

import gym
import h5py
import jax
import numpy as np
import torch
import tqdm
from absl import app, flags, logging
from flax.training import checkpoints
from ml_collections import config_flags

from backend.agents import agents
from backend.common import wandb
from backend.common.evaluation import evaluate_and_record_videos_q2rl_robosuite
from backend.common.robomimic_obs import get_robomimic_obs
from backend.common.robomimic_policy import FlowMatchingBCPolicy
from backend.common.wandb import WandBLogger
from backend.data.replay_buffer import ReplayBuffer_Q2RL

from backend.utils.timer_utils import Timer
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.torch_utils as TorchUtils
import robomimic.envs.env_base as EB
import robomimic.utils.env_utils as EnvUtils
from backend.envs.wrappers import RobosuiteStateWrapper

import pickle
from copy import deepcopy
FLAGS = flags.FLAGS

# env
flags.DEFINE_string("env", "lift", "Environment used by the Flow Matching checkpoint")
flags.DEFINE_float("reward_scale", 1.0, "Reward scale.")
flags.DEFINE_float("reward_bias", -1.0, "Reward bias.")
flags.DEFINE_float("discount", 0.99, "discount")
flags.DEFINE_integer("max_traj_length", 200, "Maximum trajectory length.", lower_bound=1)
flags.DEFINE_float(
    "clip_action",
    0.99999,
    "Clip actions to be between [-n, n]. This is needed for tanh policies.",
)

# training
flags.DEFINE_integer("num_eval_rollouts", 1_000_000, "Number of frozen base-policy rollouts.")
flags.DEFINE_integer("num_q_est_steps", 1_000_000, "Number of training steps for Q estimation.")
flags.DEFINE_integer("num_online_steps", 1_000_000, "Number of policy training steps.")

# agent
flags.DEFINE_enum("agent", "q2rl_rs", ["q2rl_rs"], "State-based Q2RL agent")

# experiment house keeping
flags.DEFINE_integer("seed", 0, "Random seed.")
flags.DEFINE_string(
    "save_dir",
    os.path.expanduser("~/q2rl_log"),
    "Directory to save the logs and checkpoints",
)
flags.DEFINE_string("resume_path_bc", "", "Path to the frozen Flow Matching checkpoint")
flags.DEFINE_bool("replan_each_step", False, "Predict a fresh Flow Matching chunk every environment step")
flags.DEFINE_bool("isolate_fmp", False, "Run FMP CUDA in a separate interpreter from JAX")
flags.DEFINE_string("resume_path_agent", "", "Path to resume for RL agent")
flags.DEFINE_integer("log_interval", 5_000, "Log every n steps")
flags.DEFINE_integer("eval_interval", 20_000, "Evaluate every n steps")
flags.DEFINE_integer("video_interval", 20_000, "Evaluate every n steps")
flags.DEFINE_integer("save_interval", 50_000, "Evaluate every n steps")
flags.DEFINE_integer("batch_size", 256, "batch size for training")
flags.DEFINE_integer("utd", 1, "update-to-data ratio of the critic")
flags.DEFINE_string("demo_path", None, "path to load the demo replay buffer from")
flags.DEFINE_string("data_filter_key", None, "Key to filter data")
flags.DEFINE_bool("get_demo_buffer", False, "Load demo trajs into demo buffer")
flags.DEFINE_bool(
    "fix_masks_and_done",
    True,
    "Mask collected transitions with 1-truncated rather than 1-done. The "
    "robosuite wrappers set truncated on task success and done at the time "
    "limit, so this is what stops the TD target bootstrapping past a terminal. "
    "Pass --nofix_masks_and_done for the old behavior.",
)


flags.DEFINE_integer(
    "n_eval_trajs", 20, "Number of trajectories to use for each evaluation."
)
flags.DEFINE_bool("deterministic_eval", True, "Whether to use deterministic evaluation")

# wandb
flags.DEFINE_string("exp_name", "", "Experiment name for wandb logging")
flags.DEFINE_string("project", "q2rl", "Wandb project folder")
flags.DEFINE_string("group", None, "Wandb group of the experiment")
flags.DEFINE_bool("debug", False, "If true, no logging to wandb")
flags.DEFINE_string("progress_path", None, "Write progress as local JSONL instead of initializing W&B")
flags.DEFINE_bool("get_new_rollouts", False, "get new rollouts")
flags.DEFINE_bool(
    "evaluate_base_policy_only", False,
    "Measure frozen FMP success using the Q-estimation rollout protocol, then exit.",
)
flags.DEFINE_string("replay_path", None, "path to load the replay buffer from")
flags.DEFINE_integer("replay_buffer_capacity", int(2e6), "Replay buffer capacity")

flags.DEFINE_bool("render", False, "Render the environment")
flags.DEFINE_bool("record_video", True, "Record evaluation videos")

flags.DEFINE_float("bc_weight", 0.3, "Initial BC weight")

config_flags.DEFINE_config_file(
    "config",
    None,
    "File path to the training hyperparameter configuration.",
    lock_config=False,
)

def print_green(x):
    return print("\033[92m {}\033[00m".format(x))


def checkpoint_sha256(path):
    digest = hashlib.sha256()
    with Path(path).expanduser().open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def record_progress(phase, *, metrics=None, **fields):
    if not FLAGS.progress_path:
        return
    point = dict(phase=phase, time=time.time(), **fields)
    if metrics is not None:
        values = {key: float(value) for key, value in metrics.items()}
        point["metrics"] = {key: value if math.isfinite(value) else None for key, value in values.items()}
    with Path(FLAGS.progress_path).expanduser().open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(point, allow_nan=False) + "\n")


def make_state_env(ckpt_dict, *, reward_shaping):
    robomimic_env, _ = FileUtils.env_from_checkpoint(
        ckpt_dict=ckpt_dict,
        render=FLAGS.render,
        render_offscreen=FLAGS.render or FLAGS.record_video,
        verbose=True,
    )
    # Q2RL needs the raw single-frame observations from the simulator.
    # The Flow policy maintains its observation history internally.
    suite_env = robomimic_env.base_env
    suite_env.ignore_done = False
    suite_env.reward_shaping = reward_shaping
    suite_env.horizon = FLAGS.max_traj_length
    return RobosuiteStateWrapper(
        suite_env, reward_scale=FLAGS.reward_scale, reward_bias=FLAGS.reward_bias
    )


def collect_base_policy_rollouts(env, policy, *, on_transition=None):
    successes = 0
    environment_steps = 0
    episodes = FLAGS.num_eval_rollouts
    record_progress("collecting", episodes=0, total_episodes=episodes)
    for rollout_index in tqdm.tqdm(range(episodes)):
        observation, _ = env.reset()
        policy.start_episode()
        done = success = False
        while not done and not success:
            action = policy(ob=get_robomimic_obs(observation))
            next_observation, reward, done, success, _ = env.step(action)
            if on_transition is not None:
                mask = 1.0 - success if FLAGS.fix_masks_and_done else 1.0 - done
                on_transition(dict(
                    observations=observation,
                    next_observations=next_observation,
                    actions=action,
                    rewards=reward,
                    masks=float(mask),
                    dones=1.0 if done or success else 0,
                    bc_probs=0.0,
                    bc_entropy=0.0,
                    bc_actions=action,
                ))
            observation = next_observation
            environment_steps += 1
        successes += int(success)
        record_progress(
            "collecting", episodes=rollout_index + 1, total_episodes=episodes,
            environment_steps=environment_steps, successes=successes,
        )
    return successes, environment_steps


def main(_):
    if not FLAGS.resume_path_bc:
        raise app.UsageError("Pass --resume_path_bc with a Flow Matching checkpoint.")
    if FLAGS.evaluate_base_policy_only and (
        not FLAGS.progress_path or not FLAGS.replan_each_step or FLAGS.num_eval_rollouts < 1
    ):
        raise app.UsageError(
            "Base-policy evaluation requires --progress_path, --replan_each_step "
            "and a positive --num_eval_rollouts."
        )
    if FLAGS.progress_path:
        if FLAGS.record_video:
            raise app.UsageError("Pass --record_video=False for local progress logging.")
        progress_path = Path(FLAGS.progress_path).expanduser()
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        with progress_path.open("x", encoding="utf-8"):
            pass
        record_progress("starting", seed=FLAGS.seed, replan_each_step=FLAGS.replan_each_step)
    ckpt_dict = torch.load(os.path.expanduser(FLAGS.resume_path_bc), map_location="cpu", weights_only=False)
    if ckpt_dict.get("algo_name") != "flow_policy":
        raise app.UsageError("The state-based Q2RL entry point requires a flow_policy checkpoint.")
    shape_meta = ckpt_dict["shape_metadata"]
    if shape_meta["ac_dim"] != 7 or shape_meta.get("use_images") or shape_meta.get("use_depths"):
        raise app.UsageError("Use a low-dimensional Flow Matching checkpoint with 7-D actions.")
    recorded_env = ckpt_dict["env_metadata"]["env_name"]
    requested_env, checkpoint_env = FLAGS.env.lower(), recorded_env.lower()
    if requested_env != checkpoint_env and (requested_env, checkpoint_env) != ("can", "pickplacecan"):
        raise app.UsageError(f"--env={FLAGS.env} does not match checkpoint env {recorded_env}.")

    wandb_logger = None
    if FLAGS.progress_path:
        save_dir = str(Path(FLAGS.save_dir).expanduser())
    else:
        wandb_config = WandBLogger.get_default_config()
        wandb_config.update(
            {
                "project": FLAGS.project,
                "group": FLAGS.group,
                "exp_descriptor": f"{FLAGS.group}_{FLAGS.env}_{FLAGS.agent}_seed{FLAGS.seed}",
            }
        )
        wandb_logger = WandBLogger(
            wandb_config=wandb_config,
            variant=dict(),
            random_str_in_identifier=True,
            disable_online_logging=FLAGS.debug,
        )
        save_dir = os.path.join(
            FLAGS.save_dir,
            f"{FLAGS.group}",
            f"{wandb_logger.config.exp_descriptor}_{wandb_logger.config.unique_identifier}",
        )

    """
    env
    """
    np.random.seed(FLAGS.seed)
    torch.manual_seed(FLAGS.seed)
    if FLAGS.isolate_fmp:
        from backend.common.fmp_process import FMPProcess
        fmp_worker = FMPProcess(FLAGS.resume_path_bc, FLAGS.seed, FLAGS.replan_each_step)
        bc_query, eval_bc_query = fmp_worker.policy(0), fmp_worker.policy(1)
        if torch.cuda.is_initialized():
            raise RuntimeError("Isolated training parent unexpectedly initialized PyTorch CUDA")
        torch_device = "cuda:0"
    else:
        torch_device = TorchUtils.get_torch_device(try_to_use_cuda=True)
        robomimic_agent, _ = FileUtils.policy_from_checkpoint(
            ckpt_dict=ckpt_dict, device=torch_device, verbose=True
        )
        eval_robomimic_agent, _ = FileUtils.policy_from_checkpoint(
            ckpt_dict=ckpt_dict, device=torch_device, verbose=False
        )
        bc_query = FlowMatchingBCPolicy(robomimic_agent, replan_each_step=FLAGS.replan_each_step)
        eval_bc_query = FlowMatchingBCPolicy(eval_robomimic_agent, replan_each_step=FLAGS.replan_each_step)
    finetune_env = make_state_env(ckpt_dict, reward_shaping=False)
    if FLAGS.evaluate_base_policy_only:
        # RoboSuite has its own RNG, distinct from NumPy's legacy global RNG.
        finetune_env.env.rng = np.random.default_rng(FLAGS.seed)
        successes, environment_steps = collect_base_policy_rollouts(finetune_env, bc_query)
        episodes = FLAGS.num_eval_rollouts
        record_progress(
            "base_policy_evaluation", env=FLAGS.env, seed=FLAGS.seed,
            checkpoint=str(Path(FLAGS.resume_path_bc).expanduser().resolve()),
            checkpoint_sha256=checkpoint_sha256(FLAGS.resume_path_bc),
            checkpoint_epoch=ckpt_dict["variable_state"]["epoch"],
            device=str(torch_device), isolate_fmp=FLAGS.isolate_fmp,
            replan_each_step=FLAGS.replan_each_step, horizon=FLAGS.max_traj_length,
            environment_steps=environment_steps, episodes=episodes, successes=successes,
            success_rate=successes / episodes,
        )
        print(f"Frozen FMP success rate: {successes}/{episodes} ({successes / episodes:.1%})")
        return
    eval_env = make_state_env(ckpt_dict, reward_shaping=True)
    del ckpt_dict

    """
    Initialize agent
    """
    rng = jax.random.PRNGKey(FLAGS.seed)
    rng, construct_rng = jax.random.split(rng)


    rollout_replay_buffer_type = ReplayBuffer_Q2RL 
    online_replay_buffer_type = ReplayBuffer_Q2RL
    rollout_replay_buffer = rollout_replay_buffer_type(
        finetune_env.observation_space,
        finetune_env.action_space,
        capacity=FLAGS.replay_buffer_capacity,
        seed=FLAGS.seed,
        discount=FLAGS.discount,
    )

    online_replay_buffer = online_replay_buffer_type(
        finetune_env.observation_space,
        finetune_env.action_space,
        capacity=FLAGS.replay_buffer_capacity,
        seed=FLAGS.seed,
        discount=FLAGS.discount,
    )

    agent = agents[FLAGS.agent].create(
        rng=construct_rng,
        observations=finetune_env.observation_space.sample(),
        actions=finetune_env.action_space.sample(),
        encoder_def=None,
        shared_encoder=False,
        **FLAGS.config.agent_kwargs,
        bc_weight = FLAGS.bc_weight,
    )

    
    if FLAGS.resume_path_agent != "":
        assert os.path.exists(FLAGS.resume_path_agent), "resume path does not exist"
        agent = checkpoints.restore_checkpoint(FLAGS.resume_path_agent, target=agent)

    """
    eval function
    """
    def evaluate_and_log_results(
        eval_env,
        policy_fn,
        bc_fn,
        eval_func,
        step_number,
        wandb_logger,
        online_steps,
        n_eval_trajs=FLAGS.n_eval_trajs,
    ):
        stats, trajs = eval_func(
            policy_fn,
            bc_fn,
            eval_env,
            n_eval_trajs,
        )

        eval_info = {
            "average_return": stats["average_return"],
            "average_traj_length": stats["average_traj_length"],
        }

        eval_info["success_rate"] = stats["success_rate"]

        if stats["rl_q"] is not None:
            eval_info["rl_q"] = stats["rl_q"]
            eval_info["bc_q"] = stats["bc_q"]
            eval_info["bc_entropy"] = stats["bc_entropy"]
            eval_info["bc_actions"] = stats["bc_actions"]
        if wandb_logger is not None:
            wandb_logger.log({"evaluation": eval_info}, step=step_number)
        record_progress("evaluation", online_steps=online_steps, episodes=n_eval_trajs, metrics=eval_info)

    ## Initial rollouts for Q estimation
    q_est_rollouts = []
    start_step = int(agent.state.step)
    if FLAGS.get_new_rollouts:
        print("Getting rollouts")
        def store_transition(transition):
            q_est_rollouts.append(transition)
            rollout_replay_buffer.insert(transition)

        collect_base_policy_rollouts(finetune_env, bc_query, on_transition=store_transition)
        if FLAGS.replay_path is not None:
            path = Path(FLAGS.replay_path).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as f:
                pickle.dump(
                    {
                        "flow_checkpoint_sha256": checkpoint_sha256(FLAGS.resume_path_bc),
                        "flow_replan_each_step": FLAGS.replan_each_step,
                        "transitions": q_est_rollouts,
                    },
                    f,
                )

    elif start_step < FLAGS.num_q_est_steps and FLAGS.replay_path is not None:
        print("Loading trajs")
        with Path(FLAGS.replay_path).expanduser().open("rb") as f:
            replay = pickle.load(f)
        if (
            not isinstance(replay, dict)
            or replay.get("flow_checkpoint_sha256") != checkpoint_sha256(FLAGS.resume_path_bc)
            or replay.get("flow_replan_each_step", False) != FLAGS.replan_each_step
        ):
            raise app.UsageError(
                "Q estimation requires rollouts from this Flow Matching checkpoint and replanning mode. "
                "Use --get_new_rollouts to collect them."
            )
        for transition in replay["transitions"]:
            rollout_replay_buffer.insert(dict(transition, bc_probs=0.0, bc_entropy=0.0))
        print("Loaded trajs")

    if start_step < FLAGS.num_q_est_steps and not rollout_replay_buffer._allow_idxs:
        raise app.UsageError("Collect at least one complete FMP rollout with --get_new_rollouts.")

    ## If we want to initialize Q2RL replay buffer with demo data
    if FLAGS.get_demo_buffer:
        print_green("Loading demo data into the replay buffer...")
        f = h5py.File(FLAGS.demo_path, "r")
        for demo in f["mask"][FLAGS.data_filter_key][:]:
            obs_object = f["data"][demo]["obs"]["object"][:]
            obs_robot0_eef_pos = f["data"][demo]["obs"]["robot0_eef_pos"][:]
            obs_robot0_eef_quat = f["data"][demo]["obs"]["robot0_eef_quat"][:]
            obs_robot0_gripper_qpos = f["data"][demo]["obs"]["robot0_gripper_qpos"][:]
            obs = np.concatenate([obs_robot0_eef_pos, obs_robot0_eef_quat, obs_robot0_gripper_qpos, obs_object], axis=-1)
            actions = f["data"][demo]["actions"][:]
            rewards = f["data"][demo]["rewards"][:] * FLAGS.reward_scale + FLAGS.reward_bias
            dones = f["data"][demo]["dones"][:]

            for i in range(len(actions)):
                rl_obs = obs[i]
                next_obs = obs[i+1] if i < len(actions) - 1 else obs[i]
                rl_next_obs = next_obs

                transition = dict(
                    observations=rl_obs,
                    next_observations=rl_next_obs,
                    actions=actions[i],
                    rewards=rewards[i],
                    masks=1.0 - dones[i],
                    dones=dones[i],
                    bc_probs=0.0, ## Only needed for Q_est
                    bc_entropy=0.0, ## Only needed for Q_est
                    bc_actions=actions[i]
                )
                online_replay_buffer.insert(transition)
    

    observation, info = finetune_env.reset()
    bc_query.start_episode()
    done = False
    sample_info = None

    timer = Timer()
    total_steps = FLAGS.num_q_est_steps + FLAGS.num_online_steps
    for step in tqdm.tqdm(range(start_step, total_steps), mininterval=1):
        online_steps = max(0, step - FLAGS.num_q_est_steps + 1)
        logged_step = step - FLAGS.num_q_est_steps + FLAGS.max_traj_length * FLAGS.num_eval_rollouts

        ##Q Estimation
        if step < FLAGS.num_q_est_steps:
            batch = rollout_replay_buffer.sample(FLAGS.batch_size)
            agent, update_info = agent.update(
                    batch,
                    q_est=True,
                    networks_to_update=frozenset({"actor", "critic", "value"}),
                )   
      
        else:
            if online_steps == 1:
                record_progress("online", online_steps=0)
            rng, action_rng = jax.random.split(rng)
            bc_action = bc_query(ob=get_robomimic_obs(observation))
            action, sample_info = agent.sample_actions(
                observation, bc_action=bc_action, argmax=True, log=True
            )

            next_observation, reward, done, truncated, info = finetune_env.step(
                action
            )

            mask_val = 1.0 - truncated if FLAGS.fix_masks_and_done else 1.0 - done
            transition = dict(
                observations=observation,
                next_observations=next_observation,
                actions=action,
                rewards=reward,
                masks=float(mask_val),
                dones=1.0 if (done or truncated) else 0,
                bc_probs=0.0,
                bc_entropy=0.0,
                bc_actions=bc_action,
            )
            online_replay_buffer.insert(transition)

            observation = next_observation
            if done or truncated:
                observation, info = finetune_env.reset()
                bc_query.start_episode()
                done = False

            if len(online_replay_buffer._allow_idxs) == 0:
                continue
            
            batch = online_replay_buffer.sample(FLAGS.batch_size)

            
            agent, update_info = agent.update_high_utd(
                                    batch,
                                    utd_ratio=FLAGS.utd,
                                )
        

        if wandb_logger is not None and step % FLAGS.log_interval == 0:
            wandb_logger.log({"training": jax.device_get(update_info)}, step=logged_step)
            wandb_logger.log({"sampling": jax.device_get(sample_info)}, step=logged_step)
        if FLAGS.progress_path and (
            step % FLAGS.log_interval == 0 or step + 1 in (FLAGS.num_q_est_steps, total_steps)
        ):
            losses = {
                key: value for group in update_info.values() if isinstance(group, dict)
                for key, value in group.items() if key.endswith("_loss") and np.ndim(value) == 0
            }
            record_progress(
                "online" if online_steps else "warmup", online_steps=online_steps,
                warmup_updates=min(step + 1, FLAGS.num_q_est_steps), metrics=losses,
            )

        if FLAGS.progress_path:
            evaluate = online_steps > 0 and (
                online_steps % FLAGS.eval_interval == 0 or step == total_steps - 1
            )
        else:
            evaluate = step >= FLAGS.num_q_est_steps and step % FLAGS.eval_interval == 0
        if evaluate:
            record_progress("evaluating", online_steps=online_steps)
            timer.tick("total")
            with timer.context("eval step"):
                policy_fn = partial(
                    agent.sample_actions, argmax=True, log=True
                )
                bc_fn = eval_bc_query

                eval_func = partial(
                    evaluate_and_record_videos_q2rl_robosuite,
                    clip_action=FLAGS.clip_action,
                    step_number=logged_step,
                    record_video=FLAGS.record_video and step % FLAGS.video_interval == 0,
                    wandb_logger=wandb_logger,
                    img_obs=False
                )

                evaluate_and_log_results(
                    eval_env=eval_env,
                    policy_fn=policy_fn,
                    bc_fn=bc_fn,
                    eval_func=eval_func,
                    step_number=logged_step,
                    wandb_logger=wandb_logger,
                    online_steps=online_steps,
                )
            timer.tock("total")
            if wandb_logger is not None:
                wandb_logger.log({"timer": timer.get_average_times()}, step=logged_step)


        if step % FLAGS.save_interval == 0 or step == FLAGS.num_q_est_steps or (
            FLAGS.progress_path and step == total_steps - 1
        ):
            logging.info("Saving checkpoint...")
            checkpoint_path = checkpoints.save_checkpoint(
                save_dir, agent, step=logged_step, keep=30
            )
            logging.info("Saved checkpoint to %s", checkpoint_path)
            record_progress("checkpoint", online_steps=online_steps, path=str(checkpoint_path))

    record_progress("complete", online_steps=FLAGS.num_online_steps)
    print("training complete!")

if __name__ == "__main__":
    app.run(main)
