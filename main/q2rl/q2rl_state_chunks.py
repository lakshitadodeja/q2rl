"""State-based frozen-FMP Q2RL comparison. Budgets are in primitive steps."""
from pathlib import Path
import time

import jax
import numpy as np
import torch
from absl import app, flags
from flax.training import checkpoints

from main.q2rl.q2rl_robosuite import (
    FLAGS, FileUtils, TorchUtils, agents, checkpoint_sha256, get_robomimic_obs,
    make_state_env, record_progress,
)
from backend.envs.wrappers.action_chunk import ActionChunkWrapper
from backend.envs.returns import calc_return_to_go
from backend.common.fmp_process import FMPProcess, ProcessPolicy
from backend.common.robomimic_policy import propose_chunk

flags.DEFINE_enum("rl_actor", "gaussian", ["gaussian", "flow"], "Trainable chunk policy")
flags.DEFINE_float("flow_q_weight", None, "Online Flow actor Q coefficient (default 1 - bc_weight)", lower_bound=0.)
flags.DEFINE_integer("flow_steps", 10, "Euler steps for the trainable actor", lower_bound=1)
flags.DEFINE_enum("flow_sampling", "random", ["random", "zero"],
                  "Initial noise for Flow gate candidates during collection and evaluation")
flags.DEFINE_integer("chunk_horizon", 5, "Actions proposed at a decision.", lower_bound=1)


class ChunkEnv(ActionChunkWrapper):
    def __init__(self, env, policy, horizon, discount=0.99):
        self.policy = policy
        if isinstance(policy, ProcessPolicy):
            history, max_actions = policy.worker.request("chunk_config", policy.index)
        else:
            config = policy.policy.algo_config.horizon
            history, max_actions = config.observation_horizon, config.action_horizon
        if horizon > max_actions:
            raise ValueError("chunk_horizon exceeds checkpoint action_horizon")
        super().__init__(env, horizon, discount, history)

    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        self.policy.start_episode()
        return result

    @torch.no_grad()
    def propose(self):
        # Explicit primitive-frame history also covers chunks selected by RL.
        states = [get_robomimic_obs(frame) for frame in self.frames]
        ob = {k: np.stack([state[k] for state in states]) for k in states[0]}
        if isinstance(self.policy, ProcessPolicy):
            return self.policy.worker.request("chunk", self.policy.index, ob, self.horizon)
        return propose_chunk(self.policy, ob, self.horizon)


class Replay:
    def __init__(self, seed):
        self.arrays = {}
        self.size = 0
        self.rng = np.random.default_rng(seed)
        self.cursor = 0

    def add_episode(self, episode, rewards):
        masks = np.ones(len(rewards))
        masks[-1] = episode[-1]["masks"]
        returns = calc_return_to_go(FLAGS.env, rewards, masks, FLAGS.discount)
        offset = 0
        for row in episode:
            row["mc_returns"] = returns[offset]
            offset += row.pop("length")
            if not self.arrays:
                capacity = FLAGS.replay_buffer_capacity
                self.arrays = {k: np.empty((capacity, *np.shape(v)), dtype=np.float32)
                               for k, v in row.items()}
            for key, value in row.items():
                self.arrays[key][self.cursor] = value
            self.cursor = (self.cursor + 1) % FLAGS.replay_buffer_capacity
            self.size = min(self.size + 1, FLAGS.replay_buffer_capacity)

    def sample(self):
        indices = self.rng.integers(self.size, size=FLAGS.batch_size)
        return {k: values[indices] for k, values in self.arrays.items()}


def indexed_key(key, index):
    """Keep deterministic policies keyless and index random draws without mutable state."""
    return None if key is None else jax.random.fold_in(key, index)


def decision(env, agent, limit=None, *, actor_key=None):
    obs = env.frames[-1]
    bc = env.propose()
    action = bc
    use_bc = True
    if agent is not None:
        action, info = agent.sample_actions(
            obs, bc_action=bc, seed=actor_key, argmax=actor_key is None, log=True
        )
        action = np.asarray(action)
        use_bc = bool(info["bc_actions"])
    next_obs, reward, timeout, success, info = env.step(action, limit)
    rewards = info["primitive_rewards"]
    row = dict(observations=obs, next_observations=next_obs, actions=action,
               bc_actions=bc, masks=float(not success), discounts=info["bootstrap_discount"],
               rewards=reward, length=info["primitive_steps"])
    return row, rewards, timeout or success, success, use_bc


def evaluate(env, agent, *, actor_key=None):
    lengths, returns, successes = [], [], []
    bc_steps = 0
    action_changes = []
    for episode_index in range(FLAGS.n_eval_trajs):
        episode_key = indexed_key(actor_key, episode_index)
        decision_index = 0
        env.reset()
        rewards = []
        executed = []
        while True:
            row, segment, done, success, use_bc = decision(
                env, agent, actor_key=indexed_key(episode_key, decision_index)
            )
            decision_index += 1
            executed.extend(row["actions"].reshape(env.horizon, -1)[:len(segment)])
            bc_steps += len(segment) * use_bc
            rewards.extend(segment)
            if done:
                break
        # Include chunk boundaries, exclude gripper switches and episode resets.
        action_changes.extend(np.linalg.norm(np.diff(np.asarray(executed)[:, :6], axis=0), axis=1))
        lengths.append(len(rewards))
        returns.append(sum(rewards))
        successes.append(success)
    return dict(mean_arm_action_delta=np.mean(action_changes) if action_changes else 0.,
                success_rate=np.mean(successes), average_return=np.mean(returns),
                average_traj_length=np.mean(lengths), bc_actions=bc_steps / sum(lengths))


def main(_):
    if not FLAGS.progress_path or not FLAGS.num_eval_rollouts or not FLAGS.config:
        raise ValueError("Provide progress_path, positive num_eval_rollouts, and config")
    path = Path(FLAGS.progress_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=False)
    np.random.seed(FLAGS.seed)
    torch.manual_seed(FLAGS.seed)
    torch.set_num_threads(1)
    device = TorchUtils.get_torch_device(try_to_use_cuda=True)
    worker = None
    if FLAGS.isolate_fmp:
        ckpt = torch.load(FLAGS.resume_path_bc, map_location="cpu", weights_only=False)
        worker = FMPProcess(FLAGS.resume_path_bc, FLAGS.seed, False, device=str(device))
        policy, eval_policy = worker.policy(0), worker.policy(1)
    else:
        policy, ckpt = FileUtils.policy_from_checkpoint(ckpt_path=FLAGS.resume_path_bc, device=device)
        eval_policy, _ = FileUtils.policy_from_checkpoint(ckpt_dict=ckpt, device=device)
    task = ckpt["env_metadata"]["env_name"].lower()
    if ckpt["algo_name"] != "flow_policy" or task not in (FLAGS.env, {"can": "pickplacecan"}.get(FLAGS.env)):
        raise ValueError("Checkpoint must match the requested state FMP task")
    train = ChunkEnv(make_state_env(ckpt, reward_shaping=False), policy, FLAGS.chunk_horizon, FLAGS.discount)
    test = ChunkEnv(make_state_env(ckpt, reward_shaping=True), eval_policy, FLAGS.chunk_horizon, FLAGS.discount)
    del ckpt
    train.env.env.rng = np.random.default_rng(FLAGS.seed)
    kwargs = dict(FLAGS.config.agent_kwargs)
    kwargs.update(discount=FLAGS.discount, bc_weight=FLAGS.bc_weight)
    if FLAGS.rl_actor == "flow":
        kwargs["flow_steps"] = FLAGS.flow_steps
        q_weight = FLAGS.flow_q_weight
        if q_weight is not None and not np.isfinite(q_weight):
            raise ValueError("flow_q_weight must be finite")
        kwargs["flow_q_weight"] = 1 - FLAGS.bc_weight if q_weight is None else q_weight
    elif FLAGS.flow_q_weight is not None:
        raise ValueError("flow_q_weight requires --rl_actor=flow")
    # Keep the original learner key. Evaluation reuses the same per-episode draws
    # across checkpoints without advancing the learner or collection stream.
    rollout_key, learner_key = jax.random.split(jax.random.PRNGKey(FLAGS.seed))
    eval_seed = 100000 + FLAGS.seed
    sampling = FLAGS.flow_sampling if FLAGS.rl_actor == "flow" else "mode"
    if sampling == "random":
        eval_key = jax.random.PRNGKey(eval_seed)
    else:
        rollout_key = eval_key = None
    agent = agents[FLAGS.agent].create(
        rng=learner_key,
        observations=train.env.observation_space.sample(),
        actions=np.zeros(train.horizon * train.env.action_space.shape[0], np.float32),
        encoder_def=None, shared_encoder=False, **kwargs)
    record_progress("starting", rl_actor=FLAGS.rl_actor, flow_steps=kwargs.get("flow_steps", 0),
                    flow_q_weight=kwargs.get("flow_q_weight"), actor_sampling=sampling, bc_weight=FLAGS.bc_weight, chunk_horizon=train.horizon,
                    seed=FLAGS.seed, eval_seed=eval_seed, device=str(device),
                    checkpoint_sha256=checkpoint_sha256(FLAGS.resume_path_bc), env=FLAGS.env,
                    max_traj_length=FLAGS.max_traj_length, num_eval_rollouts=FLAGS.num_eval_rollouts,
                    warmup_updates=FLAGS.num_q_est_steps, batch_size=FLAGS.batch_size, utd=FLAGS.utd)
    replay = Replay(FLAGS.seed)
    for _ in range(FLAGS.num_eval_rollouts):
        train.reset()
        episode, rewards = [], []
        while True:
            row, segment, done, _, _ = decision(train, None)
            episode.append(row)
            rewards.extend(segment)
            if done:
                break
        replay.add_episode(episode, rewards)
    record_progress("collected", decisions=replay.size, action_dim=replay.arrays["actions"].shape[-1])
    for _ in range(FLAGS.num_q_est_steps):
        agent, warmup_info = agent.update(replay.sample(), q_est=True,
                                networks_to_update=frozenset({"actor", "critic", "value"}))
    if FLAGS.num_q_est_steps:
        metrics = {"actor_loss": warmup_info["actor"]["actor_loss"],
                   "critic_loss": warmup_info["critic"]["critic_loss"]}
        if FLAGS.rl_actor == "flow":
            metrics["flow_matching_loss"] = warmup_info["actor"]["flow_matching_loss"]
        record_progress("warmup", updates=FLAGS.num_q_est_steps, metrics=metrics)
    jax.block_until_ready(agent.state.step)
    replay = Replay(FLAGS.seed)
    steps = decisions = updates = 0
    train.reset()
    episode, rewards = [], []
    start = time.monotonic()
    eval_seconds = 0.
    while steps < FLAGS.num_online_steps:
        had_replay = bool(replay.size)
        row, segment, done, _, _ = decision(
            train, agent, FLAGS.num_online_steps - steps, actor_key=indexed_key(rollout_key, decisions)
        )
        episode.append(row)
        rewards.extend(segment)
        previous = steps
        steps += len(segment)
        decisions += 1
        if done:
            replay.add_episode(episode, rewards)
            episode, rewards = [], []
            train.reset()
        if replay.size:
            for _ in range(len(segment) if had_replay else 1):
                agent, online_info = agent.update_high_utd(replay.sample(), utd_ratio=FLAGS.utd)
                updates += 1
        if previous // FLAGS.eval_interval != steps // FLAGS.eval_interval or steps >= FLAGS.num_online_steps:
            jax.block_until_ready(agent.state.step)
            before = time.monotonic()
            # Pair evaluation resets and noise, without consuming training RNG.
            np_state = np.random.get_state()
            with torch.random.fork_rng(devices=[device.index or 0] if worker is None and device.type == "cuda" else []):
                torch.manual_seed(eval_seed)
                np.random.seed(eval_seed)
                test.env.env.rng = np.random.default_rng(eval_seed)
                if worker is not None:
                    worker.request("begin_eval", 1, eval_seed)
                try:
                    metrics = evaluate(test, agent, actor_key=eval_key)
                finally:
                    if worker is not None:
                        worker.request("end_eval", 1)
            np.random.set_state(np_state)
            train_seconds = before - start - eval_seconds
            eval_seconds += time.monotonic() - before
            if updates:
                if FLAGS.rl_actor == "flow":
                    metrics.update(online_info["actor"])
                else:
                    metrics["actor_loss"] = online_info["actor"]["actor_loss"]
                metrics["critic_loss"] = online_info["critic"]["critic_loss"]
            record_progress("evaluation", online_steps=steps,
                            scheduled_steps=min((steps // FLAGS.eval_interval) * FLAGS.eval_interval, steps) if steps < FLAGS.num_online_steps else steps, decisions=decisions, updates=updates,
                            episodes=FLAGS.n_eval_trajs, metrics=metrics,
                            online_train_seconds=train_seconds,
                            online_total_seconds=time.monotonic()-start)
        if previous // FLAGS.save_interval != steps // FLAGS.save_interval and steps < FLAGS.num_online_steps:
            checkpoints.save_checkpoint(FLAGS.save_dir, agent, step=steps, keep=10)
    checkpoints.save_checkpoint(FLAGS.save_dir, agent, step=steps, keep=10)
    record_progress("complete", online_steps=steps)


if __name__ == "__main__":
    app.run(main)
