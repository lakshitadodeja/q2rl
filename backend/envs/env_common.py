"""
Environment utilities and wrappers.

Provides functions for creating and configuring gym environments,
evaluating policies, and handling environment-specific configurations.
"""
from typing import Optional

import d4rl
import gym
import mj_envs

from backend.envs.returns import (
    ENV_REWARD_INFO as ENV_REWARD_INFO,
    calc_return_to_go as calc_return_to_go,
)

from backend.envs.wrappers import (
    AdroitTerminalWrapper,
    KitchenTerminalWrapper,
    ScaledRewardWrapper,
    TruncationWrapper,
    RobosuiteStateWrapper,
)


def make_gym_env(
    env_name: str,
    reward_scale: Optional[float] = None,
    reward_bias: Optional[float] = None,
    scale_and_clip_action: bool = False,
    action_clip_lim: Optional[float] = None,
    max_episode_steps: Optional[int] = None,
    render_mode: Optional[str] = None,
    seed: int = 0,
):
    """
    Create and configure a gym environment.
    
    Creates environments for Antmaze, Kitchen, Adroit, and Locomotion tasks.
    Applies appropriate wrappers for terminal state handling, action rescaling,
    reward scaling, and episode statistics.
    
    Args:
        env_name: Name of the environment.
        reward_scale: Optional reward scaling factor.
        reward_bias: Optional reward bias.
        scale_and_clip_action: Whether to rescale and clip actions.
        action_clip_lim: Action clipping limit if scaling.
        max_episode_steps: Optional max episode length.
        render_mode: Optional render mode.
        seed: Random seed.
        
    Returns:
        Configured gym environment.
    """
    try:
        env = gym.make(env_name, seed=seed, render_mode=render_mode)
    except TypeError:
        # some envs don't take in seed as argument
        env = gym.make(env_name)

    # fix the done signal
    if "kitchen" in env_name:
        env = KitchenTerminalWrapper(env)
    if "robosuite-state" in env_name:
        env = RobosuiteStateWrapper(env)
    if "binary" in env_name:
        # adroit
        env = AdroitTerminalWrapper(env)

    if max_episode_steps is not None:
        env = gym.wrappers.TimeLimit(env, max_episode_steps=max_episode_steps)

    if scale_and_clip_action:
        # avoid NaNs for dist.log_prob(1.0) for tanh policies
        env = gym.wrappers.RescaleAction(env, -action_clip_lim, action_clip_lim)
        env = gym.wrappers.ClipAction(env)

    if reward_scale is not None and reward_bias is not None:
        env = ScaledRewardWrapper(env, reward_scale, reward_bias)

    env = gym.wrappers.RecordEpisodeStatistics(env, deque_size=1)
    # 4-tuple to 5-tuple return
    env = TruncationWrapper(env)

    return env


def get_env_type(env_name):
    """
    Classify environment type for logging and success conditions.
    
    Args:
        env_name: Name of environment.
        
    Returns:
        Environment type string ('adroit-binary', 'antmaze', 'kitchen', 'locomotion').
        
    Raises:
        RuntimeError: If environment type is unknown.
    """
    if env_name in (
        "pen-binary-v0",
        "door-binary-v0",
        "relocate-binary-v0",
    ):
        env_type = "adroit-binary"
    elif "antmaze" in env_name:
        env_type = "antmaze"
    elif "kitchen" in env_name:
        env_type = "kitchen"
    elif "halfcheetah" in env_name or "hopper" in env_name or "walker" in env_name:
        env_type = "locomotion"
    else:
        raise RuntimeError(f"Unknown environment type for {env_name}")

    return env_type
