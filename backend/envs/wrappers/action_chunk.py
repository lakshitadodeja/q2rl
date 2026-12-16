"""Execute a fixed action chunk in the Q2RL RoboSuite state environment."""
from collections import deque

import numpy as np
from gym.spaces import Box


class ActionChunkWrapper:
    def __init__(self, env, horizon=5, discount=0.99, observation_horizon=2):
        if horizon < 1 or observation_horizon < 1:
            raise ValueError("Action and observation horizons must be positive")
        self.env = env
        self.horizon = horizon
        self.discount = discount
        self.frames = deque(maxlen=observation_horizon)
        self.observation_space = env.observation_space
        space = env.action_space
        self.action_space = Box(np.tile(space.low, horizon), np.tile(space.high, horizon),
                                dtype=space.dtype)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.frames.extend([np.copy(obs)] * self.frames.maxlen)
        return obs, info

    def step(self, action, limit=None):
        action = np.asarray(action)
        shape = (self.horizon, *self.env.action_space.shape)
        if action.shape not in (shape, self.action_space.shape):
            raise ValueError(f"Expected a chunk of shape {shape} or {self.action_space.shape}")
        if limit is not None and limit < 1:
            raise ValueError("Primitive step limit must be positive")
        rewards = []
        for primitive in action.reshape(shape)[:limit]:
            obs, reward, timeout, success, info = self.env.step(primitive)
            self.frames.append(np.copy(obs))
            rewards.append(reward)
            if timeout or success:
                break
        reward = sum(r * self.discount ** i for i, r in enumerate(rewards))
        info = dict(info, primitive_rewards=rewards, primitive_steps=len(rewards),
                    bootstrap_discount=self.discount ** len(rewards))
        return obs, reward, timeout, success, info
