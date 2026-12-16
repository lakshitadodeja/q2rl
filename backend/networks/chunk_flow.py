"""Conditional velocity field for state-based action chunks."""
import flax.linen as nn
import jax.numpy as jnp


class ChunkVelocity(nn.Module):
    network: nn.Module
    action_dim: int

    @nn.compact
    def __call__(self, observations, action=None, time=None, train=False):
        # ModuleDict initializes actors with observations alone.
        if action is None:
            action = jnp.zeros((*observations.shape[:-1], self.action_dim))
            time = jnp.zeros_like(action[..., :1])
        features = jnp.concatenate((observations, action, time), axis=-1)
        return nn.Dense(self.action_dim)(self.network(features, train=train))
