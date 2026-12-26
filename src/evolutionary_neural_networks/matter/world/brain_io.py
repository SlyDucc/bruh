"""Bind each brain to the observations and motor outputs of its world (ADRs 0012 and 0033)."""

import jax
import jax.numpy as jnp

from ...brains.io import BrainAction, BrainConfig, BrainObs
from ..agents import SPATIAL_CELLS, SPATIAL_CHANNELS, BodyConfig, n_actions_for, scalar_inputs_for
from .environment import Actions


def decode_actions(logits: jax.Array) -> Actions:
    """Select one interaction from the six scores, with the first choice winning a tie."""
    bounded = jnp.where(jnp.isfinite(logits), jnp.clip(logits, -1, 1), 0)
    interaction = jnp.argmax(bounded[..., 7:13], axis=-1).astype(jnp.uint8)
    signal = jnp.concatenate((bounded[..., 6:7], bounded[..., 13:]), axis=-1)
    return Actions(bounded[..., :6], interaction, signal)


def check_brain_config(config: BrainConfig, body: BodyConfig) -> None:
    """Reject incompatible genomes before their weights reach a matrix multiply."""
    if (config.spatial_cells, config.spatial_channels) != (SPATIAL_CELLS, SPATIAL_CHANNELS):
        raise ValueError(f"expected spatial inputs ({SPATIAL_CELLS}, {SPATIAL_CHANNELS})")
    if (config.scalar_inputs, config.n_outputs) != (scalar_inputs_for(body), n_actions_for(body)):
        raise ValueError(
            f"no body has {config.scalar_inputs} scalar inputs and {config.n_outputs} outputs "
            f"with {body.signal_channels} signal channels"
        )


def observations(senses, reward_delta: jax.Array) -> BrainObs:
    """Pair the shared sensor readings with each agent's own feedback."""
    spatial, scalar, aim = senses
    return BrainObs(spatial, scalar, aim, reward_delta, jnp.zeros_like(reward_delta, dtype=jnp.bool_))


def _check(name, array, shape, dtype=jnp.float32):
    if array.shape != shape or array.dtype != dtype:
        raise ValueError(f"expected {name} {shape} {jnp.dtype(dtype)}, got {array.shape} {array.dtype}")


def brain_step(brain, body: BodyConfig):
    """Return one agent's checked apply function. Shape and dtype checks run when JAX traces it."""
    config = getattr(brain, "config", None)
    if isinstance(config, BrainConfig):
        check_brain_config(config, body)
    scalars = scalar_inputs_for(body)
    outputs = n_actions_for(body)

    def apply(params, carry, obs: BrainObs):
        if type(obs) is not BrainObs:
            raise TypeError("expected BrainObs")
        _check("spatial", obs.spatial, (SPATIAL_CELLS, SPATIAL_CHANNELS))
        _check("scalar", obs.scalar, (scalars,))
        _check("aim_features", obs.aim_features, (SPATIAL_CHANNELS,))
        _check("reward_delta", obs.reward_delta, ())
        _check("born", obs.born, (), jnp.bool_)
        action, next_carry = brain.apply(params, carry, obs)
        if type(action) is not BrainAction:
            raise TypeError("expected BrainAction")
        _check("logits", action.logits, (outputs,))
        return action, next_carry

    return apply


def brain_actions(brain, body, genomes, carry, obs, alive, can_act=None):
    """Run one shared interface across the population and freeze the memory of dead agents."""
    actions, updated = jax.vmap(brain_step(brain, body))(genomes, carry, obs)
    acting = alive if can_act is None else alive & can_act
    logits = jnp.where(acting[:, None], actions.logits, jnp.zeros_like(actions.logits))

    def freeze(new, old):
        cond = alive.reshape((-1,) + (1,) * (new.ndim - 1))
        return jnp.where(cond, new, old)

    return logits, jax.tree.map(freeze, updated, carry)
