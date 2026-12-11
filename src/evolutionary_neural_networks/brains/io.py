"""World-agnostic brain I/O for the matter world (step 7a).

`GrowingBrain` in matter mode reads a `BrainObs` and returns a `BrainAction`, with no
`vendor/jaxlife` dependency. The legacy JaxLife path keeps its own observation and action types.
"""

from __future__ import annotations

import flax.struct
import jax

N_ACTIONS = 13  # 7 senses/aims/signal + 6 interact choices (none, eat, pick up, place, dig, push)


@flax.struct.dataclass
class BrainObs:
    """One matter observation: sensed material channels, scalar senses, and the modulator inputs."""

    spatial: jax.Array  # (K_cells, C_cell) normalized material property channels per sensed voxel
    scalar: jax.Array  # (K_scalar,) body senses plus a bias of 1.0
    aim_features: jax.Array  # (C_cell,) property channels of the aimed voxel (local trace cell)
    reward_delta: jax.Array  # () net energy and health change from the last step, supplied by the world
    born: jax.Array  # () True on the birth step


@flax.struct.dataclass
class BrainAction:
    """One matter action: `n_outputs` logits in (-1, 1) from `tanh`."""

    logits: jax.Array  # (N_out,)


def matter_brain_config(
    spatial_cells: int = 54,
    spatial_channels: int = 10,
    scalar_inputs: int = 16,
    n_outputs: int = N_ACTIONS,
    retina_out_channels: int = 2,
    **overrides,
) -> dict:
    """Clean `GrowingBrain` config for matter mode: `BRAIN_IO="matter"` plus the `GROW_*` defaults.

    No `food_world_config` call and no JaxLife keys, so a matter brain needs no `vendor/jaxlife`.
    """
    config = {
        "BRAIN_IO": "matter",
        "BRAIN_SPATIAL_CELLS": int(spatial_cells),
        "BRAIN_SPATIAL_CHANNELS": int(spatial_channels),
        "BRAIN_SCALAR_INPUTS": int(scalar_inputs),
        "BRAIN_N_OUTPUTS": int(n_outputs),
        "BRAIN_RETINA_OUT_CHANNELS": int(retina_out_channels),
        "GROW_HIDDEN_MAX": 64,
        "GROW_INIT_CONNS": 16,
        "GROW_COST_SYNAPSE": 0.0,
        "GROW_COST_NEURON": 0.0,
        "GROW_COST_HORMONE": 0.0,
        "GROW_LIFETIME_RIGL": False,
        "GROW_HORMONES": 4,
        "GROW_HORMONES_PHASIC": True,
        "GROW_STDP": False,
        "GROW_SYNAPSE_LEVELS": 0,
        "GROW_SYNAPSE_SLOTS": 0,
        "GROW_CANDIDATES": 32,
        "GROW_RETINA": True,
        "GROW_PREDICTIVE": False,
        "GROW_SOCIAL": False,
        "GROW_IMITATION": False,
        "GROW_CROP_VISION": False,
    }
    config.update(overrides)
    return config
