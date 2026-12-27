"""Adapt Sim body state, action dimensions and observations for brain and viewer clients."""

from .actions import FWD, N_ACTIONS, RIGHT, n_actions_for
from .bodies import (
    Bodies,
    BodyConfig,
    compute_grounded,
    is_passable,
    learning_signal,
    occupancy_mask,
    signal_array,
    signal_width,
)
from .los import PATCH_SIZE, los_visible
from .senses import (
    OPAQUE_THRESHOLD,
    SCALAR_INPUTS,
    SPATIAL_CELLS,
    SPATIAL_CHANNELS,
    material_features,
    scalar_inputs_for,
    sense_all,
    signal_channels_for,
)

__all__ = [
    "FWD",
    "N_ACTIONS",
    "OPAQUE_THRESHOLD",
    "PATCH_SIZE",
    "RIGHT",
    "SCALAR_INPUTS",
    "SPATIAL_CELLS",
    "SPATIAL_CHANNELS",
    "Bodies",
    "BodyConfig",
    "compute_grounded",
    "is_passable",
    "learning_signal",
    "los_visible",
    "material_features",
    "n_actions_for",
    "occupancy_mask",
    "scalar_inputs_for",
    "sense_all",
    "signal_array",
    "signal_channels_for",
    "signal_width",
]
