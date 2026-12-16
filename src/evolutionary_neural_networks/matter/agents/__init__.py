"""Agent subpackage: bodies, actions, and senses for the material world.

The implementations live in the `bodies`, `actions`, `interact`, `senses`,
and `los` submodules of this package; this module only re-exports their public
surface, so imports from `matter.agents` keep working. The lazy
`FWD` and `RIGHT` basis tables stay lazy through `__getattr__` below,
so importing this package does no JAX work for them.
"""

from .actions import N_ACTIONS, apply_actions, n_actions_for
from .bodies import (
    Bodies,
    BodyConfig,
    apply_body_effects,
    compute_grounded,
    is_passable,
    occupancy_mask,
    resolve_burial,
    signal_array,
    signal_width,
)
from .los import PATCH_SIZE, los_visible
from .senses import (
    HALO,
    OPAQUE_THRESHOLD,
    PAD_C,
    SCALAR_INPUTS,
    SPATIAL_CELLS,
    SPATIAL_CHANNELS,
    build_property_grid,
    scalar_inputs_for,
    sense_all,
)

__all__ = [
    "HALO",
    "N_ACTIONS",
    "OPAQUE_THRESHOLD",
    "PAD_C",
    "PATCH_SIZE",
    "SCALAR_INPUTS",
    "SPATIAL_CELLS",
    "SPATIAL_CHANNELS",
    "Bodies",
    "BodyConfig",
    "apply_actions",
    "apply_body_effects",
    "build_property_grid",
    "compute_grounded",
    "is_passable",
    "los_visible",
    "n_actions_for",
    "occupancy_mask",
    "resolve_burial",
    "scalar_inputs_for",
    "sense_all",
    "signal_array",
    "signal_width",
]


def __getattr__(name: str):
    """Return the lazy `FWD` or `RIGHT` basis table from `actions`."""
    if name in ("FWD", "RIGHT"):
        from . import actions

        return getattr(actions, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
