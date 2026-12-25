"""World layer of the material world: config, state, one agent step, and batched rollouts (ADR 0012, layer 6).

The implementations live in the submodules. This module only re-exports their public surface, so imports from
`matter.world` keep working.
"""

from .rollout import MAX_STATIC_SUPER_STEPS, run_steps
from .split_rollout import SplitRollout
from .state import WorldConfig, WorldState, init_world, reset_bodies
from .step import act_step, advance_world, alive_means, food_energy_gain, resolve_step, settle_step, step_world

__all__ = [
    "MAX_STATIC_SUPER_STEPS",
    "SplitRollout",
    "WorldConfig",
    "WorldState",
    "act_step",
    "advance_world",
    "alive_means",
    "food_energy_gain",
    "init_world",
    "reset_bodies",
    "resolve_step",
    "run_steps",
    "settle_step",
    "step_world",
]
