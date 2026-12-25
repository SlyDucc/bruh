"""Scripted baseline agents for the material world (ADR 0012, section 9).

Layer 7 package: `agents` holds the foraging baselines, `build` the building agents, `comm` the scout and
listener, `scoring` the cell scores, and `steering` the aiming and movement. Public agent names are re-exported here so
`matter.scripted` imports keep working.
"""

from .agents import (
    AdaptiveForager,
    BlindForager,
    CarefulForager,
    ChainAgent,
    FixedForager,
    RandomAgent,
    ReactiveForager,
    WaitNearWater,
)
from .build import DamBuilder, StepBuilder
from .comm import ScriptedListener, ScriptedScout

__all__ = [
    "AdaptiveForager",
    "BlindForager",
    "CarefulForager",
    "ChainAgent",
    "DamBuilder",
    "FixedForager",
    "RandomAgent",
    "ReactiveForager",
    "ScriptedListener",
    "ScriptedScout",
    "StepBuilder",
    "WaitNearWater",
]
