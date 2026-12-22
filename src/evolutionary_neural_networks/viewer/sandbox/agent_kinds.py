"""Lists the agent kinds the sandbox can spawn and builds their brains."""

from __future__ import annotations

from typing import Any

from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.matter.scripted import (
    AdaptiveForager,
    ChainAgent,
    FixedForager,
    RandomAgent,
    ReactiveForager,
    WaitNearWater,
)
from evolutionary_neural_networks.matter.scripted.build import DamBuilder, StepBuilder

AGENT_KINDS: tuple[str, ...] = (
    "random",
    "reactive",
    "wait_near_water",
    "chain",
    "fixed",
    "adaptive",
    "dam_builder",
    "step_builder",
    "genome",
)

_AGENT_FACTORIES: dict[str, Any] = {
    "random": RandomAgent,
    "reactive": ReactiveForager,
    "wait_near_water": WaitNearWater,
    "chain": ChainAgent,
    "fixed": FixedForager,
    "adaptive": AdaptiveForager,
    "dam_builder": DamBuilder,
    "step_builder": StepBuilder,
}


def make_sandbox_agent(
    kind: str,
    loaded_genome: Any = None,
    loaded_brain_cfg: Any = None,
    vision_rays: bool = False,
) -> tuple[Any, Any]:
    """Return `(brain, params)` for one sandbox agent `kind`.

    Scripted kinds return a fresh brain with its `default_params()`.
    The `"genome"` kind requires `loaded_genome` and wraps it in a
    `GrowingBrain` built from `loaded_brain_cfg` (or the default
    matter brain config when no config is supplied). `vision_rays` tells
    the reactive forager that far cells hold rays.
    """
    if kind == "genome":
        if loaded_genome is None:
            raise ValueError("genome agent requires a loaded genome (loaded_genome=None)")
        config = loaded_brain_cfg or matter_brain_config()
        return GrowingBrain(config), loaded_genome
    factory = _AGENT_FACTORIES.get(kind)
    if factory is None:
        raise ValueError(f"unknown sandbox agent kind {kind!r}; choices: {sorted(_AGENT_FACTORIES)}")
    brain = ReactiveForager(vision_rays=vision_rays) if kind == "reactive" else factory()
    return brain, brain.default_params()
