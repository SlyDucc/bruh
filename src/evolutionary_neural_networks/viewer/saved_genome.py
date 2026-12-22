"""Load a saved genome together with the body and step settings it was trained with."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from evolutionary_neural_networks.brains.genome_io import load_genome
from evolutionary_neural_networks.brains.io import BrainConfig
from evolutionary_neural_networks.matter.agents.actions import n_actions_for
from evolutionary_neural_networks.matter.agents.bodies import BodyConfig
from evolutionary_neural_networks.matter.agents.senses import SCALAR_INPUTS, scalar_inputs_for


@dataclass(frozen=True)
class SavedGenome:
    """One genome and its settings. `None` means that the file does not record the setting."""

    genome: dict
    brain: BrainConfig
    body: BodyConfig
    physics_ticks: int | None
    fluid_flow: bool | None
    arguments: dict = field(default_factory=dict)


def _body_config(brain: BrainConfig, arguments: dict) -> BodyConfig:
    """Build the training body. The brain widths give the signal channels, which no stage option records."""
    fields: dict = {"signal_channels": max(0, brain.scalar_inputs - SCALAR_INPUTS - 2)}
    if arguments.get("vision_rays"):
        fields.update(vision_rays=True, vision_range=int(arguments.get("vision_range", BodyConfig.vision_range)))
    if arguments.get("eat_cost") is not None:
        fields["eat_cost"] = float(arguments["eat_cost"])
    if arguments.get("inventory_size") is not None:
        fields["inventory_size"] = int(arguments["inventory_size"])
    body = BodyConfig(**fields)
    if (brain.scalar_inputs, brain.n_outputs) != (scalar_inputs_for(body), n_actions_for(body)):
        raise ValueError(f"no body has {brain.scalar_inputs} scalar inputs and {brain.n_outputs} outputs")
    return body


def load_saved_genome(path: Path) -> SavedGenome:
    """Read `path`. Files without recorded arguments get the default body for their brain widths."""
    genome, brain, metadata = load_genome(path)
    arguments = metadata.get("arguments") or {}
    ticks, fluid = arguments.get("physics_ticks"), arguments.get("fluid_flow")
    return SavedGenome(
        genome=genome,
        brain=brain,
        body=_body_config(brain, arguments),
        physics_ticks=None if ticks is None else int(ticks),
        fluid_flow=None if fluid is None else bool(fluid),
        arguments=dict(arguments),
    )


def resolve_physics_ticks(requested: int | None, saved: SavedGenome | None, default: int) -> int:
    """Return the requested ticks, else the ticks saved with the genome, else `default`."""
    if requested is not None:
        return requested
    return default if saved is None or saved.physics_ticks is None else saved.physics_ticks
