"""Load a saved genome together with the body and step settings it was trained with."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

from evolutionary_neural_networks.brains.genome_io import load_genome
from evolutionary_neural_networks.brains.io import BrainConfig
from evolutionary_neural_networks.scenarios.stage_common import sensing_body, with_plant_energy
from evolutionary_neural_networks.scenarios.world.brain_io import check_brain_config
from evolutionary_neural_networks.sim_adapter.agents.bodies import BodyConfig
from evolutionary_neural_networks.sim_adapter.agents.senses import signal_channels_for


@dataclass(frozen=True)
class SavedGenome:
    """One genome and its settings. `None` means that the file does not record the setting."""

    genome: dict
    brain: BrainConfig
    body: BodyConfig
    physics_ticks: int | None
    fluid_flow: bool | None
    arguments: dict = field(default_factory=dict)

    def chemistry(self, chem):
        """Apply the saved plant value to this world without editing the shared catalog."""
        return with_plant_energy(chem, self.arguments.get("plant_energy"))


def _body_config(brain: BrainConfig, arguments: dict) -> BodyConfig:
    """Build the training body. The brain widths give the signal channels, which no stage option records."""
    body = replace(sensing_body(arguments), signal_channels=signal_channels_for(brain.scalar_inputs))
    if arguments.get("inventory_size") is not None:
        body = replace(body, inventory_size=int(arguments["inventory_size"]))
    check_brain_config(brain, body)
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
