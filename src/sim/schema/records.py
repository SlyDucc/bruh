"""Value types for a parsed catalog: one material record, and the catalog of materials and reactions."""

from __future__ import annotations

from dataclasses import dataclass, field

from sim.schema.base import UNSUPPORTED_FALL
from sim.schema.reactions import EmitRule, ReactionRecord

# Material fields that name another material.
INTO_FIELDS = ("break_into", "high_into", "low_into", "burn_into", "charged_into", "age_into")


@dataclass(frozen=True)
class MaterialRecord:
    """One material record with every catalog field."""

    name: str
    color: tuple[int, int, int]
    state: int
    density: float
    tags: tuple[str, ...] = ()
    mass: float = 0.0
    viscosity: float = 0.0
    hardness: float = 0.0
    dig_steps: int = 1
    dig_energy: float = 0.5
    edible: bool = False
    submerges: bool = False
    span: int = 0
    break_into: str | None = None
    unsupported: int = UNSUPPORTED_FALL
    start_temp: float = 20.0
    conductivity: float = 0.0
    heat_capacity: float = 1000.0
    transparency: float = 0.0
    temp_high: float | None = None
    high_into: str | None = None
    temp_low: float | None = None
    low_into: str | None = None
    flammability: float = 0.0
    burn_ticks: int = 0
    burn_into: str | None = None
    burn_heat: float = 0.0
    conducts: bool = False
    charged_into: str | None = None
    emit: tuple[EmitRule, ...] = ()
    max_age: int = 0
    age_into: str | None = None
    odor: float = 0.0
    energy: float = 0.0
    toxicity: float = 0.0
    damage: float = 0.0
    carryable: bool = False
    water_capacity: float = 0.0
    water_wicking: float = 0.0
    water_source: bool = False
    evap_rate: float = 0.0
    source_file: str = field(default="", compare=False)


@dataclass(frozen=True)
class Catalog:
    """A parsed and validated catalog."""

    materials: tuple[MaterialRecord, ...]
    reactions: tuple[ReactionRecord, ...]
