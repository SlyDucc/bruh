"""Renderers for the generated blocks of the configuration reference and the matter guide.

Each renderer returns the text between one pair of block markers. The values come from the code.
The last column of a table with a `Meaning`, `Rule`, or `Use` header is prose that a person writes
in the document: a renderer gets that prose as `notes` (row name to text) and puts it back.
"""

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Callable, Iterable
from typing import Any

from evolutionary_neural_networks.brains import plasticity
from evolutionary_neural_networks.brains.io import BrainConfig, matter_brain_config
from evolutionary_neural_networks.matter import chemistry
from evolutionary_neural_networks.matter.agents import actions, senses
from evolutionary_neural_networks.matter.agents.bodies import BodyConfig
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES, DEFAULT_PASSES
from evolutionary_neural_networks.matter.world import WorldConfig

Notes = dict[str, str]
Renderer = Callable[[Notes], str]

REQUIRED = "required"
PLASTICITY_CONSTANTS = ("M_SCALE", "W_MAX", "REPRODUCE_SIGNAL", "INIT_WEIGHT_STD", "RETAIN_MAX", "OJA_START")
CHEMISTRY_CONSTANTS = ("SPREAD_RATE_REF", "SPREAD_RATE_MAX_PER_S")
SENSES_CONSTANTS = ("SPATIAL_CELLS", "SPATIAL_CHANNELS", "SCALAR_INPUTS", "PATCH_SIZE", "HALO", "OPAQUE_THRESHOLD")


def field_defaults(cls: type[Any]) -> dict[str, Any]:
    """Return each dataclass field default in field order, or `REQUIRED` when the field has none."""
    out: dict[str, Any] = {}
    for field in dataclasses.fields(cls):
        if field.default is not dataclasses.MISSING:
            out[field.name] = field.default
        elif field.default_factory is not dataclasses.MISSING:
            out[field.name] = field.default_factory()
        else:
            out[field.name] = REQUIRED
    return out


def pass_names() -> tuple[str, ...]:
    """Return the name of each pass in `DEFAULT_PASSES` order."""
    return tuple(pass_fn.__name__.removesuffix("_pass") for pass_fn in DEFAULT_PASSES)


def _code(name: str) -> str:
    return f"`{name}`"


def _value(value: Any) -> str:
    """Format one code value as a table cell: numbers and `REQUIRED` bare, every other value in backticks."""
    if value == REQUIRED or (isinstance(value, int | float) and not isinstance(value, bool)):
        return str(value)
    if dataclasses.is_dataclass(value):
        return _code(f"{type(value).__name__}()")
    return _code(str(value))


def _table(header: tuple[str, ...], rows: Iterable[tuple[str, ...]]) -> str:
    """Return a Markdown table as block text, with one blank line before and after it."""
    lines = ["| " + " | ".join(header) + " |", "|" + " :--- |" * len(header)]
    lines.extend(" ".join(("|", *(f"{cell} |".lstrip() for cell in row))) for row in rows)
    return "\n\n" + "\n".join(lines) + "\n\n"


def _noted_table(header: tuple[str, ...], rows: dict[str, tuple[Any, ...]], notes: Notes) -> str:
    """Return a table of `name`, formatted values, and the note that the document holds for `name`."""
    return _table(
        header,
        ((_code(name), *(_value(value) for value in values), notes.get(name, "")) for name, values in rows.items()),
    )


def _brain_rows(companion: bool) -> dict[str, tuple[Any, ...]]:
    """Return saved key, matter value, and default for the world size fields or for the other fields."""
    matter, bare = matter_brain_config(), BrainConfig()
    keys = dict(zip((f.name for f in dataclasses.fields(BrainConfig)), bare.to_dict(), strict=True))
    return {
        name: (key, getattr(matter, name), getattr(bare, name))
        for name, key in keys.items()
        if key.startswith("BRAIN_") == companion
    }


def brain_config(notes: Notes) -> str:
    """Return the table of the `BrainConfig` fields that set up the brain."""
    header = ("Field", "Saved key", "Matter config", "`BrainConfig` default", "Meaning")
    return _noted_table(header, _brain_rows(companion=False), notes)


def brain_companion(notes: Notes) -> str:
    """Return the table of the `BrainConfig` fields that hold world input and output sizes."""
    header = ("Field", "Saved key", "Matter config", "`BrainConfig` default", "Use")
    return _noted_table(header, _brain_rows(companion=True), notes)


def _constants(module: Any, names: tuple[str, ...]) -> dict[str, tuple[Any, ...]]:
    return {name: (getattr(module, name),) for name in names}


def plasticity_constants(notes: Notes) -> str:
    """Return the table of the shared plasticity constants."""
    return _noted_table(("Constant", "Value", "Meaning"), _constants(plasticity, PLASTICITY_CONSTANTS), notes)


def grid_config(notes: Notes) -> str:
    """Return the table of the grid `Config` defaults."""
    rows = {name: (value,) for name, value in field_defaults(Config).items()}
    return _noted_table(("Field", "Default", "Rule"), rows, notes)


def chemistry_scalars(notes: Notes) -> str:
    """Return the table of the `compile_catalog` scalar defaults and the spread rate constants."""
    params = inspect.signature(chemistry.compile_catalog).parameters.values()
    rows = {param.name: (param.default,) for param in params if param.name != "path"}
    rows.update(_constants(chemistry, CHEMISTRY_CONSTANTS))
    return _noted_table(("Scalar or constant", "Default", "Meaning"), rows, notes)


def world_config(notes: Notes) -> str:
    """Return the table of the `WorldConfig` defaults."""
    rows = {name: (value,) for name, value in field_defaults(WorldConfig).items()}
    return _noted_table(("Field", "Default", "Meaning"), rows, notes)


def body_config(notes: Notes) -> str:
    """Return the `BodyConfig` defaults in field order, as two field and default column pairs."""
    cells = [(_code(name), _value(value)) for name, value in field_defaults(BodyConfig).items()]
    half = (len(cells) + 1) // 2
    right = cells[half:] + [("", "")] * (2 * half - len(cells))
    rows = (left + pair for left, pair in zip(cells[:half], right, strict=True))
    return _table(("Field", "Default", "Field", "Default"), rows)


def pass_table(notes: Notes) -> str:
    """Return the table of the passes in run order with their default rates."""
    rows = zip(pass_names(), DEFAULT_PASS_RATES, strict=True)
    return _table(
        ("Order", "Pass", "Default rate"),
        ((str(order), _code(name), str(rate)) for order, (name, rate) in enumerate(rows, start=1)),
    )


def senses_constants(notes: Notes) -> str:
    """Return the table of the observation size constants."""
    return _noted_table(("Constant", "Value", "Meaning"), _constants(senses, SENSES_CONSTANTS), notes)


def action_count(notes: Notes) -> str:
    """Return the default action logit count."""
    return str(actions.N_ACTIONS)


def pass_rates(notes: Notes) -> str:
    """Return the default pass rate tuple as inline code."""
    return _code(str(DEFAULT_PASS_RATES))


def catalog_count(notes: Notes) -> str:
    """Return the material count of the shipped catalog."""
    return str(len(chemistry.load_catalog().materials))


CONFIG_BLOCKS: dict[str, Renderer] = {
    "brain-config": brain_config,
    "brain-companion": brain_companion,
    "plasticity-constants": plasticity_constants,
    "grid-config": grid_config,
    "chemistry-scalars": chemistry_scalars,
    "world-config": world_config,
    "body-config": body_config,
    "pass-table": pass_table,
    "senses-constants": senses_constants,
    "action-count": action_count,
}

GUIDE_BLOCKS: dict[str, Renderer] = {
    "catalog-count": catalog_count,
    "pass-rates": pass_rates,
}
