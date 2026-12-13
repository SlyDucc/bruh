"""Sandbox preset scenes, starter cycles, and the scripted agent registry.

This module is the scenarios-layer companion of brief 230 section 1.2.
It owns every material-name literal for sandbox content: named presets
are built here from catalog names, then handed to the headless
`matter.sandbox` scene surface as plain `Cells` plus dead `Bodies`.

The `matter.sandbox` import is lazy (inside `build_preset_scene`) so
this module imports cleanly before slice 1 lands. The cell builders
take only `(grid, chem, seed)` and need no `Scene`, so preset physics
probes can run them directly against `matter.step.run_ticks`.
"""

from __future__ import annotations

import importlib.util
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.scripted import (
    AdaptiveForager,
    ChainAgent,
    FixedForager,
    RandomAgent,
    ReactiveForager,
    WaitNearWater,
)
from evolutionary_neural_networks.matter.scripted_build import DamBuilder, StepBuilder
from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES
from evolutionary_neural_networks.scenarios.building import build_building_cells
from evolutionary_neural_networks.scenarios.ecosystem import build_ecosystem_cells, material_id


def _module_exists(name: str) -> bool:
    """Return whether package module `name` can be found."""
    return importlib.util.find_spec(name) is not None


_HAS_STEP_UP = _module_exists("evolutionary_neural_networks.scenarios.step_up")
_HAS_COMM = _module_exists("evolutionary_neural_networks.scenarios.comm")

PRESET_NAMES: tuple[str, ...] = (
    ("empty", "ecosystem", "building")
    + (("step_up",) if _HAS_STEP_UP else ())
    + ("water_cycle", "fire_cycle", "plant_cycle", "support_collapse", "powder_flow")
    + (("comm",) if _HAS_COMM else ())
)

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


class _Editor:
    """Small interior-only cell painter over `initial_cells`."""

    def __init__(self, grid: Config, chem: Chemistry) -> None:
        self.grid = grid
        self.chem = chem
        self.base = initial_cells(grid, chem)
        self.material = np.array(self.base.material, dtype=np.uint8)
        self.temp = np.array(self.base.temp, dtype=np.float32)
        self.burn = np.zeros(self.material.shape, dtype=np.uint8)
        self.age = np.zeros(self.material.shape, dtype=np.uint8)
        self.charge = np.zeros(self.material.shape, dtype=np.int8)

    def interior(self, x: int, y: int, z: int) -> bool:
        """Return whether `(x, y, z)` is strictly inside the shell."""
        return 1 <= x <= self.grid.size_x - 2 and 1 <= y <= self.grid.size_y - 2 and 1 <= z <= self.grid.size_z - 2

    def set(
        self,
        x: int,
        y: int,
        z: int,
        name: str,
        *,
        temp: float | None = None,
        burn: int = 0,
        age: int = 0,
    ) -> None:
        """Paint one interior cell, resetting temp unless overridden."""
        if not self.interior(x, y, z):
            return
        mid = material_id(self.chem, name)
        self.material[x, y, z] = mid
        self.temp[x, y, z] = float(self.chem.start_temp[mid]) if temp is None else float(temp)
        self.burn[x, y, z] = burn
        self.age[x, y, z] = age
        self.charge[x, y, z] = 0

    def box(
        self,
        x0: int,
        y0: int,
        z0: int,
        x1: int,
        y1: int,
        z1: int,
        name: str,
        *,
        temp: float | None = None,
        burn: int = 0,
        age: int = 0,
    ) -> None:
        """Paint the inclusive box, clipped to the interior."""
        xa, xb = max(1, min(x0, x1)), min(self.grid.size_x - 2, max(x0, x1))
        ya, yb = max(1, min(y0, y1)), min(self.grid.size_y - 2, max(y0, y1))
        za, zb = max(1, min(z0, z1)), min(self.grid.size_z - 2, max(z0, z1))
        if xa > xb or ya > yb or za > zb:
            return
        mid = material_id(self.chem, name)
        self.material[xa : xb + 1, ya : yb + 1, za : zb + 1] = mid
        fill_temp = float(self.chem.start_temp[mid]) if temp is None else float(temp)
        slice_ = (slice(xa, xb + 1), slice(ya, yb + 1), slice(za, zb + 1))
        self.temp[slice_] = fill_temp
        self.burn[slice_] = burn
        self.age[slice_] = age
        self.charge[slice_] = 0

    def cells(self) -> Cells:
        """Return the painted cells as a `Cells` value."""
        return self.base.replace(
            material=jnp.asarray(self.material, dtype=jnp.uint8),
            temp=jnp.asarray(self.temp, dtype=jnp.float32).astype(jnp.bfloat16),
            burn=jnp.asarray(self.burn, dtype=jnp.uint8),
            age=jnp.asarray(self.age, dtype=jnp.uint8),
            charge=jnp.asarray(self.charge, dtype=jnp.int8),
        )


def _soil_floor(editor: _Editor) -> None:
    """Fill the two interior layers above the bottom shell with soil."""
    editor.box(1, 1, 1, editor.grid.size_x - 2, 2, editor.grid.size_z - 2, "soil")


def _center(grid: Config) -> tuple[int, int]:
    """Return the middle interior `(x, z)` column of `grid`."""
    return grid.size_x // 2, grid.size_z // 2


def build_empty_cells(grid: Config, chem: Chemistry, seed: int = 42) -> Cells:
    """Build the empty preset: soil floor over air, nothing alive."""
    del seed  # the empty scene has no seeded layout choices
    editor = _Editor(grid, chem)
    _soil_floor(editor)
    return editor.cells()


def build_water_cycle_cells(grid: Config, chem: Chemistry, seed: int = 42) -> Cells:
    """Build hot water plus cold vapor so the water cycle turns fast.

    A heated pool sits on the soil floor; water above 100 degrees
    becomes steam in the heat pass. A cold vapor bank floats higher
    up; vapor below 23 degrees condenses back to water. Either path
    alone shows the cycle within a few ticks.
    """
    del seed
    editor = _Editor(grid, chem)
    _soil_floor(editor)
    cx, cz = _center(grid)
    editor.box(cx - 2, 3, cz - 2, cx + 2, 4, cz + 2, "water", temp=130.0)
    top = grid.size_y - 3
    # Keep the vapor bank strictly above the water pool (rows 3-4):
    # on short grids `top - 1` would overlap the pool and overwrite
    # half of it, so clamp the bank's bottom row to row 5. On a grid
    # too short for that row to fit below `top`, skip the bank rather
    # than let `box` swap and clip it into the pool rows.
    vapor_lo = max(top - 1, 5)
    if vapor_lo <= top:
        editor.box(cx - 2, vapor_lo, cz - 2, cx + 2, top, cz + 2, "vapor", temp=10.0)
    return editor.cells()


def build_fire_cycle_cells(grid: Config, chem: Chemistry, seed: int = 42) -> Cells:
    """Build a burning wood pile whose burn-down yields ash and smoke.

    Short burn counters make the outcome deterministic: burning
    wood becomes ash and burning fire becomes smoke within a few
    fire-pass runs, while both heat their neighbors meanwhile.
    """
    del seed
    editor = _Editor(grid, chem)
    _soil_floor(editor)
    cx, cz = _center(grid)
    editor.box(cx - 2, 3, cz - 2, cx + 2, 4, cz + 2, "wood")
    editor.box(cx - 1, 3, cz - 1, cx + 1, 3, cz + 1, "wood", burn=3)
    editor.box(cx - 1, 4, cz - 1, cx + 1, 4, cz + 1, "fire", burn=2)
    editor.set(cx, 3, cz, "fire", burn=2)
    return editor.cells()


def build_plant_cycle_cells(grid: Config, chem: Chemistry, seed: int = 42) -> Cells:
    """Build seeds and plants beside water on a soil floor.

    Seeds touch water within their 26-neighborhood so they can
    germinate into plants, plants can emit new seeds, and one
    mature plant sits one tick short of fruiting so the cycle
    visibly advances even before any emit draw lands.
    """
    del seed
    editor = _Editor(grid, chem)
    _soil_floor(editor)
    cx, cz = _center(grid)
    editor.box(cx - 3, 3, cz - 2, cx - 1, 3, cz + 2, "water")
    for x in range(cx, cx + 3):
        for z in range(cz - 2, cz + 3):
            editor.set(x, 3, z, "seed")
    editor.box(cx, 3, cz - 1, cx + 1, 3, cz + 1, "plant")
    editor.set(cx + 2, 4, cz, "plant", age=0)
    editor.set(cx + 2, 3, cz - 2, "plant", age=84)
    editor.set(cx + 2, 3, cz + 2, "plant", age=84)
    return editor.cells()


def build_support_collapse_cells(grid: Config, chem: Chemistry, seed: int = 42) -> Cells:
    """Build a pillar, a long wood cantilever, and a floating platform.

    Wood spans only 3 cells of support distance. The beam reaches
    well past that from its pillar, and the platform floats free,
    so the support pass breaks both into ash on its first run.
    """
    del seed
    editor = _Editor(grid, chem)
    _soil_floor(editor)
    cx, cz = _center(grid)
    beam_y = min(grid.size_y - 3, 7)
    editor.box(cx - 3, 3, cz, cx - 3, beam_y, cz, "wood")
    editor.box(cx - 3, beam_y, cz, cx + 3, beam_y, cz, "wood")
    editor.box(cx + 2, beam_y, cz - 1, cx + 3, beam_y, cz + 1, "wood")
    plat_y = min(grid.size_y - 2, beam_y + 2)
    if plat_y > beam_y:
        editor.box(cx + 1, plat_y, cz - 1, cx + 3, plat_y, cz + 1, "wood")
    return editor.cells()


def build_powder_flow_cells(grid: Config, chem: Chemistry, seed: int = 42) -> Cells:
    """Build an elevated sand pile over air so the powder falls.

    Unsupported powder swaps downward through gas in the move
    pass, so the pile centroid drops every tick until it lands
    on the soil floor.
    """
    del seed
    editor = _Editor(grid, chem)
    _soil_floor(editor)
    cx, cz = _center(grid)
    pile_y = min(grid.size_y - 3, 8)
    editor.box(cx - 2, pile_y - 1, cz - 2, cx + 2, pile_y, cz + 2, "sand")
    editor.box(cx - 1, pile_y + 1, cz - 1, cx + 1, pile_y + 1, cz + 1, "sand")
    return editor.cells()


def build_ecosystem_preset_cells(grid: Config, chem: Chemistry, seed: int = 42) -> Cells:
    """Build the ecosystem preset cells with the seeded ecosystem builder."""
    return build_ecosystem_cells(grid, chem, seed)


def build_building_preset_cells(grid: Config, chem: Chemistry, seed: int = 42) -> Cells:
    """Build the building preset cells with the seeded building builder."""
    cells, _spawn, _meta = build_building_cells(grid, chem, seed)
    return cells


def build_step_up_preset_cells(grid: Config, chem: Chemistry, seed: int = 42) -> Cells:
    """Build the step-up preset cells with the seeded step-up builder."""
    from evolutionary_neural_networks.scenarios.step_up import build_step_up_cells

    cells, _spawn, _meta = build_step_up_cells(grid, chem, seed)
    return cells


def build_comm_preset_cells(grid: Config, chem: Chemistry, seed: int = 42) -> Cells:
    """Build the comm preset cells from `scenarios.comm` when present."""
    import importlib

    comm = importlib.import_module("evolutionary_neural_networks.scenarios.comm")
    for attr in ("build_comm_cells", "build_cells", "build_comm_scene"):
        builder = getattr(comm, attr, None)
        if callable(builder):
            result = builder(grid, chem, seed)
            if isinstance(result, tuple):
                return result[0]
            return result.cells if hasattr(result, "cells") else result
    raise ValueError("scenarios.comm exposes no cell builder (build_comm_cells)")


CellBuilder = Any

_CELL_BUILDERS: dict[str, CellBuilder] = {
    "empty": build_empty_cells,
    "ecosystem": build_ecosystem_preset_cells,
    "building": build_building_preset_cells,
    "water_cycle": build_water_cycle_cells,
    "fire_cycle": build_fire_cycle_cells,
    "plant_cycle": build_plant_cycle_cells,
    "support_collapse": build_support_collapse_cells,
    "powder_flow": build_powder_flow_cells,
}
if _HAS_STEP_UP:
    _CELL_BUILDERS["step_up"] = build_step_up_preset_cells
if _HAS_COMM:
    _CELL_BUILDERS["comm"] = build_comm_preset_cells


def build_preset_scene(
    name: str,
    grid: Config,
    chem: Chemistry,
    seed: int = 42,
    max_agents: int = 8,
) -> Any:
    """Build one fresh `matter.sandbox.Scene` for preset `name`.

    The scene starts at tick and step zero with every pass enabled
    at the shipped `DEFAULT_PASS_RATES`, no living agents, and a
    seeded rng key, so a built preset replays deterministically.
    """
    from evolutionary_neural_networks.matter.bodies import BodyConfig
    from evolutionary_neural_networks.matter.sandbox import Scene, empty_bodies

    builder = _CELL_BUILDERS.get(name)
    if builder is None:
        raise ValueError(f"unknown sandbox preset {name!r}; choices: {sorted(_CELL_BUILDERS)}")
    cells = builder(grid, chem, int(seed))
    return Scene(
        cells=cells,
        bodies=empty_bodies(int(max_agents), BodyConfig()),
        seed=int(seed),
        tick=0,
        step=0,
        pass_enabled=(True,) * 8,
        pass_rates=DEFAULT_PASS_RATES,
        agent_kinds=(),
        physics_ticks=4,
        rng_key=jax.random.PRNGKey(int(seed)),
        preset=name,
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
) -> tuple[Any, Any]:
    """Return `(brain, params)` for one sandbox agent `kind`.

    Scripted kinds return a fresh brain with its `default_params()`.
    The `"genome"` kind requires `loaded_genome` and wraps it in a
    `GrowingBrain` built from `loaded_brain_cfg` (or the default
    matter brain config when no config is supplied).
    """
    if kind == "genome":
        if loaded_genome is None:
            raise ValueError("genome agent requires a loaded genome (loaded_genome=None)")
        config = dict(loaded_brain_cfg) if loaded_brain_cfg else matter_brain_config()
        return GrowingBrain(config), loaded_genome
    factory = _AGENT_FACTORIES.get(kind)
    if factory is None:
        raise ValueError(f"unknown sandbox agent kind {kind!r}; choices: {sorted(_AGENT_FACTORIES)}")
    brain = factory()
    return brain, brain.default_params()
