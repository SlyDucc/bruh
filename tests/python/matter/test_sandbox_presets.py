"""Contract tests for slice 2 sandbox presets (brief 230, sections 1.2 and 3).

Written failing-first: `scenarios.sandbox_presets` and the slice 1
`matter.sandbox` scene save/load and step surface do not exist yet,
so this module fails at import until both slices land. The tests pin
only the brief signatures:

- `build_preset_scene(name, grid, chem, seed=42, max_agents=8)`
- the `PRESET_NAMES` and `AGENT_KINDS` registry tuples
- `make_sandbox_agent(kind, loaded_genome=None, loaded_brain_cfg=None)`
  returning a `(brain, params)` pair whose brain obeys the
  `GrowingBrain` duck interface (`initialize_carry` / `apply` /
  `default_params`) that `matter.world.step_world` consumes, the
  same interface the scripted agents in `matter/scripted.py` and
  `matter/scripted_build.py` implement.

The physics assertions stay tolerant in form (any catalog path that
shows the named phenomenon counts) but real in substance: each
starter cycle must contain its ingredients up front and must move
material counts in the expected direction after 16 seeded physics
ticks on a small grid.

Amendments in mail 232 (work plane, cut-face ray targets, box tool)
touch the slice 1 ray picker and the slice 3/4 UI only. They change
no preset names, grids, or agent kinds pinned here.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.io import BrainObs
from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.sandbox import load_scene, save_scene, step_scene_ticks
from evolutionary_neural_networks.matter.schema import POWDER
from evolutionary_neural_networks.matter.world import WorldConfig, init_world, step_world
from evolutionary_neural_networks.scenarios.sandbox_presets import (
    AGENT_KINDS,
    PRESET_NAMES,
    build_preset_scene,
    make_sandbox_agent,
)
from evolutionary_neural_networks.scenarios.scripted_tasks import batched_params

CATALOG_DIR = Path(__file__).resolve().parents[3] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
SEED = 42
MAX_AGENTS = 2
PHYSICS_TICKS = 16

# Presets the brief requires by name. "comm" is registered only when
# `scenarios.comm` exists (it does not yet), so it stays optional:
# when present it joins the build-and-roundtrip loop below on the
# default grid.
REQUIRED_PRESETS = (
    "empty",
    "ecosystem",
    "building",
    "step_up",
    "water_cycle",
    "fire_cycle",
    "plant_cycle",
    "support_collapse",
    "powder_flow",
)

# Scripted kinds the brief requires. `StepBuilder` exists in
# `matter/scripted_build.py`, so "step_builder" is required too.
# "genome" joins the registry only when a genome is loaded, so it is
# not required in the tuple; its no-genome error path is pinned
# separately below.
REQUIRED_AGENT_KINDS = (
    "random",
    "reactive",
    "wait_near_water",
    "chain",
    "fixed",
    "adaptive",
    "dam_builder",
    "step_builder",
)

# Smallest comfortable grids per builder constraint, kept CPU-fast:
# `build_ecosystem_cells` degrades gracefully from 8 by 8 by 8 up,
# `build_building_cells` needs at least 14 by 8 by 14 square, and
# `build_step_up_cells` needs at least 12 by 10 by 12 square. The
# starter cycles are new dioramas, so they get a small square grid
# with headroom for steam to rise and powder to fall.
GRID_BY_PRESET = {
    "empty": Config(8, 8, 8),
    "ecosystem": Config(16, 12, 16),
    "building": Config(16, 12, 16),
    "step_up": Config(16, 12, 16),
    "water_cycle": Config(12, 12, 12),
    "fire_cycle": Config(12, 12, 12),
    "plant_cycle": Config(12, 12, 12),
    "support_collapse": Config(12, 12, 12),
    "powder_flow": Config(12, 12, 12),
}
DEFAULT_GRID = Config(16, 12, 16)

CELLS_FIELDS = ("material", "temp", "charge", "burn", "age", "light", "odor", "sound")
BODIES_FIELDS = (
    "pos",
    "facing",
    "energy",
    "health",
    "body_temp",
    "grounded",
    "inv_mat",
    "inv_temp",
    "inv_age",
    "inv_burn",
    "inv_has",
    "alive",
)

_SHELL_MASKS: dict[tuple[int, int, int], np.ndarray] = {}


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog(CATALOG_DIR)


def _grid_for(name: str) -> Config:
    """Return the small test grid for preset `name`."""
    return GRID_BY_PRESET.get(name, DEFAULT_GRID)


def _mid(chem: Chemistry, name: str) -> int:
    """Return the catalog id for `name`."""
    return chem.names.index(name)


def _as_int(value) -> int:
    """Return a plain int from a scalar scene field."""
    return int(np.asarray(value))


def _counts(material, chem: Chemistry) -> np.ndarray:
    """Return per-material cell counts indexed by catalog id."""
    return np.bincount(np.asarray(material).ravel(), minlength=len(chem.names))


def _count(counts: np.ndarray, chem: Chemistry, name: str) -> int:
    """Return the cell count for material `name` from a counts array."""
    return int(counts[_mid(chem, name)])


def _shell_mask(grid: Config, chem: Chemistry) -> np.ndarray:
    """Return the shell cells of `grid` as `initial_cells` defines them."""
    key = (grid.size_x, grid.size_y, grid.size_z)
    if key not in _SHELL_MASKS:
        reference = initial_cells(grid, chem)
        _SHELL_MASKS[key] = np.asarray(reference.material) == _mid(chem, "bedrock")
    return _SHELL_MASKS[key]


def _assert_shell_intact(material, grid: Config, chem: Chemistry, label: str) -> None:
    """Assert every shell cell of `grid` still holds bedrock."""
    shell = _shell_mask(grid, chem)
    got = np.asarray(material)[shell]
    assert bool(np.all(got == _mid(chem, "bedrock"))), label


def _bits(arr) -> np.ndarray:
    """Return raw comparable bits, viewing 2-byte floats as uint16."""
    out = np.asarray(arr)
    if out.dtype.itemsize == 2:  # bfloat16 fields (temp, light, odor, sound, inv_temp)
        return out.view(np.uint16)
    return out


def _assert_bits_equal(first, second, label: str) -> None:
    """Assert two arrays match in shape, dtype, and raw bits."""
    first_arr = np.asarray(first)
    second_arr = np.asarray(second)
    assert first_arr.shape == second_arr.shape, label
    assert first_arr.dtype == second_arr.dtype, label
    np.testing.assert_array_equal(_bits(first_arr), _bits(second_arr), err_msg=label)


def _assert_scene_roundtrip(scene, loaded, name: str) -> None:
    """Assert a saved and reloaded scene matches the original field by field."""
    for field in CELLS_FIELDS:
        _assert_bits_equal(getattr(scene.cells, field), getattr(loaded.cells, field), f"{name}: cells.{field}")
    for field in BODIES_FIELDS:
        _assert_bits_equal(getattr(scene.bodies, field), getattr(loaded.bodies, field), f"{name}: bodies.{field}")
    assert _as_int(loaded.seed) == _as_int(scene.seed), f"{name}: seed"
    assert _as_int(loaded.tick) == _as_int(scene.tick), f"{name}: tick"
    assert _as_int(loaded.step) == _as_int(scene.step), f"{name}: step"
    assert _as_int(loaded.physics_ticks) == _as_int(scene.physics_ticks), f"{name}: physics_ticks"
    assert loaded.preset == scene.preset, f"{name}: preset"
    assert list(loaded.agent_kinds) == list(scene.agent_kinds), f"{name}: agent_kinds"
    np.testing.assert_array_equal(
        np.asarray(loaded.pass_enabled), np.asarray(scene.pass_enabled), err_msg=f"{name}: pass_enabled"
    )
    np.testing.assert_array_equal(
        np.asarray(loaded.pass_rates), np.asarray(scene.pass_rates), err_msg=f"{name}: pass_rates"
    )
    if scene.rng_key is not None:
        _assert_bits_equal(scene.rng_key, loaded.rng_key, f"{name}: rng_key")


def test_all_presets_build_cleanly_and_pass_scene_roundtrip(chem: Chemistry, tmp_path: Path) -> None:
    """Every registered preset builds small, keeps its shell, and round-trips bit-identical."""
    for name in REQUIRED_PRESETS:
        assert name in PRESET_NAMES, f"required preset missing from PRESET_NAMES: {name}"
    assert len(set(PRESET_NAMES)) == len(PRESET_NAMES), "PRESET_NAMES has duplicates"
    for name in PRESET_NAMES:
        grid = _grid_for(name)
        scene = build_preset_scene(name, grid, chem, seed=SEED, max_agents=MAX_AGENTS)
        shape = tuple(int(size) for size in np.asarray(scene.cells.material).shape)
        assert shape == (grid.size_x, grid.size_y, grid.size_z), f"{name}: cells shape"
        assert scene.preset == name, f"{name}: scene.preset"
        assert _as_int(scene.seed) == SEED, f"{name}: scene.seed"
        assert _as_int(scene.tick) == 0 and _as_int(scene.step) == 0, f"{name}: fresh counters"
        _assert_shell_intact(scene.cells.material, grid, chem, f"{name}: shell after build")
        if name == "empty":
            assert int(np.asarray(scene.bodies.alive).sum()) == 0, "empty: living agents"
        path = tmp_path / f"{name}.npz"
        save_scene(path, scene, chem)
        loaded = load_scene(path, chem)
        _assert_shell_intact(loaded.cells.material, grid, chem, f"{name}: shell after load")
        if name == "empty":
            assert int(np.asarray(loaded.bodies.alive).sum()) == 0, "empty: living agents after load"
        _assert_scene_roundtrip(scene, loaded, name)


def _stepped_cycle(name: str, chem: Chemistry):
    """Build starter cycle `name` small and step it PHYSICS_TICKS ticks."""
    scene = build_preset_scene(name, _grid_for(name), chem, seed=SEED, max_agents=MAX_AGENTS)
    stepped = step_scene_ticks(scene, chem, PHYSICS_TICKS)
    assert _as_int(stepped.tick) > _as_int(scene.tick), f"{name}: tick did not advance"
    return scene, stepped


def _centroid_y(material, material_id: int) -> float | None:
    """Return the mean y of cells holding `material_id`, or None when absent."""
    ys = np.nonzero(np.asarray(material) == material_id)[1]
    return float(ys.mean()) if ys.size else None


def test_starter_cycle_scenes_exhibit_expected_physics(chem: Chemistry) -> None:
    """Each starter cycle shows its named phenomenon within 16 seeded ticks."""
    # water_cycle: evaporation (water to vapor or steam), condensation
    # of pre-placed vapor or steam back to water, or freezing of
    # water to ice all show the cycle turning. The catalog gives
    # three real paths: the water+air reaction above 25 degrees, the
    # 100-degree heat transition to steam, and vapor condensing
    # below 23 degrees near the cold top.
    scene, stepped = _stepped_cycle("water_cycle", chem)
    before = _counts(scene.cells.material, chem)
    after = _counts(stepped.cells.material, chem)
    assert _count(before, chem, "water") > 0, "water_cycle: no water placed"
    evaporated = _count(after, chem, "vapor") > _count(before, chem, "vapor") or _count(after, chem, "steam") > _count(
        before, chem, "steam"
    )
    condensed = _count(after, chem, "water") > _count(before, chem, "water") and (
        _count(before, chem, "vapor") > 0 or _count(before, chem, "steam") > 0 or _count(before, chem, "ice") > 0
    )
    frozen = _count(after, chem, "ice") > _count(before, chem, "ice")
    assert evaporated or condensed or frozen, "water_cycle: water phase counts never changed"
    water_family = sum(_count(after, chem, part) for part in ("water", "vapor", "steam"))
    assert water_family > 0, "water_cycle: water family vanished"

    # fire_cycle: burning cells heat neighbors by a fixed amount per
    # tick and ignite flammable neighbors, and burned-out cells
    # become smoke or ash. Ash growth, smoke growth, or a rising
    # count of hot (100 degrees or more) cells proves the fire ran.
    scene, stepped = _stepped_cycle("fire_cycle", chem)
    before = _counts(scene.cells.material, chem)
    after = _counts(stepped.cells.material, chem)
    assert _count(before, chem, "fire") > 0, "fire_cycle: no fire placed"
    assert int((np.asarray(scene.cells.burn) > 0).sum()) > 0, "fire_cycle: no burning cells placed"
    hot_before = int((np.asarray(scene.cells.temp).astype(np.float32) >= 100.0).sum())
    hot_after = int((np.asarray(stepped.cells.temp).astype(np.float32) >= 100.0).sum())
    ash_grew = _count(after, chem, "ash") > _count(before, chem, "ash")
    smoke_grew = _count(after, chem, "smoke") > _count(before, chem, "smoke")
    heat_spread = hot_after > hot_before
    assert ash_grew or smoke_grew or heat_spread, "fire_cycle: no ash, smoke, or heat spread"

    # plant_cycle: a seed with water in its 26-neighborhood emits a
    # plant (germination), plants emit seed, and aged plants become
    # fruit. Any of the three counts rising shows the cycle turning.
    scene, stepped = _stepped_cycle("plant_cycle", chem)
    before = _counts(scene.cells.material, chem)
    after = _counts(stepped.cells.material, chem)
    assert _count(before, chem, "seed") + _count(before, chem, "plant") > 0, "plant_cycle: no seed or plant placed"
    assert _count(before, chem, "water") > 0, "plant_cycle: no water placed"
    grew = (
        _count(after, chem, "plant") > _count(before, chem, "plant")
        or _count(after, chem, "fruit") > _count(before, chem, "fruit")
        or _count(after, chem, "seed") > _count(before, chem, "seed")
    )
    assert grew, "plant_cycle: no germination, seeding, or fruit"

    # support_collapse: an interior solid whose support distance
    # exceeds its span breaks into its `break_into` product (wood to
    # ash, brick to clay, glass to sand) in the support pass. The
    # product count rising for some breakable material placed up
    # front proves the collapse ran.
    scene, stepped = _stepped_cycle("support_collapse", chem)
    before = _counts(scene.cells.material, chem)
    after = _counts(stepped.cells.material, chem)
    break_into = np.asarray(chem.break_into)
    breakables = [idx for idx in range(len(chem.names)) if int(break_into[idx]) >= 0 and int(before[idx]) > 0]
    assert breakables, "support_collapse: no breakable material placed"
    broke = any(int(after[int(break_into[idx])]) > int(before[int(break_into[idx])]) for idx in breakables)
    assert broke, "support_collapse: no break product appeared"

    # powder_flow: unsupported powder swaps downward through gas in
    # the move pass, so the y-centroid of at least one placed powder
    # material must strictly decrease.
    scene, stepped = _stepped_cycle("powder_flow", chem)
    before = _counts(scene.cells.material, chem)
    powder_ids = [idx for idx in range(len(chem.names)) if int(chem.state[idx]) == POWDER and int(before[idx]) > 0]
    assert powder_ids, "powder_flow: no powder placed"
    fell = any(
        (after_y := _centroid_y(stepped.cells.material, idx)) is not None
        and after_y < (_centroid_y(scene.cells.material, idx) or 0.0)
        for idx in powder_ids
    )
    assert fell, "powder_flow: no powder centroid moved down"


def _obs() -> BrainObs:
    """Return one all-air observation with an empty inventory."""
    spatial = np.zeros((54, 10), dtype=np.float32)
    spatial[:, :3] = (170 / 255, 200 / 255, 235 / 255)
    spatial[:, 3] = 1.0
    scalar = np.zeros((16,), dtype=np.float32)
    scalar[15] = 1.0
    return BrainObs(
        spatial=jnp.asarray(spatial),
        scalar=jnp.asarray(scalar),
        aim_features=jnp.asarray(spatial[22]),
        reward_delta=jnp.float32(0.0),
        born=jnp.bool_(False),
    )


def test_agent_registry_builds_all_kinds(chem: Chemistry) -> None:
    """Every scripted kind builds a usable (brain, params) pair; genome needs a genome."""
    for kind in REQUIRED_AGENT_KINDS:
        assert kind in AGENT_KINDS, f"required agent kind missing from AGENT_KINDS: {kind}"
    assert len(set(AGENT_KINDS)) == len(AGENT_KINDS), "AGENT_KINDS has duplicates"
    obs = _obs()
    for kind in AGENT_KINDS:
        if kind == "genome":
            with pytest.raises(ValueError, match="genome"):
                make_sandbox_agent(kind)
            continue
        brain, params = make_sandbox_agent(kind)
        assert isinstance(params, dict), f"{kind}: params is not a dict"
        for attr in ("initialize_carry", "apply", "default_params"):
            assert callable(getattr(brain, attr, None)), f"{kind}: brain lacks {attr}"
        carry = brain.initialize_carry(jax.random.PRNGKey(0), None)
        action, _carry = brain.apply(params, carry, obs)
        assert np.asarray(action.logits).shape == (13,), f"{kind}: logits shape"
    with pytest.raises(ValueError, match="genome"):
        make_sandbox_agent("genome")
    with pytest.raises(ValueError):
        make_sandbox_agent("not-a-kind")
    # World integration: one eager `step_world` per scripted kind on
    # the smallest grid, with params broadcast to one agent the way
    # `scenarios.scripted_tasks.make_trace_fn` does it.
    grid = Config(4, 4, 4)
    cfg = WorldConfig(grid=grid, max_agents=1, physics_ticks=1)
    cells = initial_cells(grid, chem)
    for kind in REQUIRED_AGENT_KINDS:
        brain, params = make_sandbox_agent(kind)
        state = init_world(cfg, chem, brain, jax.random.PRNGKey(0), cells=cells)
        genomes = batched_params(params, 1)
        stepped, _metrics = step_world(state, genomes, chem, brain, cfg)
        assert _as_int(stepped.step) == 1, f"{kind}: step did not advance"
        energy = np.asarray(stepped.bodies.energy).astype(np.float32)
        assert bool(np.all(np.isfinite(energy))), f"{kind}: energy not finite"


def test_plant_on_soil_and_fruit_on_plant_do_not_fall(chem: Chemistry) -> None:
    """Ecosystem preset over 32 ticks: rooted plants and attached fruit never fall.

    Amendment (mail 245, Gate 4 plant cycle guard): plant (span 0)
    directly above soil (powder ground, support distance 0) and
    fruit directly above a plant (distance 0 by the upward step)
    are supported, so the solids-fall change must not move them while rooted.
    Amended after slice-2 probing (brief 243 section 1.2/2.3: plant and
    fruit are fall-default solids, span 0): powder soil can slide out
    from under a plant column in the move pass, after which the column
    legitimately falls intact and re-grounds on the soil below (seed 42:
    columns (10, 14) and (14, 6) drop 2 cells, centroid 7.2 -> 6.4, all
    10 plants conserved, every column ends rooted on soil). The guard
    therefore pins end-state rootedness of every plant column and the
    attached fruit staying on top of its column, not a frozen centroid.
    The shipped preset places its one fruit on soil, never adjacent
    to a plant (nearest plant is 6+ cells away at seed 42), so this
    test also attaches one fruit directly above the topmost plant
    in the preset scene to pin the attached-fruit clause.
    """
    import dataclasses

    grid = _grid_for("ecosystem")
    scene = build_preset_scene("ecosystem", grid, chem, seed=SEED, max_agents=MAX_AGENTS)
    material = np.asarray(scene.cells.material)
    plant_id, fruit_id, soil_id = _mid(chem, "plant"), _mid(chem, "fruit"), _mid(chem, "soil")
    plant_coords = np.argwhere(material == plant_id)
    fruit_coords = [tuple(int(v) for v in coord) for coord in np.argwhere(material == fruit_id)]
    assert plant_coords.shape[0] > 0, "ecosystem: no plant placed"
    assert fruit_coords, "ecosystem: no fruit placed"

    def on_soil(mat: np.ndarray) -> int:
        return int(((mat == plant_id)[:, 1:, :] & (mat == soil_id)[:, :-1, :]).sum())

    assert on_soil(material) > 0, "ecosystem: no plant rooted on soil"

    air_id = _mid(chem, "air")
    candidates = [
        coord
        for coord in plant_coords
        if int(coord[1]) <= grid.size_y - 3 and int(material[int(coord[0]), int(coord[1]) + 1, int(coord[2])]) == air_id
    ]
    assert candidates, "ecosystem: no plant with air above it"
    top = max(candidates, key=lambda coord: int(coord[1]))
    attached = (int(top[0]), int(top[1]) + 1, int(top[2]))
    new_material = material.copy()
    new_material[attached] = fruit_id
    scene = dataclasses.replace(scene, cells=scene.cells.replace(material=jnp.asarray(new_material, jnp.uint8)))

    stepped = step_scene_ticks(scene, chem, 32)
    after = np.asarray(stepped.cells.material)
    assert int((after == plant_id).sum()) == int((material == plant_id).sum()), "ecosystem: plant count changed"
    lowest: dict[tuple[int, int], int] = {}
    for px, py, pz in np.argwhere(after == plant_id):
        key = (int(px), int(pz))
        lowest[key] = min(lowest.get(key, int(py)), int(py))
    assert lowest, "ecosystem: all plants gone after 32 ticks"
    for (px, pz), ly in lowest.items():
        assert ly > 0 and int(after[px, ly - 1, pz]) == soil_id, (
            f"ecosystem: plant column {(px, pz)} not rooted on soil (lowest y={ly})"
        )
    assert on_soil(after) == len(lowest), "ecosystem: on-soil plant count != plant columns"
    for coord in fruit_coords:
        assert int(after[coord]) == fruit_id, f"ecosystem: preset fruit fell or changed at {coord}"
    host_top = max(
        int(py) for px, py, pz in np.argwhere(after == plant_id) if (int(px), int(pz)) == (attached[0], attached[2])
    )
    assert int(after[attached[0], host_top + 1, attached[2]]) == fruit_id, (
        "ecosystem: fruit attached to plant fell or changed"
    )
