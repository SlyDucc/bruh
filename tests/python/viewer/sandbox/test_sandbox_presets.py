"""Contract tests for slice 2 sandbox presets (brief 230, sections 1.2 and 3).

The tests pin only the brief signatures:

- `build_preset_scene(name, grid, chem, seed=42, max_agents=8)`
- the `PRESET_NAMES` and `AGENT_KINDS` registry tuples
- `make_sandbox_agent(kind, loaded_genome=None, loaded_brain_cfg=None)`
  returning a `(brain, params)` pair whose brain obeys the
  `GrowingBrain` duck interface (`initialize_carry` / `apply` /
  `default_params`) that `matter.world.step_world` consumes, the
  same interface the scripted agents in `matter/scripted/agents.py` and `matter/scripted/build.py` implement.

The physics assertions stay tolerant in form (any catalog path that
shows the named phenomenon counts) but real in substance: each
starter cycle must contain its ingredients up front and must move
material counts in the expected direction after 16 seeded physics ticks on a small grid.

Fast-tests slice (brief 319, mails 344/346): each starter cycle
also has a fast sibling that steps one small grid with only the
passes its phenomenon needs. Round 3 (brief 372 section 3B/3C):
the siblings step through the session `canonical_pass_jits` with
the same per-pass key fold, phase, and rate gate `run_ticks`
applies to a single-pass subset, so trajectories match the old
eager subset stepper bit for bit. The fast siblings use the
same seed (42) and the same assertions as the slow versions, but
a smaller grid (8 cubed instead of 12) and a subset of passes,
so their RNG stream and trajectory differ from the slow
siblings. The original all-passes versions stay as slow tests.
The plant guard shrinks to a few `support_pass` ticks on a
three-cell column plus a fall-capable fruit-over-air control, and
the registry fast sibling builds each kind and initialises it once on tiny inputs.

Round 2 (mail 369): the water sibling steps only the first heat
tick, and the support siblings run one jitted `support_pass`
instead of 94 and 80 eager backend compiles. Round 4 (mail 386):
the powder sibling steps one full 8-phase move cycle and the two
builder applies run under one jit each instead of 99 eager compiles.
"""

import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _sandbox_presets_helpers import (
    _as_int,
    apply_once_jitted,
    assert_scene_roundtrip,
    assert_shell_intact,
    check_fire_cycle,
    check_plant_cycle,
    check_powder_flow,
    check_support_collapse,
    check_water_cycle,
    run_plant_guard,
)

from evolutionary_neural_networks.brains.io import BrainObs
from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.sandbox import load_scene, save_scene, step_scene_ticks
from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES
from evolutionary_neural_networks.matter.world import WorldConfig, init_world, step_world
from evolutionary_neural_networks.scenarios.tasks.scripted_tasks import batched_params
from evolutionary_neural_networks.viewer.sandbox.presets import (
    AGENT_KINDS,
    PRESET_NAMES,
    build_preset_scene,
    make_sandbox_agent,
)

pytestmark = pytest.mark.xdist_group("passes")

SEED = 42
MAX_AGENTS = 2
PHYSICS_TICKS = 16

# Presets the brief requires by name ("comm" joins via the loop below).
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

# Scripted kinds the brief requires ("genome" needs a loaded genome;
# its no-genome error path is pinned separately below).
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

# Build-only grids for the roundtrip test (no stepping): ecosystem
# degrades gracefully from 8 cubed up; building and step_up need the
# larger square footprints below.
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

# Fast starter-cycle grids: 8 cubed is the smallest cube where the
# water, fire, plant, and powder dioramas still show their phenomenon.
# Support is absent: it needs its 12-cubed length (at 8 cubed the beam
# touches the shell wall and nothing breaks); see its test.
FAST_GRID_BY_PRESET = {
    "water_cycle": Config(8, 8, 8),
    "fire_cycle": Config(8, 8, 8),
    "plant_cycle": Config(8, 8, 8),
    "powder_flow": Config(8, 8, 8),
}

# Pass indexes in `matter.step.DEFAULT_PASSES` order each fast cycle needs.
FAST_PASSES = {
    "water_cycle": (3,),
    "fire_cycle": (4,),
    "plant_cycle": (6,),
    "powder_flow": (0,),
}
PASS_NAMES = ("move", "support", "react", "heat", "fire", "charge", "life", "fields")
CYCLE_CHECKS = {
    "water_cycle": check_water_cycle,
    "fire_cycle": check_fire_cycle,
    "plant_cycle": check_plant_cycle,
    "support_collapse": check_support_collapse,
    "powder_flow": check_powder_flow,
}


def _grid_for(name: str) -> Config:
    """Return the small test grid for preset `name`."""
    return GRID_BY_PRESET.get(name, DEFAULT_GRID)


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
        assert_shell_intact(scene.cells.material, grid, chem, f"{name}: shell after build")
        if name == "empty":
            assert int(np.asarray(scene.bodies.alive).sum()) == 0, "empty: living agents"
        path = tmp_path / f"{name}.npz"
        save_scene(path, scene, chem)
        loaded = load_scene(path, chem)
        assert_shell_intact(loaded.cells.material, grid, chem, f"{name}: shell after load")
        if name == "empty":
            assert int(np.asarray(loaded.bodies.alive).sum()) == 0, "empty: living agents after load"
        assert_scene_roundtrip(scene, loaded, name)


def _stepped_fast_cycle(name: str, chem: Chemistry, canonical_pass_jits, ticks: int = PHYSICS_TICKS):
    """Build starter cycle `name` on its fast grid and step `ticks` with its passes.

    Steps the single needed pass through `canonical_pass_jits`, applying
    the same rate gate, phase `(tick // rate) % 8`, and key fold
    `tick * 16 + 0` that `run_ticks` applies to a one-pass subset, so
    the trajectory matches the old eager subset stepper bit for bit.
    """
    scene = build_preset_scene(name, FAST_GRID_BY_PRESET[name], chem, seed=SEED, max_agents=MAX_AGENTS)
    index = FAST_PASSES[name][0]
    rate = DEFAULT_PASS_RATES[index]
    pass_jit = canonical_pass_jits[PASS_NAMES[index]]
    key = scene.rng_key if scene.rng_key is not None else jax.random.PRNGKey(int(scene.seed))
    cells = scene.cells
    for tick in range(ticks):
        if tick % rate == 0:
            cells = pass_jit(cells, jax.random.fold_in(key, tick * 16), jnp.asarray((tick // rate) % 8, jnp.int32))
    stepped = dataclasses.replace(scene, cells=cells, tick=int(scene.tick) + ticks)
    assert _as_int(stepped.tick) > _as_int(scene.tick), f"{name}: tick did not advance"
    return scene, stepped


def test_water_cycle_scene_exhibits_expected_physics(chem: Chemistry, canonical_pass_jits) -> None:
    """Fast sibling: one seeded heat tick turns the 130-degree pool to steam on an 8-cubed grid.

    Mail 369 failure 3: in 16 ticks the net phase counts return to
    unchanged. Heat (rate 2) runs at tick 0, diffuses once, then
    thresholds apply: the worst-cooled pool cell (bottom corner
    over soil) lands near 126 degrees, above water's 100-degree
    `temp_high`, so the pool becomes steam. Over eight heat runs
    the steam cools below its 100-degree `temp_low` and returns to
    water, while the vapor bank just above the pool is heated past
    its 23-degree condensation point; the slow react evaporation
    pass is also absent here. One tick keeps the evidence full.
    """
    scene, stepped = _stepped_fast_cycle("water_cycle", chem, canonical_pass_jits, ticks=1)
    check_water_cycle(chem, scene, stepped)


def test_fire_cycle_scene_exhibits_expected_physics(chem: Chemistry, canonical_pass_jits) -> None:
    """Fast sibling: the fire cycle runs within 16 seeded fire-pass ticks on an 8-cubed grid."""
    scene, stepped = _stepped_fast_cycle("fire_cycle", chem, canonical_pass_jits)
    check_fire_cycle(chem, scene, stepped)


def test_plant_cycle_scene_exhibits_expected_physics(chem: Chemistry, canonical_pass_jits) -> None:
    """Fast sibling: the plant cycle turns within 16 seeded life-pass ticks on an 8-cubed grid."""
    scene, stepped = _stepped_fast_cycle("plant_cycle", chem, canonical_pass_jits)
    check_plant_cycle(chem, scene, stepped)


def test_support_collapse_scene_exhibits_expected_physics(chem: Chemistry, canonical_pass_jits) -> None:
    """Fast sibling: the cantilever breaks on the first support tick on a 12-cubed grid.

    `support_pass` is exact in one pass (three internal
    relaxations, spans at most 3; key and phase ignored), and the
    builder puts the beam past wood's span of 3 by design. The
    grid stays 12 deep: at 8 cubed the clipped beam end touches
    the shell wall, a distance-zero ground, and nothing breaks.
    One jitted tick replaces the old 94 eager backend compiles.
    """
    scene = build_preset_scene(
        "support_collapse", _grid_for("support_collapse"), chem, seed=SEED, max_agents=MAX_AGENTS
    )
    key = scene.rng_key if scene.rng_key is not None else jax.random.PRNGKey(SEED)
    stepped_cells = canonical_pass_jits["support"](scene.cells, key, jnp.asarray(0, jnp.int32))
    stepped = dataclasses.replace(scene, cells=stepped_cells, tick=int(scene.tick) + 1)
    assert _as_int(stepped.tick) > _as_int(scene.tick), "support_collapse: tick did not advance"
    check_support_collapse(chem, scene, stepped)


def test_powder_flow_scene_exhibits_expected_physics(chem: Chemistry, canonical_pass_jits) -> None:
    """Fast sibling: powder falls within one full 8-phase move cycle on an 8-cubed grid.

    Round 3 row: 1.2 s with 0 compiles, pure execution of 16 move
    ticks. Move rate is 1 and phase cycles 0..7, so 8 ticks pair
    every pile cell belowward once; the pile bottom (y=4) sits over
    air (y=3) above the soil top (y=2), so the centroid drops.
    """
    scene, stepped = _stepped_fast_cycle("powder_flow", chem, canonical_pass_jits, ticks=8)
    check_powder_flow(chem, scene, stepped)


@pytest.mark.slow
def test_starter_cycle_scenes_exhibit_expected_physics(chem: Chemistry) -> None:
    """Each starter cycle shows its named phenomenon within 16 seeded ticks (all passes, slow)."""
    for name, check in CYCLE_CHECKS.items():
        scene = build_preset_scene(name, _grid_for(name), chem, seed=SEED, max_agents=MAX_AGENTS)
        stepped = step_scene_ticks(scene, chem, PHYSICS_TICKS)
        assert _as_int(stepped.tick) > _as_int(scene.tick), f"{name}: tick did not advance"
        check(chem, scene, stepped)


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


def _step_world_all_kinds(chem: Chemistry, physics_ticks: int) -> None:
    """Step every scripted kind once through `step_world` on the smallest grid."""
    grid = Config(4, 4, 4)
    cfg = WorldConfig(grid=grid, max_agents=1, physics_ticks=physics_ticks)
    cells = initial_cells(grid, chem)
    for kind in REQUIRED_AGENT_KINDS:
        brain, params = make_sandbox_agent(kind)
        state = init_world(cfg, chem, brain, jax.random.PRNGKey(0), cells=cells)
        genomes = batched_params(params, 1)
        stepped, _metrics = step_world(state, genomes, chem, brain, cfg)
        assert _as_int(stepped.step) == 1, f"{kind}: step did not advance"
        energy = np.asarray(stepped.bodies.energy).astype(np.float32)
        assert bool(np.all(np.isfinite(energy))), f"{kind}: energy not finite"


def test_agent_registry_builds_all_kinds(chem: Chemistry) -> None:
    """Shrunk registry check: build and initialise each kind; apply only the builder kinds.

    Applying every kind in this test cost 2.9 s and 123 backend
    compiles (after-profile row). The six scripted kinds are
    applied in `test_scripted.py::test_duck_interface_jitted_deterministic`,
    so here every kind keeps its factory, duck-attribute, and
    carry-init checks, and only `dam_builder` and `step_builder`
    are applied, each under one jit (round 3 row: 1.6 s, 99 eager
    compiles from those two applies). Slow siblings step every kind.
    """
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
        if kind in ("dam_builder", "step_builder"):
            action = apply_once_jitted(brain, params, carry, obs)
            assert np.asarray(action.logits).shape == (13,), f"{kind}: logits shape"
    with pytest.raises(ValueError, match="genome"):
        make_sandbox_agent("genome")
    with pytest.raises(ValueError):
        make_sandbox_agent("not-a-kind")


@pytest.mark.slow
def test_agent_registry_steps_all_kinds_without_physics(chem: Chemistry) -> None:
    """Slow world integration: every scripted kind steps `step_world` once with zero physics ticks.

    `step_world` compiles every primitive it touches, so this
    stays slow. Its fast sibling is
    `test_agent_registry_builds_all_kinds`, which builds and applies
    each kind once on tiny inputs without stepping a world.
    """
    _step_world_all_kinds(chem, physics_ticks=0)


@pytest.mark.slow
def test_agent_registry_step_world_with_physics_all_kinds(chem: Chemistry) -> None:
    """Slow sibling: every scripted kind steps `step_world` with one physics tick."""
    _step_world_all_kinds(chem, physics_ticks=1)


def test_plant_on_soil_and_fruit_on_plant_do_not_fall(chem: Chemistry, canonical_pass_jits) -> None:
    """Shrunk guard with a fall-capable control, under one jitted `support_pass`.

    The soil/plant/fruit column is rooted, so it must not move.
    A lone fruit over air in a diagonal column is unsupported
    (span 0) with lighter gas below, so the same ticks must drop
    it; without that control the guard could never fail, because
    plants and fruit only fall when fluid lies below them.
    The layout, ticks, and assertions are unchanged; one jitted
    `support_pass` replaces the old 80 eager backend compiles.
    """
    cells = initial_cells(Config(4, 6, 4), chem)
    material = np.array(cells.material)
    column = {(2, 1, 2): "soil", (2, 2, 2): "plant", (2, 3, 2): "fruit"}
    control = (1, 4, 1)
    for coord, name in column.items():
        material[coord] = chem.names.index(name)
    material[control] = chem.names.index("fruit")
    placed = cells.replace(material=jnp.asarray(material, jnp.uint8))
    key = jax.random.PRNGKey(SEED)
    support_once = canonical_pass_jits["support"]
    stepped = support_once(placed, key, jnp.asarray(0, jnp.int32))
    stepped = support_once(stepped, key, jnp.asarray(1, jnp.int32))
    after = np.asarray(stepped.material)
    fruit_id = chem.names.index("fruit")
    air_id = chem.names.index("air")
    for coord, name in column.items():
        assert name == chem.names[int(after[coord])], f"column cell {coord} fell or changed from {name}"
    assert int(after[control]) == air_id, "control: fruit over air did not fall out of its start cell"
    assert int(after[control[0], control[1] - 2, control[2]]) == fruit_id, "control: fruit over air never fell"
    assert int((after == fruit_id).sum()) == 2, "control: fruit count changed"


@pytest.mark.slow
def test_plant_on_soil_and_fruit_on_plant_do_not_fall_full_passes(chem: Chemistry) -> None:
    """Slow sibling: the plant guard under all passes for 32 ticks (the original test)."""
    run_plant_guard(
        chem,
        _grid_for("ecosystem"),
        seed=SEED,
        max_agents=MAX_AGENTS,
        step_fn=lambda scene: step_scene_ticks(scene, chem, 32),
    )
