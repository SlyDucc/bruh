"""Contract tests for the sandbox presets.

The tests pin only these signatures:

- `build_preset_scene(name, grid, chem, seed=42, max_agents=8)`
- the `PRESET_NAMES` and `AGENT_KINDS` registry tuples
- `make_sandbox_agent(kind, loaded_genome=None, loaded_brain_cfg=None)` returning a `(brain, params)` pair whose brain
  obeys the duck interface (`initialize_carry` / `apply` / `default_params`) that `scenarios.world.step_world` consumes.

The physics assertions accept any catalog path that shows the named phenomenon: each starter cycle must contain its
ingredients up front and must move material counts in the expected direction after 16 seeded physics ticks.

"""

import dataclasses
import io
from pathlib import Path

import numpy as np
import pytest
import torch
from _sandbox_presets_helpers import (
    _as_int,
    assert_shell_intact,
    check_fire_cycle,
    check_plant_cycle,
    check_powder_flow,
    check_support_collapse,
    check_water_cycle,
    run_plant_guard,
)
from _scene_assertions import assert_scene_equal

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.io import BrainObs
from evolutionary_neural_networks.scenarios.tasks.scripted_tasks import batched_params
from evolutionary_neural_networks.scenarios.world import WorldConfig, init_world, step_world
from evolutionary_neural_networks.sim_adapter.cells import Config, initial_cells
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry
from evolutionary_neural_networks.sim_adapter.generation import generate_world
from evolutionary_neural_networks.sim_adapter.step import DEFAULT_PASS_RATES, DEFAULT_PASSES, run_ticks
from evolutionary_neural_networks.tensors import as_numpy
from evolutionary_neural_networks.viewer.sandbox import presets
from evolutionary_neural_networks.viewer.sandbox.presets import (
    AGENT_KINDS,
    PRESET_NAMES,
    build_preset_scene,
    make_sandbox_agent,
)
from evolutionary_neural_networks.viewer.sandbox.scene_io import load_scene, save_scene, step_scene_ticks

pytestmark = pytest.mark.xdist_group("passes")

SEED = 42
MAX_AGENTS = 2
PHYSICS_TICKS = 16

# Presets required by name ("comm" joins via the loop below).
REQUIRED_PRESETS = (
    "empty",
    "ecosystem",
    "groves",
    "valleys",
    "washes",
    "building",
    "step_up",
    "water_cycle",
    "fire_cycle",
    "plant_cycle",
    "support_collapse",
    "powder_flow",
)

# Scripted kinds required ("genome" needs a loaded genome;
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

FAST_PASSES = {"water_cycle": "heat", "fire_cycle": "fire", "plant_cycle": "life", "powder_flow": "move"}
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
        shape = tuple(int(size) for size in as_numpy(scene.cells.material).shape)
        assert shape == (grid.size_x, grid.size_y, grid.size_z), f"{name}: cells shape"
        assert scene.preset == name, f"{name}: scene.preset"
        assert _as_int(scene.seed) == SEED, f"{name}: scene.seed"
        assert _as_int(scene.tick) == 0 and _as_int(scene.step) == 0, f"{name}: fresh counters"
        assert_shell_intact(scene.cells.material, grid, chem, f"{name}: shell after build")
        if name == "empty":
            assert int(as_numpy(scene.bodies.alive).sum()) == 0, "empty: living agents"
        path = tmp_path / f"{name}.npz"
        save_scene(path, scene, chem)
        loaded = load_scene(path, chem)
        assert_shell_intact(loaded.cells.material, grid, chem, f"{name}: shell after load")
        if name == "empty":
            assert int(as_numpy(loaded.bodies.alive).sum()) == 0, "empty: living agents after load"
        assert_scene_equal(scene, loaded, name)


def test_sandbox_only_offers_and_loads_its_supported_presets(sandbox_sim, monkeypatch):
    monkeypatch.setattr(presets, "world_presets", lambda: ("stage3", "groves", "empty"))
    assert sandbox_sim.info()["presets"] == ["empty", "groves"]
    before = sandbox_sim.status()
    for name in ("stage3", "valleys", "washes"):
        with pytest.raises(ValueError, match="unknown sandbox preset"):
            sandbox_sim.control({"action": "preset", "name": name})
    assert sandbox_sim.status()["epoch"] == before["epoch"]
    assert sandbox_sim.status()["preset"] == before["preset"]


@pytest.mark.parametrize("name", ["groves", "valleys", "washes"])
def test_sandbox_habitat_control_and_scene_reload_match_sim(name, sandbox_sim, chem):
    grid = Config(32, 16, 32)
    assert name in sandbox_sim.info()["presets"]
    sandbox_sim.control({"action": "preset", "name": name, "grid": grid.shape, "seed": SEED})
    assert sandbox_sim.status()["preset"] == name
    saved = sandbox_sim.export_scene_bytes()
    sandbox_sim.control({"action": "preset", "name": "empty", "seed": SEED + 1})
    assert sandbox_sim.status()["preset"] == "empty"
    sandbox_sim.import_scene_bytes(saved)
    assert sandbox_sim.status()["preset"] == name
    expected = generate_world(grid, chem, SEED, preset=name).cells
    for raw in (saved, sandbox_sim.export_scene_bytes()):
        scene = load_scene(io.BytesIO(raw), chem)
        assert (scene.preset, scene.seed) == (name, SEED)
        assert torch.equal(scene.cells.material, expected.material)
        assert torch.equal(scene.cells.moisture, expected.moisture)


def _stepped_fast_cycle(name: str, chem: Chemistry, ticks: int = PHYSICS_TICKS):
    """Run just the pass behind a starter cycle at the default rate."""
    scene = build_preset_scene(name, FAST_GRID_BY_PRESET[name], chem, seed=SEED, max_agents=MAX_AGENTS)
    selected = FAST_PASSES[name]
    rates = (DEFAULT_PASS_RATES[DEFAULT_PASSES.index(selected)],)
    cells = run_ticks(scene.cells, chem, scene.rng_key, 0, ticks, passes=(selected,), rates=rates)
    stepped = dataclasses.replace(scene, cells=cells, tick=ticks)
    assert _as_int(stepped.tick) > _as_int(scene.tick), f"{name}: tick did not advance"
    return scene, stepped


def test_water_cycle_scene_exhibits_expected_physics(chem: Chemistry) -> None:
    """Fast sibling: one seeded heat tick turns the 130-degree pool to steam on an 8-cubed grid.

    One tick only, because over 16 ticks the net phase counts return to unchanged: the steam cools below its
    100-degree `temp_low` while the vapor bank is heated past its 23-degree condensation point. After the first heat
    run the worst-cooled pool cell (bottom corner over soil) is near 126 degrees, above water's 100-degree
    `temp_high`.
    """
    scene, stepped = _stepped_fast_cycle("water_cycle", chem, ticks=1)
    check_water_cycle(chem, scene, stepped)


def test_fire_cycle_scene_exhibits_expected_physics(chem: Chemistry) -> None:
    """Fast sibling: the fire cycle runs within 16 seeded fire-pass ticks on an 8-cubed grid."""
    scene, stepped = _stepped_fast_cycle("fire_cycle", chem)
    check_fire_cycle(chem, scene, stepped)


def test_plant_cycle_scene_exhibits_expected_physics(chem: Chemistry) -> None:
    """Fast sibling: the plant cycle turns within 16 seeded life-pass ticks on an 8-cubed grid."""
    scene, stepped = _stepped_fast_cycle("plant_cycle", chem)
    check_plant_cycle(chem, scene, stepped)


def test_support_collapse_scene_exhibits_expected_physics(chem: Chemistry) -> None:
    """Fast sibling: the cantilever breaks on the first support tick on a 12-cubed grid.

    `support_pass` is exact in one pass, and the builder puts the beam past wood's span of 3 by design. The grid must
    stay 12 deep: at 8 cubed the clipped beam end touches the shell wall, a distance-zero ground, and nothing breaks.
    """
    scene = build_preset_scene(
        "support_collapse", _grid_for("support_collapse"), chem, seed=SEED, max_agents=MAX_AGENTS
    )
    key = scene.rng_key if scene.rng_key is not None else rng.key(SEED)
    stepped_cells = run_ticks(scene.cells, chem, key, 0, 1, passes=("support",))
    stepped = dataclasses.replace(scene, cells=stepped_cells, tick=int(scene.tick) + 1)
    assert _as_int(stepped.tick) > _as_int(scene.tick), "support_collapse: tick did not advance"
    check_support_collapse(chem, scene, stepped)


def test_powder_flow_scene_exhibits_expected_physics(chem: Chemistry) -> None:
    """Fast sibling: powder falls within one full 8-phase move cycle on an 8-cubed grid.

    Move rate is 1 and phase cycles 0..7, so 8 ticks pair every pile cell belowward once; the pile bottom (y=4) sits
    over air (y=3) above the soil top (y=2), so the centroid drops.
    """
    scene, stepped = _stepped_fast_cycle("powder_flow", chem, ticks=8)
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
        spatial=torch.as_tensor(spatial),
        scalar=torch.as_tensor(scalar),
        aim_features=torch.as_tensor(spatial[22]),
        reward_delta=torch.tensor(0.0),
        born=torch.tensor(False),
    )


def _step_world_all_kinds(chem: Chemistry, physics_ticks: int) -> None:
    grid = Config(4, 4, 4)
    cfg = WorldConfig(grid=grid, max_agents=1, physics_ticks=physics_ticks)
    cells = initial_cells(grid, chem)
    for kind in REQUIRED_AGENT_KINDS:
        brain, params = make_sandbox_agent(kind)
        state = init_world(cfg, chem, brain, rng.key(0), cells=cells)
        genomes = batched_params(params, 1)
        stepped, _metrics = step_world(state, genomes, chem, brain, cfg)
        assert _as_int(stepped.step) == 1, f"{kind}: step did not advance"
        energy = as_numpy(stepped.bodies.energy).astype(np.float32)
        assert bool(np.all(np.isfinite(energy))), f"{kind}: energy not finite"


def test_agent_registry_builds_all_kinds(chem: Chemistry) -> None:
    """Initialize and exercise every registered kind."""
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
        carry = brain.initialize_carry(rng.key(0), None)
        action, _ = brain.apply(params, carry, obs)
        assert action.logits.shape == (13,), f"{kind}: logits shape"
    with pytest.raises(ValueError, match="genome"):
        make_sandbox_agent("genome")
    with pytest.raises(ValueError):
        make_sandbox_agent("not-a-kind")


@pytest.mark.slow
def test_agent_registry_steps_all_kinds_without_physics(chem: Chemistry) -> None:
    """Every scripted kind steps a world with zero physics ticks."""
    _step_world_all_kinds(chem, physics_ticks=0)


@pytest.mark.slow
def test_agent_registry_step_world_with_physics_all_kinds(chem: Chemistry) -> None:
    """Slow sibling: every scripted kind steps `step_world` with one physics tick."""
    _step_world_all_kinds(chem, physics_ticks=1)


def test_plant_on_soil_and_fruit_on_plant_do_not_fall(chem: Chemistry) -> None:
    """Rooted plant and fruit stay put, with a fall-capable control.

    A lone fruit over air in a diagonal column is unsupported with lighter gas below, so the same ticks must drop it.
    Without that control the guard could never fail, because plants and fruit only fall when fluid lies below them.
    """
    cells = initial_cells(Config(4, 6, 4), chem)
    material = cells.material.clone()
    column = {(2, 1, 2): "soil", (2, 2, 2): "plant", (2, 3, 2): "fruit"}
    control = (1, 4, 1)
    for coord, name in column.items():
        material[coord] = chem.names.index(name)
    material[control] = chem.names.index("fruit")
    placed = cells.replace(material=torch.as_tensor(material, dtype=torch.uint8))
    key = rng.key(SEED)
    stepped = run_ticks(placed, chem, key, 0, 2, passes=("support",))
    after = as_numpy(stepped.material)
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
