"""Map benchmarks (bench/maps.py, ADR 0008 section 6): files, registration, arena starts, and the route.

Small maps are generated here (32 x 32, the food-v1 size); no terrain binary is committed.
"""

import json
import os
import types

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")

from evolutionary_neural_networks.bench import maps  # noqa: E402
from evolutionary_neural_networks.bench.arena import BENCHMARKS, Arena  # noqa: E402
from evolutionary_neural_networks.world.config import WATER_MOVE_COST, food_world_config  # noqa: E402


def _terrain(size=32):
    """A small deterministic terrain: a food block, a water block, two patch centers, no poison."""
    food = np.zeros((size, size), np.float32)
    food[3:6, 3:6] = 32.0
    water = np.zeros((size, size), bool)
    centers = [[4, 4]]
    if size > 20:
        food[20, 20] = 32.0
        water[10:13, 20:24] = True
        centers.append([20, 20])
    return {"food": food, "poison": np.zeros((size, size), np.float32), "water": water,
            "patch_centers": centers}  # fmt: skip


@pytest.fixture
def saved_map(tmp_path):
    """One saved map benchmark in a temp maps dir, registered in BENCHMARKS for the test, then removed."""
    directory = tmp_path / "maps"
    name = maps.save_benchmark("testmap", "food-v1", {"FOOD_DECAY": 0.01}, _terrain(), maps_dir=directory)
    assert maps.register_maps(BENCHMARKS, maps_dir=directory) == [name]
    yield name, directory
    BENCHMARKS.pop(name, None)


def test_save_and_load_roundtrip_hash(tmp_path) -> None:
    directory = tmp_path / "maps"
    terrain = _terrain()
    name = maps.save_benchmark("hills", "food-v1", {"FOOD_DECAY": 0.01}, terrain, maps_dir=directory)
    assert name == "map:hills-v1"
    meta = json.loads((directory / "hills-v1.json").read_text())
    assert meta["base"] == "food-v1" and meta["rules"] == {"FOOD_DECAY": 0.01}
    assert meta["terrain_hash"] == maps.terrain_hash(maps.normalize_terrain(terrain, 32, 64.0))

    overrides, loaded = maps.load_map(name, maps_dir=directory)
    assert overrides["FOOD_DECAY"] == 0.01  # the rule change over the base
    assert overrides["FOOD_PATCHES"] == 2  # from the saved centers, not the base's 0
    assert overrides["WATER_BODIES"] == 1  # water present: water rules on, no random lakes
    assert overrides["MAP_TERRAIN_HASH"] == meta["terrain_hash"]
    for key in maps.TERRAIN_KEYS:
        np.testing.assert_array_equal(loaded[key], maps.normalize_terrain(terrain, 32, 64.0)[key])

    # A tampered npz no longer matches the JSON hash.
    tampered = {k: loaded[k] for k in maps.TERRAIN_KEYS}
    tampered["food"] = loaded["food"].copy()
    tampered["food"][0, 0] = 16.0
    np.savez(directory / "hills-v1.npz", **tampered)
    with pytest.raises(ValueError, match="hash"):
        maps.load_map(name, maps_dir=directory)


def test_benchmarks_contains_map_entry_after_register(tmp_path) -> None:
    directory = tmp_path / "maps"
    name = maps.save_benchmark("meadow", "patch-v2", {}, _terrain(), maps_dir=directory)
    fresh = dict(BENCHMARKS)
    assert maps.register_maps(fresh, maps_dir=directory) == [name]
    assert name in fresh
    assert fresh[name]["MAP_SIZE"] == 32
    assert fresh[name]["FOOD_PATCH_MIN_DISTANCE"] == 10.0  # patch-v2's rule survives as the base


def test_versions_increment_and_never_overwrite(tmp_path) -> None:
    directory = tmp_path / "maps"
    first = maps.save_benchmark("hills", "food-v1", {}, _terrain(), maps_dir=directory)
    first_bytes = (directory / "hills-v1.npz").read_bytes()
    second = maps.save_benchmark("hills", "food-v1", {}, _terrain(), maps_dir=directory)
    assert (first, second) == ("map:hills-v1", "map:hills-v2")
    assert (directory / "hills-v1.npz").read_bytes() == first_bytes  # v1 untouched by the v2 save
    # A lone v3 file (either half) reserves its version too.
    (directory / "hills-v3.npz").write_bytes(b"x")
    assert maps.save_benchmark("hills", "food-v1", {}, _terrain(), maps_dir=directory) == "map:hills-v4"


def test_validation_rejects_bad_base_rules_and_names(tmp_path) -> None:
    directory = tmp_path / "maps"
    with pytest.raises(ValueError, match="unknown base"):
        maps.save_benchmark("hills", "nope-v9", {}, _terrain(), maps_dir=directory)
    with pytest.raises(ValueError, match="not allowed"):
        maps.save_benchmark("hills", "food-v1", {"MAP_SIZE": 8}, _terrain(), maps_dir=directory)
    with pytest.raises(ValueError, match="not allowed"):
        maps.save_benchmark("hills", "food-v1", {"WATER_BODIES": 3}, _terrain(), maps_dir=directory)
    with pytest.raises(ValueError, match="map name"):
        maps.save_benchmark("../hills", "food-v1", {}, _terrain(), maps_dir=directory)
    with pytest.raises(ValueError, match="32 x 32"):
        maps.save_benchmark("hills", "food-v1", {}, _terrain(16), maps_dir=directory)
    with pytest.raises((KeyError, FileNotFoundError)):
        maps.load_map("map:hills-v9", maps_dir=directory)


def test_negative_cue_gains_roundtrip_and_reject_below_minus_one(tmp_path) -> None:
    """Poison holds cue gains (energy_gain), not amounts: cue-rand colours are negative down to -1, so
    -0.5 and the -1 floor round-trip through save/load with the hash intact, while -2 and non-finite
    gains are rejected. Food stays an amount: negative or non-finite food is still rejected."""
    directory = tmp_path / "maps"
    terrain = _terrain()
    terrain["poison"] = np.zeros((32, 32), np.float32)
    terrain["poison"][3, 3] = -0.5
    terrain["poison"][20, 20] = -1.0
    normalized = maps.normalize_terrain(terrain, 32, 64.0)
    assert normalized["poison"][3, 3] == -0.5 and normalized["poison"][20, 20] == -1.0

    name = maps.save_benchmark("cuehills", "cue-rand-v1", {}, terrain, maps_dir=directory)
    _overrides, loaded = maps.load_map(name, maps_dir=directory)
    assert loaded["poison"][3, 3] == -0.5 and loaded["poison"][20, 20] == -1.0

    for bad_gain in (-2.0, np.nan, np.inf, -np.inf):
        bad = _terrain()
        bad["poison"] = np.zeros((32, 32), np.float32)
        bad["poison"][0, 0] = bad_gain
        with pytest.raises(ValueError, match="poison"):
            maps.normalize_terrain(bad, 32, 64.0)
        with pytest.raises(ValueError, match="poison"):
            maps.save_benchmark("cuehills", "cue-rand-v1", {}, bad, maps_dir=directory)

    for name_, arr in (("food", -0.5), ("food", np.nan)):
        bad = _terrain()
        bad[name_] = arr if isinstance(arr, np.ndarray) else np.full((32, 32), arr, np.float32)
        with pytest.raises(ValueError, match="food"):
            maps.normalize_terrain(bad, 32, 64.0)


def test_fast_arena_step_equals_world_step_on_map_benchmark(saved_map) -> None:
    """The test_bench.py parity pattern on a map benchmark: the fast step and World.step agree."""
    name, directory = saved_map
    config = food_world_config(num_agents=16, map_size=16)

    def run(fast: bool):
        arena = Arena(config, ("mlp",), steps=60, benchmark=name, maps_dir=directory)
        if not fast:
            arena._step_fast = None  # before the first run, so _run_one traces the World.step path
        template = arena.template(jax.random.PRNGKey(0))
        genomes = [arena.genome(n, template) for n in ("still", "greedy")]
        return arena.run(genomes, seeds=[0, 1], batch=4)

    fast, slow = run(True), run(False)
    for field in ("food", "steps_alive", "final_energy"):
        np.testing.assert_allclose(getattr(fast, field), getattr(slow, field), rtol=1e-6)
    still, _greedy = fast.food.reshape(2, 2)
    assert np.all(still == 0)


def test_two_seeds_different_agent_starts_same_terrain(saved_map) -> None:
    name, directory = saved_map
    arena = Arena(food_world_config(num_agents=16, map_size=16), ("mlp",), steps=5, benchmark=name, maps_dir=directory)
    assert arena.config["WATER_BODIES"] == 1  # saved water turned the water rules on
    one = arena.world.initialize(jax.random.PRNGKey(101))
    two = arena.world.initialize(jax.random.PRNGKey(202))
    again = arena.world.initialize(jax.random.PRNGKey(101))
    saved = maps.normalize_terrain(_terrain(), 32, 64.0)
    for ws in (one, two):
        np.testing.assert_array_equal(np.asarray(ws.terrain.energy_amt), saved["food"])
        np.testing.assert_array_equal(np.asarray(ws.terrain.move_cost >= WATER_MOVE_COST), saved["water"])
        centers = np.asarray(ws.base_terrain.bits[0, :4]).reshape(2, 2).astype(int)
        np.testing.assert_array_equal(centers, saved["patch_centers"])
        # No agent starts on saved water.
        a = ws.agent_states
        cell = int(arena.config["CELL_SIZE"])
        cx = (np.asarray(a.pos_x) // cell).astype(int) % 32
        cy = (np.asarray(a.pos_y) // cell).astype(int) % 32
        assert not saved["water"][cx, cy].any()
    # Same seed, same start; different seeds, different agent starts.
    np.testing.assert_array_equal(np.asarray(one.agent_states.pos_x), np.asarray(again.agent_states.pos_x))
    assert not (
        np.array_equal(np.asarray(one.agent_states.pos_x), np.asarray(two.agent_states.pos_x))
        and np.array_equal(np.asarray(one.agent_states.pos_y), np.asarray(two.agent_states.pos_y))
    )


def test_dashboard_route_writes_benchmark_from_run_and_payload(tmp_path) -> None:
    from evolutionary_neural_networks.dashboard import routes

    maps_dir = tmp_path / "runs" / "run1" / "maps"
    maps_dir.mkdir(parents=True)
    np.savez(maps_dir / "hills.npz", **maps.normalize_terrain(_terrain(), 32, 64.0))
    server = types.SimpleNamespace(project=tmp_path)
    found = routes.match("POST", ["api", "maps", "hills", "benchmark"])
    assert found is not None
    handler, params = found
    result = handler(
        server, params, {}, {"source_map": {"run": "run1", "map": "hills"}, "base": "food-v1", "rules": {}}
    )
    assert result == {"benchmark": "map:hills-v1", "committed": False}
    written = tmp_path / "src" / "evolutionary_neural_networks" / "bench" / "maps"
    assert (written / "hills-v1.npz").is_file() and (written / "hills-v1.json").is_file()

    payload = {k: (v.tolist() if k != "patch_centers" else v) for k, v in _terrain().items()}
    result = handler(server, {"name": "editor"}, {}, {"terrain": payload, "base": "food-v1"})
    assert result == {"benchmark": "map:editor-v1", "committed": False}
    assert (written / "editor-v1.json").is_file()

    with pytest.raises(KeyError):
        handler(server, {"name": "nope"}, {}, {"source_map": {"run": "run1", "map": "missing"}, "base": "food-v1"})
    with pytest.raises(ValueError, match="unknown base"):
        handler(server, {"name": "nope"}, {}, {"terrain": payload, "base": "nope-v9"})
    with pytest.raises(ValueError, match="not allowed"):
        handler(server, {"name": "nope"}, {}, {"terrain": payload, "base": "food-v1", "rules": {"MAP_SIZE": 8}})
    with pytest.raises(ValueError, match="map name"):
        handler(server, {"name": "../hills"}, {}, {"terrain": payload, "base": "food-v1"})
    with pytest.raises(ValueError, match="source_map"):
        handler(server, {"name": "nope"}, {}, {"base": "food-v1"})
