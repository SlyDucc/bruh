"""Metrics, reference brains, snapshots, and the food-v1 arena, on CPU with tiny worlds. Needs JaxLife."""

import json
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")

from evolutionary_neural_networks import metrics, snapshot  # noqa: E402
from evolutionary_neural_networks.brains.reference import food_grid  # noqa: E402
from evolutionary_neural_networks.world.config import food_world_config  # noqa: E402
from evolutionary_neural_networks.world.setup import build_world  # noqa: E402


def _config():
    return food_world_config(num_agents=16, map_size=16, seed=0)


@pytest.fixture(scope="module")
def world_and_state():
    world = build_world(_config(), food=True, shares={"mlp": 0.5, "greedy": 0.5})
    return world, world.initialize(jax.random.PRNGKey(0))


def test_step_metrics_match_world(world_and_state) -> None:
    world, ws = world_and_state
    names = ("mlp", "greedy")
    keys = metrics.metric_keys(names)
    nxt, m = world.step(ws, None)
    vals = dict(zip(keys, np.asarray(metrics.step_metrics(ws, nxt, m, len(names))), strict=True))
    assert vals["food_eaten"] == pytest.approx(float(np.asarray(m["eat_gain"]).sum()), rel=1e-5)
    assert vals["count_mlp"] + vals["count_greedy"] == int(np.asarray(nxt.agent_states.alive).sum())
    assert vals["deaths"] == int(np.asarray(m["died"]).sum())


def test_food_grid_matches_jaxlife_observation(world_and_state) -> None:
    """Put food at a known offset from agent 0 and check that food_grid finds it at [dy, dx]."""
    world, ws = world_and_state
    c = world.agent.config
    a = jax.tree.map(lambda x: x[0], ws.agent_states)
    cx, cy = int(a.pos_x // c["CELL_SIZE"]), int(a.pos_y // c["CELL_SIZE"])
    dx, dy = 2, -3
    energy = jnp.zeros_like(ws.terrain.energy_amt).at[(cx + dx) % 16, (cy + dy) % 16].set(5.0)
    ws2 = ws.replace(terrain=ws.terrain.replace(energy_amt=energy))
    obs, _ = world.agent.collect_obs(a, 0, ws2)
    grid = np.asarray(food_grid(obs, c))
    r = c["TERRAIN_VIEW_RANGE"]
    assert grid[r + dy, r + dx] == 5.0 and grid.sum() == 5.0


def test_snapshot_round_trip(tmp_path, world_and_state) -> None:
    world, ws = world_and_state
    path = snapshot.save(
        tmp_path / "s.pkl", _config(), ("mlp", "greedy"), ws, {"step": 0}, shares={"mlp": 1.0, "greedy": 1.0}
    )
    data = snapshot.load(path)
    assert data["brain_types"] == ["mlp", "greedy"] and data["meta"] == {"step": 0}
    assert data["shares"] == {"mlp": 1.0, "greedy": 1.0}
    np.testing.assert_array_equal(data["world_state"].agent_states.energy, np.asarray(ws.agent_states.energy))


def test_arena_reference_brains() -> None:
    from evolutionary_neural_networks.bench.arena import Arena

    arena = Arena(food_world_config(num_agents=16, map_size=16), ("mlp",), steps=100)
    template = arena.template(jax.random.PRNGKey(0))
    genomes = [arena.genome(name, template) for name in ("still", "greedy", "greedy")]
    res = arena.run(genomes, seeds=[0, 1], batch=4)
    still, greedy_a, greedy_b = res.food.reshape(3, 2)
    assert np.all(still == 0)  # never eats
    assert np.all(greedy_a > 0)  # finds food
    np.testing.assert_array_equal(greedy_a, greedy_b)  # same genome, same seeds -> same result
    assert np.all(res.steps_alive <= 100)


def test_arena_fast_path_gives_the_same_results(monkeypatch) -> None:
    """ACT_SLOTS and NO_BIRTHS (JaxLife patch 0004) skip work for the empty slots; the food must not change."""
    from evolutionary_neural_networks.bench import arena as arena_module

    def run(fast: bool):
        config = food_world_config(num_agents=16, map_size=16)
        if not fast:
            original = arena_module.arena_config
            monkeypatch.setattr(
                arena_module, "arena_config", lambda c, b: {**original(c, b), "ACT_SLOTS": 0, "NO_BIRTHS": False}
            )
        arena = arena_module.Arena(config, ("mlp",), steps=60)
        monkeypatch.undo()
        template = arena.template(jax.random.PRNGKey(0))
        genomes = [arena.genome(name, template) for name in ("mlp", "greedy", "random")]
        return arena.run(genomes, seeds=[0, 1], batch=6)

    fast, slow = run(True), run(False)
    for field in ("food", "steps_alive", "final_energy"):
        np.testing.assert_allclose(getattr(fast, field), getattr(slow, field), rtol=1e-6)
    assert fast.food.sum() > 0


def test_patch_arena_moves_its_patches() -> None:
    from evolutionary_neural_networks.bench.arena import BENCHMARKS, Arena, arena_config

    config = food_world_config(num_agents=16, map_size=16)
    assert arena_config(config)["FOOD_PATCHES"] == 0  # food-v1 never takes patches from the source world
    with pytest.raises(ValueError, match="unknown benchmark"):
        arena_config(config, "nope")
    arena = Arena(config, ("mlp",), steps=60, benchmark="patch-v1")
    assert {k: arena.config[k] for k in BENCHMARKS["patch-v1"]} == BENCHMARKS["patch-v1"]
    assert arena.config["FOOD_PATCH_MIN_DISTANCE"] == 0.0  # a source world's minimum distance does not leak in
    assert Arena(config, ("mlp",), steps=10, benchmark="patch-v2").config["FOOD_PATCH_MIN_DISTANCE"] == 10.0
    template = arena.template(jax.random.PRNGKey(0))
    res = arena.run([arena.genome(n, template) for n in ("still", "greedy")], seeds=[0, 1], batch=4)
    still, greedy = res.food.reshape(2, 2)
    assert np.all(still == 0) and greedy.sum() > 0
    water = Arena(config, ("mlp",), steps=30, benchmark="water-v1")
    assert water.config["WATER_BODIES"] == 3 and arena_config(water.config)["WATER_BODIES"] == 0
    assert water.run([water.genome("greedy", template)], seeds=[0], batch=2).food.shape == (1,)


def test_cue_flip_and_forager_scoring() -> None:
    """cue-v1 and flip-v1 beat blind greedy with `forager`; food_share and food_spawned work cleanly."""
    from evolutionary_neural_networks.bench.arena import Arena, arena_config, food_spawned
    from evolutionary_neural_networks.bench.score import Scorer

    config = food_world_config(num_agents=16, map_size=16)
    f_cfg = arena_config(config, "food-v1")
    c_cfg = arena_config(config, "cue-v1")
    assert food_spawned(f_cfg, 400) == (64 + 400) * 32.0
    assert food_spawned(c_cfg, 400) == 0.5 * (128 + 800) * 32.0  # poison excluded

    for bench in ("cue-v1", "flip-v1"):
        ar = Arena(config, ("hebbian",), steps=80, benchmark=bench)
        assert "forager" in ar.names
        assert not arena_config(ar.config, "food-v1")["FOOD_CUES"]
        assert not arena_config(ar.config, "food-v1")["MOTOR_FLIP"]
        tpl = ar.template(jax.random.PRNGKey(0))
        res = ar.run([ar.genome(n, tpl) for n in ("greedy", "forager")], seeds=[0, 1, 2, 3], batch=8)
        greedy, forager = res.food.reshape(2, 4).mean(axis=1)
        assert forager > greedy and forager > 10.0

    scored = Scorer(config, ("mlp",), seeds=2, steps=20, agents_per_type=1, batch=8, benchmark="cue-v1").score()
    assert scored["skill_deprecated"] is True and scored["food_spawned"] == food_spawned(c_cfg, 20)
    assert "forager" in scored["groups"] and "food_share" in scored["groups"]["forager"]
    assert 0.0 <= scored["groups"]["forager"]["food_share"]["mean"] <= 1.0


def test_64_arenas_scale_the_32_arenas() -> None:
    from evolutionary_neural_networks.bench.arena import BENCHMARKS

    for small, big in (("food-v1", "food-64"), ("patch-v2", "patch-64"), ("water-v2", "water-64"),
                       ("cue-v1", "cue-64"), ("flip-v1", "flip-64")):  # fmt: skip
        s, b = BENCHMARKS[small], BENCHMARKS[big]
        assert b["MAP_SIZE"] == 64 and s["MAP_SIZE"] == 32
        for key in ("FOOD_INITIAL_CELLS", "FOOD_SPAWN_PER_STEP", "FOOD_PATCHES", "WATER_BODIES"):
            assert b[key] == 4 * s.get(key, 0)  # the same density on 4 times the area
        assert {k: b[k] for k in ("FOOD_AMOUNT", "FOOD_DECAY")} == {k: s[k] for k in ("FOOD_AMOUNT", "FOOD_DECAY")}
        assert "FOOD_CUES" in b and "MOTOR_FLIP" in b and "FOOD_PATCH_MIN_DISTANCE" in b  # nothing from the source


def test_mild_cue_arenas_differ_from_cue_v1_only_in_the_poison() -> None:
    from evolutionary_neural_networks.bench.arena import BENCHMARKS

    mild, full = BENCHMARKS["cue-mild-v1"], BENCHMARKS["cue-v1"]
    assert mild["FOOD_POISON_RATIO"] == 0.25 and full["FOOD_POISON_RATIO"] == 1.0
    assert {k: v for k, v in mild.items() if k != "FOOD_POISON_RATIO"} == {
        k: v for k, v in full.items() if k != "FOOD_POISON_RATIO"
    }
    assert BENCHMARKS["cue-mild-64"]["MAP_SIZE"] == 64 and BENCHMARKS["cue-mild-64"]["FOOD_POISON_RATIO"] == 0.25


def test_genome_file_round_trip(tmp_path) -> None:
    rows = {"params": {"mlp": {"w": np.arange(6.0).reshape(3, 2)}}, "type": np.array([0, 1, 0], np.int32)}
    agents = [{"slot": s, "type": "mlp", "food": 1.0} for s in (4, 9, 2)]
    path = snapshot.save_genomes(tmp_path / "g.npz", _config(), ["mlp", "greedy"], rows, agents, meta={"step": 5})
    g = snapshot.load_genomes(path)
    assert g["brain_types"] == ["mlp", "greedy"] and g["agents"] == agents and g["meta"] == {"step": 5}
    assert g["config"]["FOOD_AMOUNT"] == 32.0
    np.testing.assert_array_equal(g["genome_params"]["params"]["mlp"]["w"], rows["params"]["mlp"]["w"])
    np.testing.assert_array_equal(g["genome_params"]["type"], rows["type"])
    with pytest.raises(ValueError, match="rows"):
        snapshot.save_genomes(tmp_path / "bad.npz", _config(), ["mlp"], rows, agents[:2])


def test_bench_saves_best_genomes_that_score_the_same(tmp_path, world_and_state) -> None:
    """--save-genomes keeps the agents with the most food, and their genomes score the same when loaded."""
    from evolutionary_neural_networks.bench.__main__ import main
    from evolutionary_neural_networks.bench.arena import Arena

    world, ws = world_and_state
    snap = snapshot.save(tmp_path / "s.pkl", _config(), ["mlp", "greedy"], ws, {"step": 0}, {"mlp": 1, "greedy": 1})
    out = tmp_path / "b" / "results.json"
    argv = ["--snapshot", str(snap), "--seeds", "2", "--steps", "30", "--agents-per-type", "3", "--batch", "8"]
    assert main([*argv, "--save-genomes", "2", "--out", str(out)]) == 0

    scored = json.loads(out.read_text())["per_agent"]
    g = snapshot.load_genomes(out.parent / "genomes.npz")
    best = sorted(scored, key=lambda a: a["food"], reverse=True)[:2]
    assert g["agents"] == best and g["meta"]["step"] == 0
    types = np.asarray(ws.agent_states.genome_params["type"])
    np.testing.assert_array_equal(g["genome_params"]["type"], types[[a["slot"] for a in best]])

    arena = Arena(g["config"], tuple(g["brain_types"]), steps=30)
    template = arena.template(jax.random.PRNGKey(0))
    genomes = [
        arena.genome(a["type"], template, jax.tree.map(lambda x, k=k: x[k], g["genome_params"]["params"]))
        for k, a in enumerate(g["agents"])
    ]
    food = arena.run(genomes, seeds=[0, 1], batch=8).food.reshape(2, 2).mean(axis=1)
    np.testing.assert_allclose(food, [a["food"] for a in best], rtol=1e-6)


def test_bench_save_genomes_needs_snapshot() -> None:
    from evolutionary_neural_networks.bench.__main__ import main

    assert main(["--save-genomes", "3"]) == 2


def test_recruit_benchmarks() -> None:
    """recruit-v1 has 1 patch, near-blind peers, a scout, and hearing across the map; the variants change 1 key."""
    from evolutionary_neural_networks.bench.arena import BENCHMARKS

    b = BENCHMARKS["recruit-v1"]
    assert b["FOOD_PATCHES"] == 1 and b["VISION_RANGE"] == 1 and b["SCOUT_VISION_RANGE"] == 4
    assert b["HEAR_RANGE"] > b["MAP_SIZE"] / 2 * 2**0.5 and b.get("PREDATORS", 0) == 0
    assert BENCHMARKS["recruit-v1-near"] == {**b, "HEAR_RANGE": 10.0}
    assert BENCHMARKS["recruit-v1-ctrl"] == {**b, "ARENA_NUM_ALIVE": 1}


def test_cue_rand_benchmarks_and_forager_adapts() -> None:
    """cue-rand-v1/64 use random colours with mild poison and no mid-life swap; forager beats greedy from obs alone."""
    from evolutionary_neural_networks.bench.arena import BENCHMARKS, Arena, food_spawned

    for name, size in (("cue-rand-v1", 32), ("cue-rand-64", 64)):
        b = BENCHMARKS[name]
        assert b["MAP_SIZE"] == size and b["FOOD_CUES"] and b["FOOD_CUE_RANDOM"]
        assert b["FOOD_POISON_RATIO"] == 0.25 and b["FOOD_CUE_FLIP_EVERY"] == 0.0
    assert food_spawned(BENCHMARKS["cue-rand-v1"], 400) == 14848.0
    assert food_spawned(BENCHMARKS["cue-rand-64"], 400) == 59392.0

    arena = Arena(food_world_config(num_agents=16, map_size=32), ("hebbian",), steps=150, benchmark="cue-rand-v1")
    tpl = arena.template(jax.random.PRNGKey(0))
    gs = [arena.genome(n, tpl) for n in ("greedy", "forager")]
    food = arena.run(gs, seeds=[0, 1, 2, 3], batch=8).food.reshape(2, 4).mean(axis=1)
    assert food[1] > food[0] * 1.5  # forager discovers the edible colour from obs alone and beats greedy


def test_winnable_patch_and_water_v3_arenas() -> None:
    """patch-v3, water-v3, patch-64-v2, water-64-v2 keep old v1/v2 untouched and make every seed winnable."""
    from evolutionary_neural_networks.bench.arena import BENCHMARKS, Arena, arena_config

    cfg = food_world_config(num_agents=16, map_size=32)
    for name, base, size in (
        ("patch-v3", "patch-v2", 32),
        ("water-v3", "water-v2", 32),
        ("patch-64-v2", "patch-64", 64),
        ("water-64-v2", "water-64", 64),
    ):
        b = BENCHMARKS[name]
        assert b["MAP_SIZE"] == size and b["START_NEAR_FOOD"] == 3
        assert BENCHMARKS[base].get("START_NEAR_FOOD", 0) == 0
        assert arena_config({**cfg, "START_NEAR_FOOD": 3}, base)["START_NEAR_FOOD"] == 0

    for name in ("patch-v3", "water-v3"):
        arena = Arena(cfg, ("hebbian",), steps=120, benchmark=name)
        tpl = arena.template(jax.random.PRNGKey(0))
        res = arena.run([arena.genome(n, tpl) for n in ("still", "forager")], seeds=[0, 1, 2, 3], batch=8)
        still_f, forager_f = res.food.reshape(2, 4)
        _, forager_alive = res.steps_alive.reshape(2, 4)
        assert np.all(still_f == 0.0)
        assert np.all(forager_f > 0.0) and np.all(forager_alive > 100)
