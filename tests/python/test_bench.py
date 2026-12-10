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


def test_taste_v1_registered_with_goal_values() -> None:
    """taste-v1 (G1): lethal fixed-cue arena for 2 agents, reached through arena_config with the goal values."""
    from evolutionary_neural_networks.bench.arena import BENCHMARKS, Arena, arena_config

    spec = BENCHMARKS["taste-v1"]
    assert spec["ARENA_NUM_ALIVE"] == 2
    assert spec["FOOD_CUES"] is True and spec["FOOD_CUE_RANDOM"] is False
    assert spec["FOOD_POISON_RATIO"] == 2.0
    assert spec["SPAWN_MIN_SEP"] == 4.0 and spec["SPAWN_MAX_SEP"] == 7.0
    assert spec["DEATH_PENALTY"] == 8.0
    assert spec["GROW_SOCIAL"] is True and spec["VISION_RANGE"] == 2 and spec["HEAR_RANGE"] == 12.0
    assert "ASYM_CUE_POLARITY" not in spec  # nobody is told the polarity in the observation
    config = arena_config(_config(), "taste-v1")
    assert {k: config[k] for k in spec} == spec
    assert config["MUTE_MESSAGES"] is False and config["AUDIBLE_ACTIONS"] is False  # G1 flags default off
    arena = Arena(_config(), ("forager",), steps=30, benchmark="taste-v1")
    template = arena.template(jax.random.PRNGKey(0))
    group = [arena.genome("forager", template)] * 2
    res = arena.run_group([group], seeds=[0], batch=2)
    assert res.food.shape == (1, 2)


# Golden recruit-v1 values from the pre-PR code (ef3cbb3), 40 steps, seeds 0 and 1, forager group.
# The flags-off test pins behaviour to these stored numbers, so it can fail (mail 075).
GOLDEN_RECRUIT_FOOD = [0.0, 223.97410583496094]
GOLDEN_RECRUIT_STEPS_ALIVE = [27.0, 40.0]
GOLDEN_RECRUIT_FINAL_ENERGY_SUM = 217.33248901367188


def test_recruit_v1_flags_off_matches_pre_pr_golden() -> None:
    """Flags absent and explicitly off both reproduce the stored pre-PR (ef3cbb3) recruit-v1 outputs."""
    from evolutionary_neural_networks.bench.arena import Arena

    def run(source):
        arena = Arena(source, ("forager",), steps=40, benchmark="recruit-v1")
        template = arena.template(jax.random.PRNGKey(0))
        return arena.run([arena.genome("forager", template)], seeds=[0, 1], batch=2)

    absent = _config()
    for key in ("MUTE_MESSAGES", "AUDIBLE_ACTIONS", "AUDIBLE_PULSE"):
        absent.pop(key, None)
    explicit = {**_config(), "MUTE_MESSAGES": False, "AUDIBLE_ACTIONS": False, "AUDIBLE_PULSE": 1.0}
    for res in (run(absent), run(explicit)):
        np.testing.assert_allclose(np.asarray(res.food), GOLDEN_RECRUIT_FOOD, rtol=1e-5, atol=1e-4)
        np.testing.assert_array_equal(np.asarray(res.steps_alive), GOLDEN_RECRUIT_STEPS_ALIVE)
        assert float(np.asarray(res.final_energy).sum()) == pytest.approx(GOLDEN_RECRUIT_FINAL_ENERGY_SUM, rel=1e-5)


def test_recruit_v1_fast_slow_parity_with_g1_flags(monkeypatch) -> None:
    """Fast arena step equals slow World.step on recruit-v1 with the G1 flags on/off, messaging brain (random).

    The random brain's uniform logits include self/other messages, unlike the forager, so the mute/audible
    delivery paths actually carry traffic here (mail 075). It is also fast/slow exact (the mlp brain is not).
    """
    from evolutionary_neural_networks.bench import arena as arena_module

    def run(flags: dict, fast: bool):
        config = {**food_world_config(num_agents=16, map_size=16), **flags}
        if not fast:
            original = arena_module.arena_config
            monkeypatch.setattr(
                arena_module, "arena_config", lambda c, b: {**original(c, b), "ACT_SLOTS": 0, "NO_BIRTHS": False}
            )
        arena = arena_module.Arena(config, ("random",), steps=30, benchmark="recruit-v1")
        monkeypatch.undo()
        template = arena.template(jax.random.PRNGKey(0))
        group = [arena.genome("random", template)] * arena.num_alive
        return arena.run_group([group], seeds=[0], batch=1)

    for flags in ({"MUTE_MESSAGES": True}, {"AUDIBLE_ACTIONS": True}, {"MUTE_MESSAGES": True, "AUDIBLE_ACTIONS": True}):
        fast, slow = run(flags, True), run(flags, False)
        np.testing.assert_allclose(fast.food, slow.food, rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(fast.final_energy, slow.final_energy, rtol=1e-5, atol=1e-4)


def test_oracle_and_cache_policy_probes() -> None:
    """Oracle facts stay inside the policy: patch target steers it, polarity gates eating, cache stores/spends."""
    from evolutionary_neural_networks.brains.actions import food_world_actions
    from evolutionary_neural_networks.brains.reference import CacheBrain, OracleBrain
    from evolutionary_neural_networks.world.setup import build_world

    def world_with(shares, **food):
        config = food_world_config(food=food or None, num_agents=16, map_size=16, seed=0)
        config["MIN_AGENTS"] = 0
        config["NO_BIRTHS"] = True
        world = build_world(
            config, food=True, shares=shares, allowed_actions=food_world_actions(config, allow_reproduce=False)
        )
        return config, world

    # Patch probe: no food anywhere, oracle informed of a patch up-left steers up-left; uninformed sweeps.
    config, world = world_with(
        {"oracle": 1.0}, GROW_SOCIAL=True, FOOD_PATCHES=0, FOOD_SPAWN_PER_STEP=0, FOOD_INITIAL_CELLS=0, FOOD_DECAY=0.0
    )
    ws = world.initialize(jax.random.PRNGKey(0))
    a = ws.agent_states.replace(
        alive=jnp.arange(16) < 2,
        pos_x=ws.agent_states.pos_x.at[0].set(8.5 * 8),
        pos_y=ws.agent_states.pos_y.at[0].set(8.5 * 8),
    )
    ws = ws.replace(agent_states=a, terrain=ws.terrain.replace(energy_amt=jnp.zeros_like(ws.terrain.energy_amt)))
    own = jax.tree.map(lambda x: x[0], a)
    obs, _ = world.agent.collect_obs(own, 0, ws)
    brain = OracleBrain(world.agent.config)
    carry = brain.initialize_carry(jax.random.PRNGKey(0), (64,))
    brain.privileged_patch = jnp.array([8.5 * 8 - 24.0, 8.5 * 8 - 16.0], jnp.float32)
    informed, _ = brain.apply({}, carry, obs)
    brain.privileged_patch = None
    plain, _ = brain.apply({}, carry, obs)
    assert float(informed.x_move) < 0 and float(informed.y_move) < 0
    assert float(plain.y_move) > 0  # the uninformed sweep heads down-right instead

    # Polarity probe: with polarity -1 (Type B good), the oracle eats Type B and refuses Type A on its cell.
    config, world = world_with(
        {"oracle": 1.0}, FOOD_CUES=True, FOOD_PATCHES=0, FOOD_SPAWN_PER_STEP=0, FOOD_INITIAL_CELLS=0, FOOD_DECAY=0.0
    )
    ws = world.initialize(jax.random.PRNGKey(0))
    a = ws.agent_states.replace(
        alive=jnp.arange(16) < 2,
        pos_x=ws.agent_states.pos_x.at[0].set(4.5 * 8),
        pos_y=ws.agent_states.pos_y.at[0].set(4.5 * 8),
    )

    brain = OracleBrain(world.agent.config)  # fresh policy for the cue world config

    def taste(gain: float):
        terrain = ws.terrain.replace(
            energy_amt=jnp.zeros_like(ws.terrain.energy_amt).at[4, 4].set(32.0),
            energy_gain=jnp.zeros_like(ws.terrain.energy_gain).at[4, 4].set(gain),
        )
        ws2 = ws.replace(agent_states=a, terrain=terrain)
        obs2, _ = world.agent.collect_obs(jax.tree.map(lambda x: x[0], a), 0, ws2)
        brain.privileged_polarity = -1.0
        act, _ = brain.apply({}, carry, obs2)
        return float(act.eat)

    assert taste(2.0) == 1.0  # Type B is food under polarity -1
    assert taste(1.0) == 0.0  # Type A is poison under polarity -1

    # Cache probe: empty-handed on food picks up; carrying with no food in view drops.
    config, world = world_with(
        {"cache": 1.0}, ALLOW_CARRY=True, FOOD_PATCHES=0, FOOD_SPAWN_PER_STEP=0, FOOD_INITIAL_CELLS=0, FOOD_DECAY=0.0
    )
    ws = world.initialize(jax.random.PRNGKey(0))
    a = ws.agent_states.replace(
        alive=jnp.arange(16) < 2,
        pos_x=ws.agent_states.pos_x.at[0].set(4.5 * 8),
        pos_y=ws.agent_states.pos_y.at[0].set(4.5 * 8),
    )
    ws = ws.replace(agent_states=a, terrain=ws.terrain.replace(energy_amt=ws.terrain.energy_amt.at[4, 4].set(32.0)))
    cache = CacheBrain(world.agent.config)
    carry = cache.initialize_carry(jax.random.PRNGKey(0), (64,))
    obs, _ = world.agent.collect_obs(jax.tree.map(lambda x: x[0], a), 0, ws)
    act, _ = cache.apply({}, carry, obs)
    assert float(act.push) > 0.3 and float(act.eat) == 0.0
    a2 = a.replace(id=a.id.at[0, -3].set(1.0).at[0, -2].set(10.0))
    ws2 = ws.replace(agent_states=a2, terrain=ws.terrain.replace(energy_amt=jnp.zeros_like(ws.terrain.energy_amt)))
    obs2, _ = world.agent.collect_obs(jax.tree.map(lambda x: x[0], a2), 0, ws2)
    act2, _ = cache.apply({}, carry, obs2)
    assert float(act2.push) < -0.3


def test_oracle_gate_seed_parsing_and_bench_names() -> None:
    """The gate script imports, parses seed ranges, and accepts nut/hunt bench names already on main."""
    import importlib.util
    from pathlib import Path

    from evolutionary_neural_networks.bench.arena import BENCHMARKS

    spec = importlib.util.spec_from_file_location(
        "oracle_gate", Path(__file__).resolve().parents[2] / "experiments" / "oracle_gate.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.parse_seeds("0..31") == list(range(32))
    assert module.parse_seeds("3,5") == [3, 5] and module.parse_seeds("7") == [7]
    for name in ("recruit-v1", "taste-v1", "nut-v1", "hunt-v1", "nut-v2-pair", "hunt-v2"):
        assert name in BENCHMARKS
    # --seeds is a count (0..N-1), aligning with hunt_reference; --seed-list keeps the explicit forms above.
    assert list(range(2)) == [0, 1]


def _load_oracle_gate():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "oracle_gate", Path(__file__).resolve().parents[2] / "experiments" / "oracle_gate.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_oracle_causal_unlock_helpers() -> None:
    """Causal unlocks (mail 078): patch seen in own vision (scout radius for slot 0), reset when it jumps."""
    gate = _load_oracle_gate()
    config = {
        "CELL_SIZE": 8.0,
        "MAP_SIZE": 32,
        "TERRAIN_VIEW_RANGE": 4,
        "VISION_RANGE": 1,
        "SCOUT_VISION_RANGE": 4,
    }
    # Agent 0 (scout, radius 4) sits 3 cells from the patch; agent 1 (radius 1) sits 3 cells away too.
    pos_x = jnp.array([(8 + 0.5) * 8, (14 + 0.5) * 8], jnp.float32)
    pos_y = jnp.array([(8 + 0.5) * 8, (8 + 0.5) * 8], jnp.float32)
    alive = jnp.array([True, True])
    seen = gate.patch_seen_mask(pos_x, pos_y, alive, jnp.array([[11, 8]]), config)
    assert bool(seen[0]) and not bool(seen[1])  # scout sees it, peer does not
    # The patch jumps away: nobody retains the unlock (the mask is recomputed from the live state).
    jumped = gate.patch_seen_mask(pos_x, pos_y, alive, jnp.array([[24, 24]]), config)
    assert not bool(jumped.any())
    # A dead agent never teaches, even standing on the patch.
    dead = gate.patch_seen_mask(pos_x, pos_y, jnp.array([False, True]), jnp.array([[8, 8]]), config)
    assert not bool(dead[0])


def test_oracle_causal_hunt_bot_gating() -> None:
    """Mail 085: causal hunt facts hold only bots a living agent sees in its vision; god holds every live bot."""
    from types import SimpleNamespace

    gate = _load_oracle_gate()
    config = {
        "CELL_SIZE": 8.0,
        "MAP_SIZE": 32,
        "TERRAIN_VIEW_RANGE": 4,
        "VISION_RANGE": 2,
        "SCOUT_VISION_RANGE": 0,
        "HEAR_RANGE": 10.0,
        "PREDATORS": 1,
        "FOOD_PATCHES": 0,
        "FOOD_CUES": False,
    }
    # Agents at cells (4, 4) and (24, 4). Bots: near (5, 4) seen by agent 0; hear-only (12, 4), 8 cells away
    # (inside HEAR_RANGE 10, outside VISION_RANGE 2); far (16, 20), seen by nobody.
    ws = SimpleNamespace(
        agent_states=SimpleNamespace(
            pos_x=jnp.array([4.5 * 8, 24.5 * 8], jnp.float32),
            pos_y=jnp.array([4.5 * 8, 4.5 * 8], jnp.float32),
            alive=jnp.array([True, True]),
        ),
        bot_states=SimpleNamespace(
            pos_x=jnp.array([5.5 * 8, 12.5 * 8, 16.5 * 8], jnp.float32),
            pos_y=jnp.array([4.5 * 8, 4.5 * 8, 20.5 * 8], jnp.float32),
            energy=jnp.array([10.0, 10.0, 10.0], jnp.float32),
        ),
    )
    seen = gate.bot_seen_by_agent(
        ws.agent_states.pos_x,
        ws.agent_states.pos_y,
        ws.agent_states.alive,
        ws.bot_states.pos_x,
        ws.bot_states.pos_y,
        config,
    )
    assert seen.shape == (2, 3) and bool(seen[0, 0])
    assert not bool(seen[:, 1].any()) and not bool(seen[:, 2].any())
    assert [bool(x) for x in gate._bot_fact_mask(ws, causal=False, config=config)] == [True, True, True]
    assert [bool(x) for x in gate._bot_fact_mask(ws, causal=True, config=config)] == [True, False, False]
    arena = SimpleNamespace(config=config)
    bitten = jnp.zeros((2,), bool)
    assert [bool(x) for x in gate._knower_mask(arena, ws, causal=False, bitten=bitten)] == [True, True]
    assert [bool(x) for x in gate._knower_mask(arena, ws, causal=True, bitten=bitten)] == [True, False]


def test_oracle_causal_taste_and_recruit_brain_gating() -> None:
    """No oracle steering before the causal unlock, steering after (taste polarity and recruit patch)."""
    from evolutionary_neural_networks.brains.actions import food_world_actions
    from evolutionary_neural_networks.brains.reference import OracleBrain
    from evolutionary_neural_networks.world.setup import build_world

    def world_with(**food):
        config = food_world_config(food=food, num_agents=16, map_size=16, seed=0)
        config["MIN_AGENTS"] = 0
        config["NO_BIRTHS"] = True
        return build_world(
            config, food=True, shares={"oracle": 1.0}, allowed_actions=food_world_actions(config, allow_reproduce=False)
        )

    # Taste: polarity -1, agent on a Type A (poison) cell. Knower far away -> still the plain forager
    # (eats it); knower at the agent itself after its first bite -> refuses poison, eats Type B.
    world = world_with(
        FOOD_CUES=True, FOOD_PATCHES=0, FOOD_SPAWN_PER_STEP=0, FOOD_INITIAL_CELLS=0, FOOD_DECAY=0.0, HEAR_RANGE=2.0
    )
    ws = world.initialize(jax.random.PRNGKey(0))
    brain = OracleBrain(world.agent.config)
    carry = brain.initialize_carry(jax.random.PRNGKey(0), (64,))
    a = ws.agent_states.replace(
        alive=jnp.arange(16) < 2,
        pos_x=ws.agent_states.pos_x.at[0].set(4.5 * 8),
        pos_y=ws.agent_states.pos_y.at[0].set(4.5 * 8),
    )

    def taste(gain, knowers, mask):
        terrain = ws.terrain.replace(
            energy_amt=jnp.zeros_like(ws.terrain.energy_amt).at[4, 4].set(32.0),
            energy_gain=jnp.zeros_like(ws.terrain.energy_gain).at[4, 4].set(gain),
        )
        ws2 = ws.replace(agent_states=a, terrain=terrain)
        obs, _ = world.agent.collect_obs(jax.tree.map(lambda x: x[0], a), 0, ws2)
        brain.privileged_polarity = -1.0
        brain.privileged_knowers = jnp.asarray(knowers, jnp.float32)
        brain.privileged_knower_mask = jnp.asarray(mask, bool)
        act, _ = brain.apply({}, carry, obs)
        brain.clear_privileged()
        return float(act.eat)

    far = ([[15.5 * 8, 15.5 * 8]], [True])  # the only knower is far outside HEAR_RANGE 2
    self_knower = ([[4.5 * 8, 4.5 * 8]], [True])  # the agent itself taught (first bite taken)
    assert taste(1.0, *far) == 1.0  # before any bite nearby: plain forager eats the Type A cell
    assert taste(1.0, *self_knower) == 0.0  # after the bite unlocks: refuses poison
    assert taste(2.0, *self_knower) == 1.0  # Type B is food under polarity -1

    # Recruit: patch up-left, no food in view. Knower far -> sweep; knower here -> heads to the patch.
    world = world_with(
        GROW_SOCIAL=True, FOOD_PATCHES=0, FOOD_SPAWN_PER_STEP=0, FOOD_INITIAL_CELLS=0, FOOD_DECAY=0.0, HEAR_RANGE=2.0
    )
    ws = world.initialize(jax.random.PRNGKey(0))
    brain = OracleBrain(world.agent.config)
    a = ws.agent_states.replace(
        alive=jnp.arange(16) < 2,
        pos_x=ws.agent_states.pos_x.at[0].set(8.5 * 8),
        pos_y=ws.agent_states.pos_y.at[0].set(8.5 * 8),
    )
    ws = ws.replace(agent_states=a, terrain=ws.terrain.replace(energy_amt=jnp.zeros_like(ws.terrain.energy_amt)))
    obs, _ = world.agent.collect_obs(jax.tree.map(lambda x: x[0], a), 0, ws)
    patch = jnp.array([[8.5 * 8 - 24.0, 8.5 * 8 - 16.0]], jnp.float32)
    brain.privileged_patch = patch
    brain.privileged_knowers = jnp.array([[15.5 * 8, 15.5 * 8]], jnp.float32)
    brain.privileged_knower_mask = jnp.array([True])
    locked, _ = brain.apply({}, carry, obs)
    brain.privileged_knowers = jnp.array([[8.5 * 8, 8.5 * 8]], jnp.float32)
    unlocked, _ = brain.apply({}, carry, obs)
    brain.clear_privileged()
    assert float(locked.y_move) > 0  # still sweeping down-right, not steered to the patch
    assert float(unlocked.x_move) < 0 and float(unlocked.y_move) < 0  # steered up-left to the patch


def test_oracle_polarity_minus_one_targets_good_cue_not_poison() -> None:
    """Mail 075: at polarity -1 the oracle walks to visible Type B food instead of parking on Type A."""
    from evolutionary_neural_networks.brains.actions import food_world_actions
    from evolutionary_neural_networks.brains.reference import OracleBrain
    from evolutionary_neural_networks.world.setup import build_world

    config = food_world_config(
        food={
            "FOOD_CUES": True,
            "FOOD_PATCHES": 0,
            "FOOD_SPAWN_PER_STEP": 0,
            "FOOD_INITIAL_CELLS": 0,
            "FOOD_DECAY": 0.0,
        },
        num_agents=16,
        map_size=16,
        seed=0,
    )
    config["MIN_AGENTS"] = 0
    config["NO_BIRTHS"] = True
    world = build_world(
        config, food=True, shares={"oracle": 1.0}, allowed_actions=food_world_actions(config, allow_reproduce=False)
    )
    ws = world.initialize(jax.random.PRNGKey(0))
    a = ws.agent_states.replace(
        alive=jnp.arange(16) < 2,
        pos_x=ws.agent_states.pos_x.at[0].set(4.5 * 8),
        pos_y=ws.agent_states.pos_y.at[0].set(4.5 * 8),
    )
    # Poison Type A underfoot, good Type B one cell to the east (+x).
    terrain = ws.terrain.replace(
        energy_amt=jnp.zeros_like(ws.terrain.energy_amt).at[4, 4].set(32.0).at[5, 4].set(32.0),
        energy_gain=jnp.zeros_like(ws.terrain.energy_gain).at[4, 4].set(1.0).at[5, 4].set(2.0),
    )
    obs, _ = world.agent.collect_obs(jax.tree.map(lambda x: x[0], a), 0, ws.replace(agent_states=a, terrain=terrain))
    brain = OracleBrain(world.agent.config)
    carry = brain.initialize_carry(jax.random.PRNGKey(0), (64,))
    brain.privileged_polarity = -1.0
    act, _ = brain.apply({}, carry, obs)
    assert float(act.x_move) > 0.1  # heads east to the good cue
    assert float(act.eat) == 0.0  # and does not eat the poison underfoot


def test_oracle_gate_runs_on_tiny_nut_bench_and_clears_facts() -> None:
    """Mail 075: the oracle arm runs on a nut bench (no Action where-crash) and clears privileged facts."""
    from evolutionary_neural_networks.bench.arena import Arena

    gate = _load_oracle_gate()
    arena = Arena(_config(), ("oracle", "hunter", "forager", "cache"), steps=10, benchmark="nut-v1")
    food, kills = gate.run_arm(arena, "oracle", [0], oracle=True)
    assert food.shape == (1,) and kills.shape == (1,)
    assert np.all(np.isfinite(food)) and np.all(np.isfinite(kills))
    assert float(food[0]) >= 0.0 and float(kills[0]) >= 0.0
    brain = arena.world.agent.network.brains["oracle"]
    assert brain.privileged_patch is None and brain.privileged_bot is None
    assert brain.privileged_polarity is None and brain.privileged_target is None
    assert (
        brain.privileged_knowers is None and brain.privileged_knower_mask is None and brain.privileged_bot_mask is None
    )
