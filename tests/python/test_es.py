"""Direct selection in the arena (es/), on CPU with a short arena. Needs JaxLife."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")

import json  # noqa: E402
import time  # noqa: E402

from evolutionary_neural_networks import snapshot  # noqa: E402
from evolutionary_neural_networks.bench.arena import SEED_OFFSET  # noqa: E402
from evolutionary_neural_networks.es import __main__ as es_main  # noqa: E402
from evolutionary_neural_networks.es.search import (  # noqa: E402
    RACE_KEEP,
    VAL_SEED_START,
    ArenaSearch,
    MultiArenaSearch,
    _archive_cells,
    _lexicase_filter,
    _lexicase_pick,
    behavior_archive,
    descriptors_from_traces,
    parse_race_seeds,
    race_kept_count,
    race_seed_sets,
    rows,
    select_elites,
    take,
    train_seed_start,
    train_seeds,
)
from evolutionary_neural_networks.world.config import food_world_config  # noqa: E402


@pytest.fixture(scope="module")
def search():
    return ArenaSearch(food_world_config(num_agents=16, map_size=16), "hebbian", steps=8, batch=4)


def test_train_seeds_are_new_and_not_benchmark_seeds() -> None:
    s0, s1 = train_seed_start(0), train_seed_start(1)
    a, b = train_seeds(s0, 4), train_seeds(s0 + 4, 4)
    c = train_seeds(s1, 4)
    assert len(set(a + b + c)) == 12
    assert min(a + b + c) >= 1_000_000  # food-v1 uses 0..31 and validation uses VAL_SEED_START+
    assert max(train_seed_start(20261201), train_seed_start(1999)) + SEED_OFFSET < 2**31 - 1
    assert VAL_SEED_START < min(a)


def test_search_hides_internal_arena(search) -> None:
    assert not hasattr(search, "arena")


def test_step_preserves_elites_on_ties_and_breaks_child_ties_randomly(search, monkeypatch) -> None:
    pop = search.fresh(jax.random.PRNGKey(2), 6)
    monkeypatch.setattr(search, "food", lambda params, seeds: np.zeros((rows(params), len(seeds)), dtype=np.float64))
    seen_elites = set()
    seen_children = set()
    for k in range(10):
        order = search.step(jax.random.PRNGKey(k), pop, [1], elites=2, mut_std=0.1).order
        seen_elites.add(tuple(order[:2]))
        seen_children.add(tuple(order[2:]))
    assert seen_elites == {(0, 1)}  # all-zero batch keeps prior elites intact in order
    assert len(seen_children) > 1  # ties among non-elites still break randomly

    # A child with strictly higher fitness takes rank 0; remaining tied elite slots stay with prior elites.
    scores = np.array([[0.0], [0.0], [0.0], [10.0], [0.0], [0.0]], dtype=np.float64)
    monkeypatch.setattr(search, "food", lambda params, seeds: scores)
    order = search.step(jax.random.PRNGKey(0), pop, [1], elites=2, mut_std=0.1).order
    assert tuple(order[:2]) == (3, 0)


def test_food_matches_one_arena_at_a_time(search) -> None:
    pop = search.fresh(jax.random.PRNGKey(1), 3)
    food = search.food(pop, [5, 6])
    assert food.shape == (3, 2)
    one = search.food(take(pop, jnp.array([2])), [6])
    assert one[0, 0] == pytest.approx(food[2, 1])


def test_step_keeps_elites_in_fitness_order(search) -> None:
    pop = search.fresh(jax.random.PRNGKey(2), 6)
    g = search.step(jax.random.PRNGKey(3), pop, [1, 2], elites=2, mut_std=0.1)
    assert rows(g.params) == 6
    assert list(g.fitness[g.order]) == sorted(g.fitness, reverse=True)
    for k in range(2):  # the elites are unchanged, best first
        same = jax.tree.map(lambda a, b, k=k: np.array_equal(a[k], b[g.order[k]]), g.params, pop)
        assert all(jax.tree.leaves(same))
    child = jax.tree.map(lambda a: a[2], g.params)
    parents = [jax.tree.map(lambda a, k=k: a[g.order[k]], pop) for k in range(2)]
    assert not any(all(jax.tree.leaves(jax.tree.map(np.array_equal, child, p))) for p in parents)


def test_cli_writes_log_and_genome_file(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(es_main, "source_config", lambda args: food_world_config(num_agents=16, map_size=16))
    out = tmp_path / "es"
    argv = ["--population", "4", "--elites", "2", "--seeds", "2", "--generations", "2", "--steps", "8"]
    argv += ["--batch", "4", "--bench-every", "1", "--bench-seeds", "2", "--bench-top", "2", "--out", str(out)]
    assert es_main.main(argv) == 0
    rows_log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert len(rows_log) == 2
    assert "skill_rank0" in rows_log[0] and "bench_skill_top" not in rows_log[0]
    assert "food_rank0" in rows_log[0] and "share_top" in rows_log[0] and "val_forager" in rows_log[0]
    assert "skill_best" in rows_log[-1] and "skill_top_learning_off" in rows_log[-1]
    assert "food_top_learning_off" in rows_log[-1] and "share_top_learning_off" in rows_log[-1]
    assert "bench_food_rank0" in rows_log[-1] and "bench_share_top" in rows_log[-1] and "bench_forager" in rows_log[-1]
    assert "bench_skill_rank0" in rows_log[-1] and "bench_skill_top" in rows_log[-1]
    assert "bench_skill_top_learning_off" in rows_log[-1]
    data = snapshot.load_genomes(out / "genomes.npz")
    assert data["brain_types"] == ["hebbian"] and len(data["agents"]) == 2
    assert data["meta"]["generation"] == 1
    assert data["meta"]["next_train_seed"] == train_seed_start(0) + 4
    assert data["meta"]["seeds"] == [SEED_OFFSET, SEED_OFFSET + 1]
    assert data["meta"]["val_seeds"] == [SEED_OFFSET + VAL_SEED_START, SEED_OFFSET + VAL_SEED_START + 1]
    assert rows(data["genome_params"]["params"]["hebbian"]) == 2
    assert (out / "genomes-best.npz").exists()


def test_cli_saves_best_validation_genomes_on_drop(tmp_path, monkeypatch) -> None:
    """genomes-best.npz retains the highest-validation generation even if a later generation scores lower."""
    monkeypatch.setattr(es_main, "source_config", lambda args: food_world_config(num_agents=16, map_size=16))
    val_scores = iter([50.0, 10.0])  # gen 0 val > gen 1 val
    orig_food = ArenaSearch.food

    def fake_food(self, params, seeds):
        if seeds and seeds[0] >= VAL_SEED_START and seeds[0] < 1_000_000:
            # Validation check (called twice per gen: ON then OFF); return the scripted peak on ON, 0 on OFF.
            if not hasattr(self, "_val_toggle"):
                self._val_toggle = 0
            self._val_toggle += 1
            val = next(val_scores) if (self._val_toggle % 2 == 1) else 0.0
            return np.full((rows(params), len(seeds)), val, dtype=np.float64)
        return orig_food(self, params, seeds)

    monkeypatch.setattr(ArenaSearch, "food", fake_food)
    out = tmp_path / "es_best"
    argv = ["--population", "4", "--elites", "2", "--seeds", "1", "--generations", "2", "--steps", "8"]
    argv += ["--batch", "4", "--bench-every", "1", "--bench-seeds", "2", "--bench-top", "2", "--out", str(out)]
    assert es_main.main(argv) == 0
    latest = snapshot.load_genomes(out / "genomes.npz")
    best = snapshot.load_genomes(out / "genomes-best.npz")
    assert latest["meta"]["generation"] == 1
    assert best["meta"]["best_generation"] == 0
    assert best["meta"]["best_val_score"] == pytest.approx(50.0)


def test_race_seeds_parse_and_seed_sets() -> None:
    assert parse_race_seeds(None) is None
    assert parse_race_seeds("") is None
    assert parse_race_seeds("off") is None
    assert parse_race_seeds("4,16") == (4, 16)
    assert parse_race_seeds((2, 3)) == (2, 3)
    for bad in ("4", "0,2", "2,0", "a,b", "1,2,3"):
        with pytest.raises(ValueError, match="race-seeds"):
            parse_race_seeds(bad)
    assert race_kept_count(6) == min(RACE_KEEP, 6) == 6
    assert race_kept_count(100) == RACE_KEEP == 64
    assert race_kept_count(6, 3) == 3
    start = train_seed_start(0)
    s1, s2, nxt = race_seed_sets(start, (2, 3))
    assert s1 == train_seeds(start, 2)
    assert s2 == train_seeds(start + 2, 3)
    assert nxt == start + 5
    assert not set(s1) & set(s2)  # stage seed sets are disjoint
    assert min(s1 + s2) >= 1_000_000  # training stream only: none in held-out bench seeds 0..31 or val seeds
    assert not any(0 <= seed <= 31 for seed in s1 + s2)


def test_race_step_uses_stage2_scores(search, monkeypatch) -> None:
    pop = search.fresh(jax.random.PRNGKey(2), 6)
    s1, s2, _ = race_seed_sets(train_seed_start(0), (2, 2))
    stage1 = np.array([10.0, 0.0, 8.0, 9.0, 1.0, 5.0])
    stage2_by_position = np.array([0.0, 50.0, 1.0, 2.0, 3.0, 4.0])  # rows are in kept (stage-1 rank) order

    def fake(params, seeds):
        n = rows(params)
        if list(seeds) == s1:  # stage 1 scores the whole population, in population order
            assert n == 6
            return np.repeat(stage1[:, None], len(seeds), axis=1)
        if list(seeds) == s2:  # stage 2 scores the kept genomes, in stage-1 rank order
            return np.repeat(stage2_by_position[:n, None], len(seeds), axis=1)
        raise AssertionError(f"unexpected seeds {seeds}")

    monkeypatch.setattr(search, "train_scores", fake)
    g = search.step(jax.random.PRNGKey(0), pop, s1, elites=2, mut_std=0.1, race_stage2_seeds=s2, race_keep=3)
    assert list(g.kept_indices) == [0, 3, 2]  # top 3 by stage-1 fitness
    assert len(g.kept_indices) == race_kept_count(6, 3)
    np.testing.assert_allclose(g.stage1_fitness, stage1)
    assert g.stage2_fitness[3] == pytest.approx(50.0)  # genome 3 wins on stage-2 seeds, not on stage 1
    assert g.order[0] == 3
    assert np.isnan(g.stage2_fitness[[1, 4, 5]]).all()  # never re-scored
    assert g.fitness[3] == pytest.approx(50.0)
    # With the default keep, a population smaller than 64 is kept whole.
    g_all = search.step(jax.random.PRNGKey(0), pop, s1, elites=2, mut_std=0.1, race_stage2_seeds=s2)
    assert list(g_all.kept_indices) == [0, 3, 2, 5, 4, 1]
    assert len(g_all.kept_indices) == min(RACE_KEEP, 6)


def test_multi_race_step_uses_stage2_scores(monkeypatch) -> None:
    msearch = MultiArenaSearch(
        food_world_config(num_agents=16, map_size=16), "hebbian", ("food-v1", "patch-v1"), steps=8, batch=4
    )
    pop = msearch.fresh(jax.random.PRNGKey(1), 5)
    start = train_seed_start(0)
    stage1 = np.array([10.0, 0.0, 8.0, 9.0, 1.0])
    stage2_by_position = np.array([0.0, 50.0, 1.0])
    s1_by = {b: train_seeds(start + 2 * i, 2) for i, b in enumerate(msearch.benchmarks)}
    s2_by = {b: train_seeds(start + 4 + 2 * i, 2) for i, b in enumerate(msearch.benchmarks)}
    all_s1 = [seed for seeds in s1_by.values() for seed in seeds]
    all_s2 = [seed for seeds in s2_by.values() for seed in seeds]
    assert not set(all_s1) & set(all_s2)

    for b in msearch.benchmarks:
        spawned = msearch.spawned[b]

        def fake(params, seeds, spawned=spawned):
            n = rows(params)
            if list(seeds) in s1_by.values():  # stage 1: whole population, in population order
                return np.repeat((stage1[:n] * spawned)[:, None], len(seeds), axis=1)
            # stage 2: kept genomes, in stage-1 rank order
            return np.repeat((stage2_by_position[:n] * spawned)[:, None], len(seeds), axis=1)

        monkeypatch.setattr(msearch.searches[b], "train_scores", fake)
    g = msearch.step(
        jax.random.PRNGKey(0), pop, s1_by, elites=2, mut_std=0.1, race_stage2_seeds_by_bench=s2_by, race_keep=3
    )
    assert list(g.kept_indices) == [0, 3, 2]
    assert g.order[0] == 3
    assert g.stage2_fitness[3] == pytest.approx(50.0)
    assert np.isnan(g.stage2_fitness[[1, 4]]).all()


def test_race_step_same_seed_rerun_identical_elites(search) -> None:
    pop = search.fresh(jax.random.PRNGKey(2), 4)
    s1, s2, _ = race_seed_sets(train_seed_start(0), (1, 2))
    g1 = search.step(jax.random.PRNGKey(7), pop, s1, elites=2, mut_std=0.1, race_stage2_seeds=s2)
    g2 = search.step(jax.random.PRNGKey(7), pop, s1, elites=2, mut_std=0.1, race_stage2_seeds=s2)
    assert np.array_equal(g1.order, g2.order)
    assert np.array_equal(g1.stage1_fitness, g2.stage1_fitness)
    assert np.array_equal(g1.stage2_fitness, g2.stage2_fitness, equal_nan=True)
    assert all(jax.tree.leaves(jax.tree.map(lambda a, b: np.array_equal(a, b), g1.params, g2.params)))


def test_cli_race_seeds_logs_both_stages(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(es_main, "source_config", lambda args: food_world_config(num_agents=16, map_size=16))
    out = tmp_path / "es_race"
    argv = ["--population", "4", "--elites", "2", "--seeds", "2", "--generations", "2", "--steps", "8"]
    argv += ["--batch", "4", "--bench-every", "1", "--bench-seeds", "2", "--bench-top", "2"]
    argv += ["--race-seeds", "1,2", "--out", str(out)]
    assert es_main.main(argv) == 0
    rows_log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert len(rows_log) == 2
    for row in rows_log:
        assert row["stage1_seeds"] == 1 and row["stage2_seeds"] == 2
        assert row["race_kept"] == min(RACE_KEEP, 4)
        assert "stage1_mean" in row and "stage2_mean" in row and "stage1_max" in row and "stage2_max" in row
    config = json.loads((out / "config.json").read_text())
    assert config["args"]["race_seeds"] == "1,2"
    meta = snapshot.load_genomes(out / "genomes.npz")["meta"]
    assert meta["race_seeds"] == [1, 2] and meta["race_kept"] == 4
    assert meta["next_train_seed"] == train_seed_start(0) + 2 * (1 + 2)  # S1 + S2 training seeds per generation


def test_cli_race_seeds_off_matches_default(tmp_path, monkeypatch) -> None:
    """No flag and explicit `--race-seeds off` give identical log rows (bar timing) and identical elites."""

    def run(name, extra):
        out = tmp_path / name
        argv = ["--population", "4", "--elites", "2", "--seeds", "2", "--generations", "2", "--steps", "8"]
        argv += ["--batch", "4", "--bench-every", "1", "--bench-seeds", "2", "--bench-top", "2", "--out", str(out)]
        assert es_main.main([*argv, *extra]) == 0
        logged = [
            {k: v for k, v in json.loads(line).items() if k != "sec"}
            for line in (out / "log.jsonl").read_text().splitlines()
        ]
        return logged, snapshot.load_genomes(out / "genomes.npz"), json.loads((out / "config.json").read_text())

    monkeypatch.setattr(es_main, "source_config", lambda args: food_world_config(num_agents=16, map_size=16))
    rows_default, data_default, config_default = run("es_default", [])
    rows_off, data_off, config_off = run("es_off", ["--race-seeds", "off"])
    assert rows_default == rows_off
    assert "stage1_mean" not in rows_default[0] and "stage1_mean" not in rows_off[0]
    assert data_default["agents"] == data_off["agents"]
    assert all(jax.tree.leaves(jax.tree.map(np.array_equal, data_default["genome_params"], data_off["genome_params"])))
    assert config_default["args"]["race_seeds"] is None and config_off["args"]["race_seeds"] == "off"
    assert "race_seeds" not in data_default["meta"] and "race_seeds" not in data_off["meta"]
    assert data_default["meta"]["next_train_seed"] == data_off["meta"]["next_train_seed"] == train_seed_start(0) + 4


def test_cli_validates_options() -> None:
    base = ["--population", "6", "--elites", "4", "--seeds", "1", "--generations", "1", "--steps", "4", "--batch", "4"]
    assert es_main.main([*base, "--bench-top", "5"]) == 2  # --bench-top > --elites
    assert es_main.main([*base, "--bench-top", "0"]) == 2
    assert es_main.main([*base, "--bench-seeds", "0"]) == 2
    assert es_main.main([*base[:-2], "--steps", "0"]) == 2
    assert es_main.main([*base[:-2], "--batch", "0"]) == 2
    for bad in ("4", "0,2", "2,0", "a,b", "1,2,3"):
        assert es_main.main([*base, "--race-seeds", bad]) == 2
    assert es_main.main([*base, "--race-seeds", "1,1", "--population", "70", "--elites", "65"]) == 2  # elites > kept 64


def test_skill_guards_zero_span() -> None:
    s = es_main._skill(np.array([1.0, 2.0]), 5.0, 5.0)
    assert np.all(np.isnan(s)) and es_main._finite(s[0]) is None


def test_cli_trains_in_the_patch_arena(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(es_main, "source_config", lambda args: food_world_config(num_agents=16, map_size=16))
    out = tmp_path / "es"
    argv = ["--population", "4", "--elites", "2", "--seeds", "1", "--generations", "1", "--steps", "8"]
    argv += ["--batch", "4", "--bench-seeds", "2", "--bench-top", "2", "--benchmark", "patch-v1", "--out", str(out)]
    assert es_main.main(argv) == 0
    assert snapshot.load_genomes(out / "genomes.npz")["meta"]["benchmark"] == "patch-v1"
    assert es_main.main([*argv[:-2], "--benchmark", "nope", "--out", str(tmp_path / "x")]) == 2


def test_cli_starts_from_a_genome_file(tmp_path, monkeypatch) -> None:
    """A search can start from the genome file of an earlier search; the source genomes come first, unchanged."""
    test_cli_writes_log_and_genome_file(tmp_path, monkeypatch)
    path = tmp_path / "es" / "genomes.npz"
    # Continue with fewer --seeds than the earlier run (1 < 2): next_train_seed must still advance past earlier seeds.
    args = es_main.parse_args(["--genomes", str(path), "--population", "5", "--seeds", "1", "--mut-std", "0.1"])
    src = es_main.source_params(args)
    search = ArenaSearch(food_world_config(num_agents=16, map_size=16), "hebbian", steps=8, batch=4)
    pop, source = es_main.initial_population(args, search, jax.random.PRNGKey(0))
    assert source["count"] == 2 and rows(pop) == 5
    assert es_main.resume_state(args) == (2, train_seed_start(0) + 4)
    assert es_main.first_generation(args) == 2
    # Branching from the same checkpoint with a new --seed jumps to that seed's disjoint training-seed block.
    args_s1 = es_main.parse_args(["--genomes", str(path), "--population", "5", "--seeds", "1", "--seed", "1"])
    assert es_main.resume_state(args_s1) == (2, train_seed_start(1))
    assert all(jax.tree.leaves(jax.tree.map(lambda a, b: np.allclose(a[:2], b), pop, src)))
    assert not all(jax.tree.leaves(jax.tree.map(lambda a, b: np.allclose(a[2:4], b), pop, src)))


def test_arena_replay_shows_the_benchmark_episode(tmp_path, monkeypatch) -> None:
    from evolutionary_neural_networks.bench.arena import Arena
    from evolutionary_neural_networks.bench.replay import arena_replay
    from evolutionary_neural_networks.es.search import run_only
    from evolutionary_neural_networks.viewer.sim import Simulation

    monkeypatch.setattr(es_main, "source_config", lambda args: food_world_config(num_agents=16, map_size=16))
    out = tmp_path / "es"
    argv = ["--brain", "growing", "--benchmark", "pred-v1", "--population", "4", "--elites", "2", "--seeds", "1"]
    argv += ["--generations", "1", "--steps", "6", "--batch", "4", "--bench-seeds", "1", "--bench-top", "2"]
    assert es_main.main([*argv, "--out", str(out)]) == 0

    replay = arena_replay(out / "genomes.npz", rank=1)
    assert replay.benchmark == "pred-v1" and replay.steps == 6  # from the genome file and config.json
    k = len(replay.ranks_of(3))
    assert k > 1 and replay.ranks_of(3) == [1] * k  # clonal: copies of genome 1
    # Mixed: the group that the search draws from its top genomes (--bench-top 2) for the seed.
    mixed = arena_replay(out / "genomes.npz", group_mode="mixed")
    perm = np.random.default_rng(3 + SEED_OFFSET).permutation(2)
    assert mixed.ranks_of(3) == [int(perm[i % 2]) for i in range(k)]
    with pytest.raises(ValueError, match="rank"):
        arena_replay(out / "genomes.npz", rank=2)

    # Stepping the replay world gives the food that the benchmark scores for the same seed.
    def body(ws, _):
        ws, m = replay.world.step(ws, None)
        return ws, m["eat_gain"][:k]

    ws0 = replay.make_state(3)
    assert int(ws0.agent_states.alive.sum()) == k and int(ws0.bot_states.alive.sum()) > 0  # the predators
    _, food = jax.lax.scan(body, ws0, None, replay.steps)
    data = snapshot.load_genomes(out / "genomes.npz")
    arena = Arena(data["config"], ("growing",), steps=6, benchmark="pred-v1")
    run_only(arena.net, "growing")
    expected = arena._run_group(replay.group_of(3), jax.random.PRNGKey(SEED_OFFSET + 3))[0]
    np.testing.assert_allclose(np.asarray(food.sum(0)), np.asarray(expected), rtol=1e-5, atol=1e-4)

    # The viewer simulation starts from the replay state and pauses at the end of the episode.
    sim = Simulation(
        {**replay.config, "INIT_RNG": 3},
        steps_per_tick=4,
        max_tps=0,
        world=replay.world,
        brain_types=replay.brain_types,
        make_state=replay.make_state,
        pause_at=replay.steps,
    )
    sim.start()
    try:
        deadline = time.time() + 120
        while sim.status()["step"] < replay.steps and time.time() < deadline:
            time.sleep(0.05)
        status = sim.status()
        assert status["step"] == replay.steps and status["paused"] and status["error"] is None
    finally:
        sim.stop(timeout=10)


def test_descriptors_from_traces_known_values() -> None:
    pos_x = np.array([14.0, 1.0, 2.0, 2.0])  # first step wraps: 14 -> 1 on a 16 px world is +3, not -13
    pos_y = np.array([0.0, 0.0, 4.0, 4.0])
    actions = np.zeros((3, 12))
    actions[:, 2] = [0.5, -0.5, 0.0]  # push (carry control)
    actions[:, 3] = [0.0, 1.0, 0.0]  # eat
    actions[:, 4] = [1.0, 0.0, 0.5]  # hit
    actions[:, 6] = [-2.0, 0.0, 1.0]  # message_other
    desc = descriptors_from_traces(pos_x, pos_y, actions, 0.25, world_px=16.0, solo=False)
    # dx wrapped: +3, +1, 0; dy: 0, +4, 0 -> mean(|dx| + |dy|) = (3 + 5 + 0) / 3
    assert desc[0] == pytest.approx(8 / 3)
    # hit + |message_other| + |push| per step: 3.5, 0.5, 1.5 -> mean 5.5 / 3
    assert desc[1] == pytest.approx(5.5 / 3)
    assert desc[2] == pytest.approx(0.25)
    solo = descriptors_from_traces(pos_x, pos_y, actions, 0.25, world_px=16.0, solo=True)
    assert solo[0] == pytest.approx(8 / 3)
    assert solo[1] == pytest.approx(1 / 3)  # solo fallback: mean eat action, not hit/message/carry
    assert solo[2] == pytest.approx(0.25)
    batched = descriptors_from_traces(
        np.stack([pos_x, pos_x]),
        np.stack([pos_y, pos_y]),
        np.stack([actions, actions]),
        np.array([0.25, 0.5]),
        world_px=16.0,
        solo=True,
    )
    assert batched.shape == (2, 3)
    assert batched[1, 2] == pytest.approx(0.5)


def _constructed_descriptors() -> np.ndarray:
    """24 genomes: the fittest 12 share descriptor (0, 0, 0); the rest spread over 8 other cells."""
    desc = np.zeros((24, 3))
    for i in range(12, 24):
        v = i - 12
        desc[i] = (10.0 + 10 * v, 10.0 + 10 * ((2 * v) % 12), 10.0 + 10 * ((3 * v) % 12))
    return desc


def test_behavior_archive_reserves_diverse_cells() -> None:
    desc = _constructed_descriptors()
    cells = _archive_cells(desc)
    assert len({cells[i] for i in range(12)}) == 1  # fittest 12 by fitness order: one cell
    assert len({cells[i] for i in range(12, 24)}) == 8
    order = np.arange(24)
    new_order, stats = behavior_archive(order, desc, elites=8, reserve_k=6, rng_archive=jax.random.PRNGKey(0))
    elites = [int(i) for i in new_order[:8]]
    assert elites[:2] == [0, 1]  # main slots (elites - reserve_k) stay by fitness
    assert set(elites[2:]) <= set(range(12, 24))  # archive slots: representatives of other cells
    assert len({cells[i] for i in elites}) == 7  # top cell plus six archive cells (pure fitness: one cell)
    assert stats["cells_filled"] == 7 and stats["cells_seen"] == 9
    np.testing.assert_allclose(stats["desc_min"], desc.min(axis=0))
    np.testing.assert_allclose(stats["desc_max"], desc.max(axis=0))
    # Deterministic for a seeded rng, and still a full permutation.
    again, _ = behavior_archive(order, desc, elites=8, reserve_k=6, rng_archive=jax.random.PRNGKey(0))
    assert np.array_equal(new_order, again)
    assert sorted(int(i) for i in new_order) == list(range(24))
    # Size mode through the public wrapper is untouched by descriptors.
    assert np.array_equal(select_elites(order, None, 8), order)


def test_step_behavior_archive_uses_descriptors(search, monkeypatch) -> None:
    pop = search.fresh(jax.random.PRNGKey(2), 24)
    fitness = np.arange(24, 0, -1, dtype=np.float64)
    monkeypatch.setattr(search, "train_scores", lambda params, seeds: np.repeat(fitness[:, None], len(seeds), axis=1))
    desc = _constructed_descriptors()
    monkeypatch.setattr(search, "behavior_descriptors", lambda params, seeds: desc)
    g = search.step(jax.random.PRNGKey(0), pop, [1], elites=8, mut_std=0.1, archive_mode="behavior")
    assert g.descriptors is not None and g.descriptors.shape == (24, 3)
    assert g.archive_stats is not None and g.archive_stats["cells_filled"] == 8
    elites = [int(i) for i in g.order[:8]]
    assert elites[0] == 0 and set(elites[1:]) <= set(range(12, 24))
    g2 = search.step(jax.random.PRNGKey(0), pop, [1], elites=8, mut_std=0.1, archive_mode="behavior")
    assert np.array_equal(g.order, g2.order)  # same seed: identical elites and children
    assert all(jax.tree.leaves(jax.tree.map(lambda a, b: np.array_equal(a, b), g.params, g2.params)))
    with pytest.raises(ValueError, match="archive_mode"):
        search.step(jax.random.PRNGKey(0), pop, [1], elites=2, mut_std=0.1, archive_mode="bogus")


def test_step_size_mode_matches_default(search, monkeypatch) -> None:
    """Explicit `--archive-mode size` is bit-identical to the flag absent: same rng stream, order, params."""
    pop = search.fresh(jax.random.PRNGKey(2), 6)
    monkeypatch.setattr(
        search, "train_scores", lambda params, seeds: np.repeat(np.arange(6, 0, -1.0)[:, None], len(seeds), axis=1)
    )
    a = search.step(jax.random.PRNGKey(7), pop, [1, 2], elites=2, mut_std=0.1)
    b = search.step(jax.random.PRNGKey(7), pop, [1, 2], elites=2, mut_std=0.1, archive_mode="size")
    assert np.array_equal(a.order, b.order)
    assert np.array_equal(a.fitness, b.fitness)
    assert a.descriptors is None and b.descriptors is None
    assert a.archive_stats is None and b.archive_stats is None
    assert all(jax.tree.leaves(jax.tree.map(lambda a_, b_: np.array_equal(a_, b_), a.params, b.params)))


def test_cli_behavior_archive_logs_stats(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(es_main, "source_config", lambda args: food_world_config(num_agents=16, map_size=16))
    out = tmp_path / "es_behavior"
    argv = ["--population", "6", "--elites", "3", "--seeds", "1", "--generations", "1", "--steps", "6"]
    argv += ["--batch", "4", "--bench-every", "1", "--bench-seeds", "1", "--bench-top", "2"]
    argv += ["--archive-mode", "behavior", "--out", str(out)]
    assert es_main.main(argv) == 0
    row = json.loads((out / "log.jsonl").read_text().splitlines()[0])
    for key in (
        "archive_cells_filled",
        "archive_cells_seen",
        "desc_move_min",
        "desc_move_max",
        "desc_action_min",
        "desc_action_max",
        "desc_plast_min",
        "desc_plast_max",
    ):
        assert key in row, key
    assert row["archive_cells_seen"] >= row["archive_cells_filled"] >= 1
    assert row["desc_move_max"] >= row["desc_move_min"]
    assert row["desc_action_max"] >= row["desc_action_min"]
    assert row["desc_plast_max"] >= row["desc_plast_min"] >= 0.0  # plasticity measured, never forced off
    config = json.loads((out / "config.json").read_text())
    assert config["args"]["archive_mode"] == "behavior"
    assert snapshot.load_genomes(out / "genomes.npz")["meta"]["archive_mode"] == "behavior"


def test_cli_archive_size_matches_default(tmp_path, monkeypatch) -> None:
    """No flag and explicit `--archive-mode size` give identical log rows (bar timing) and elites."""

    def run(name, extra):
        out = tmp_path / name
        argv = ["--population", "4", "--elites", "2", "--seeds", "2", "--generations", "2", "--steps", "8"]
        argv += ["--batch", "4", "--bench-every", "1", "--bench-seeds", "2", "--bench-top", "2", "--out", str(out)]
        assert es_main.main([*argv, *extra]) == 0
        logged = [
            {k: v for k, v in json.loads(line).items() if k != "sec"}
            for line in (out / "log.jsonl").read_text().splitlines()
        ]
        return logged, snapshot.load_genomes(out / "genomes.npz"), json.loads((out / "config.json").read_text())

    monkeypatch.setattr(es_main, "source_config", lambda args: food_world_config(num_agents=16, map_size=16))
    rows_default, data_default, config_default = run("es_default", [])
    rows_size, data_size, config_size = run("es_size", ["--archive-mode", "size"])
    assert rows_default == rows_size
    assert "archive_cells_filled" not in rows_default[0] and "archive_cells_filled" not in rows_size[0]
    assert data_default["agents"] == data_size["agents"]
    assert all(jax.tree.leaves(jax.tree.map(np.array_equal, data_default["genome_params"], data_size["genome_params"])))
    assert config_default["args"]["archive_mode"] == "size" and config_size["args"]["archive_mode"] == "size"
    assert "archive_mode" not in data_default["meta"] and "archive_mode" not in data_size["meta"]


def test_lexicase_single_case_picks_argmax() -> None:
    scores = np.array([[0.0], [0.0], [10.0], [1.0]])  # median 0.5, MAD 0.5: only the argmax survives
    # Use a sharper single case too (MAD 0), so the pick is the argmax for every seed.
    sharp = np.array([[0.0], [0.0], [0.0], [10.0]])
    for key in range(5):
        winner, used = _lexicase_pick(sharp, jax.random.PRNGKey(key))
        assert winner == 3 and used == 1
        again, again_used = _lexicase_pick(sharp, jax.random.PRNGKey(key))
        assert (again, again_used) == (winner, used)  # same seed, same pick
    winners = {_lexicase_pick(scores, jax.random.PRNGKey(k))[0] for k in range(5)}
    assert winners <= {2, 3}  # survivors are within one MAD of the best case score


def test_lexicase_epsilon_keeps_near_best_diverse_candidates() -> None:
    # Row 1 is near-best on case 0 and best on case 1; row 0 is the case-0 argmax.
    scores = np.array([[100.0, 0.0], [99.0, 100.0], [0.0, 50.0], [0.0, 0.0]])
    survivors, used = _lexicase_filter(scores, (0,))
    assert used == 1
    assert set(int(i) for i in survivors) == {0, 1}  # 99 is within one MAD of the case-0 best, 100
    survivors_all, _ = _lexicase_filter(scores, (0, 1))
    assert [int(i) for i in survivors_all] == [1]
    for key in range(6):  # either case order ends at the diverse row 1
        winner, _ = _lexicase_pick(scores, jax.random.PRNGKey(key))
        assert winner == 1


def test_lexicase_specialist_can_beat_the_mean_best() -> None:
    # Row 1 has the best mean, but with seven zero rows the first case has MAD 0, so its unique
    # argmax (a specialist) wins the pick before row 1 is ever compared on the other case.
    scores = np.zeros((10, 2))
    scores[0] = [10.0, 0.0]
    scores[1] = [9.0, 9.0]
    scores[2] = [0.0, 10.0]
    assert int(np.argmax(scores.mean(axis=1))) == 1
    picks = [_lexicase_pick(scores, jax.random.PRNGKey(k)) for k in range(20)]
    assert {winner for winner, _ in picks} <= {0, 2}
    assert all(used == 1 for _, used in picks)
    with pytest.raises(ValueError, match="lexicase"):
        _lexicase_pick(np.zeros((0, 2)), jax.random.PRNGKey(0))


def _multi_search_with_shares(monkeypatch, shares_by_stage):
    """Tiny MultiArenaSearch whose train_scores return scripted shares (times food_spawned) per bench block."""
    msearch = MultiArenaSearch(
        food_world_config(num_agents=16, map_size=16), "hebbian", ("food-v1", "patch-v1"), steps=8, batch=4
    )
    offsets = {}
    start = 0
    for b in msearch.benchmarks:
        offsets[b] = start  # caller scripts 2 seeds per benchmark, so each block is 2 cases wide
        start += 2

    def install(stage1_shares, stage2_shares=None, s1_by=None, s2_by=None):
        for b in msearch.benchmarks:
            spawned = msearch.spawned[b]
            off = offsets[b]

            def fake(params, seeds, spawned=spawned, off=off, stage1_shares=stage1_shares):
                n = rows(params)
                if s2_by is not None and list(seeds) in s2_by.values():
                    return stage2_shares[:n, off : off + 2] * spawned
                return stage1_shares[:n, off : off + 2] * spawned

            monkeypatch.setattr(msearch.searches[b], "train_scores", fake)

    return msearch, install


def test_multi_lexicase_step_picks_pool_and_is_deterministic(monkeypatch) -> None:
    shares = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.9, 0.9, 0.9, 0.9],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.1, 0.1, 0.1, 0.1],
        ]
    )
    msearch, install = _multi_search_with_shares(monkeypatch, shares)
    install(shares)
    pop = msearch.fresh(jax.random.PRNGKey(1), 5)
    start = train_seed_start(0)
    seeds_by = {b: train_seeds(start + 2 * i, 2) for i, b in enumerate(msearch.benchmarks)}
    g = msearch.step(jax.random.PRNGKey(0), pop, seeds_by, elites=2, mut_std=0.1, selection="lexicase")
    assert rows(g.params) == 5
    assert g.lexicase_cases_used is not None and len(g.lexicase_cases_used) == 2  # elites picks per generation
    assert np.all((1 <= g.lexicase_cases_used) & (g.lexicase_cases_used <= 4))
    assert g.lexicase_distinct_parents == len({int(i) for i in g.order[: g.lexicase_distinct_parents]})
    assert 1 <= g.lexicase_distinct_parents <= 2
    for k in range(g.lexicase_distinct_parents):  # pool members are unchanged copies, first in the order
        same = jax.tree.map(lambda a, b, k=k: np.array_equal(a[k], b[g.order[k]]), g.params, pop)
        assert all(jax.tree.leaves(same))
    g2 = msearch.step(jax.random.PRNGKey(0), pop, seeds_by, elites=2, mut_std=0.1, selection="lexicase")
    assert np.array_equal(g.order, g2.order)  # same seed stream: same picks, pool, and children
    assert np.array_equal(g.lexicase_cases_used, g2.lexicase_cases_used)
    assert all(jax.tree.leaves(jax.tree.map(lambda a, b: np.array_equal(a, b), g.params, g2.params)))
    with pytest.raises(ValueError, match="selection"):
        msearch.step(jax.random.PRNGKey(0), pop, seeds_by, elites=2, mut_std=0.1, selection="bogus")


def test_multi_lexicase_raced_step_uses_stage2_cases(monkeypatch) -> None:
    msearch, install = _multi_search_with_shares(monkeypatch, None)
    pop = msearch.fresh(jax.random.PRNGKey(1), 5)
    start = train_seed_start(0)
    s1_by = {b: train_seeds(start + 2 * i, 2) for i, b in enumerate(msearch.benchmarks)}
    s2_by = {b: train_seeds(start + 4 + 2 * i, 2) for i, b in enumerate(msearch.benchmarks)}
    stage1 = np.array([1.0, 0.0, 0.8, 0.9, 0.1])  # per-row share on every stage-1 case
    stage1_shares = np.repeat(stage1[:, None], 4, axis=1)
    stage2_cases = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]])  # kept order rows
    install(stage1_shares, stage2_shares=stage2_cases, s2_by=s2_by)
    g = msearch.step(
        jax.random.PRNGKey(0),
        pop,
        s1_by,
        elites=2,
        mut_std=0.1,
        race_stage2_seeds_by_bench=s2_by,
        race_keep=3,
        selection="lexicase",
    )
    assert list(g.kept_indices) == [0, 3, 2]  # stage-1 keeping is still mean-share
    assert g.lexicase_cases_used is not None and len(g.lexicase_cases_used) == 2
    assert int(g.order[0]) in {0, 3, 2} and rows(g.params) == 5
    assert sorted(int(i) for i in g.order) == list(range(5))  # order stays a full permutation


def test_selection_defaults_off_and_matches_mean_share_step(monkeypatch) -> None:
    """No `selection` kwarg and explicit mean_share give identical order, fitness, and children."""
    shares = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.9, 0.9, 0.9, 0.9],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.1, 0.1, 0.1, 0.1],
        ]
    )
    msearch, install = _multi_search_with_shares(monkeypatch, shares)
    install(shares)
    pop = msearch.fresh(jax.random.PRNGKey(1), 5)
    start = train_seed_start(0)
    seeds_by = {b: train_seeds(start + 2 * i, 2) for i, b in enumerate(msearch.benchmarks)}
    g_default = msearch.step(jax.random.PRNGKey(3), pop, seeds_by, elites=2, mut_std=0.1)
    g_explicit = msearch.step(jax.random.PRNGKey(3), pop, seeds_by, elites=2, mut_std=0.1, selection="mean_share")
    assert np.array_equal(g_default.order, g_explicit.order)
    assert np.array_equal(g_default.fitness, g_explicit.fitness)
    assert g_default.lexicase_cases_used is None and g_explicit.lexicase_cases_used is None
    assert all(jax.tree.leaves(jax.tree.map(lambda a, b: np.array_equal(a, b), g_default.params, g_explicit.params)))


def _mixed_cli_argv(out, extra):
    argv = ["--population", "4", "--elites", "2", "--seeds", "2", "--generations", "2", "--steps", "8"]
    argv += ["--batch", "4", "--bench-every", "1", "--bench-seeds", "2", "--bench-top", "2"]
    argv += ["--benchmark", "food-v1,patch-v1", "--out", str(out), *extra]
    return argv


def test_cli_lexicase_raced_logs_selection_stats(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(es_main, "source_config", lambda args: food_world_config(num_agents=16, map_size=16))
    out = tmp_path / "es_lex"
    argv = _mixed_cli_argv(out, ["--selection", "lexicase", "--race-seeds", "1,2"])
    assert es_main.main(argv) == 0
    rows_log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert len(rows_log) == 2
    for row in rows_log:
        assert row["lexicase_picks"] == 2
        assert isinstance(row["lexicase_cases_used"], list) and len(row["lexicase_cases_used"]) == 2
        assert row["lexicase_cases_mean"] == pytest.approx(float(np.mean(row["lexicase_cases_used"])))
        assert 1 <= row["lexicase_distinct_parents"] <= 2
        assert row["stage1_seeds"] == 1 and row["stage2_seeds"] == 2 and row["race_kept"] == min(RACE_KEEP, 4)
    config = json.loads((out / "config.json").read_text())
    assert config["args"]["selection"] == "lexicase"
    meta = snapshot.load_genomes(out / "genomes.npz")["meta"]
    assert meta["selection"] == "lexicase" and meta["race_seeds"] == [1, 2]


def test_cli_selection_default_matches_explicit_mean_share(tmp_path, monkeypatch) -> None:
    """Absent `--selection` and `--selection mean_share` give identical log rows (bar timing) and elites."""

    def run(name, extra):
        out = tmp_path / name
        assert es_main.main(_mixed_cli_argv(out, extra)) == 0
        logged = [
            {k: v for k, v in json.loads(line).items() if k != "sec"}
            for line in (out / "log.jsonl").read_text().splitlines()
        ]
        return logged, snapshot.load_genomes(out / "genomes.npz"), json.loads((out / "config.json").read_text())

    monkeypatch.setattr(es_main, "source_config", lambda args: food_world_config(num_agents=16, map_size=16))
    rows_default, data_default, config_default = run("es_sel_default", [])
    rows_explicit, data_explicit, config_explicit = run("es_sel_explicit", ["--selection", "mean_share"])
    assert rows_default == rows_explicit
    assert "lexicase_cases_used" not in rows_default[0] and "lexicase_cases_used" not in rows_explicit[0]
    assert data_default["agents"] == data_explicit["agents"]
    assert all(
        jax.tree.leaves(jax.tree.map(np.array_equal, data_default["genome_params"], data_explicit["genome_params"]))
    )
    assert config_default["args"]["selection"] == "mean_share"  # the default is recorded either way
    assert config_explicit["args"]["selection"] == "mean_share"
    assert "selection" not in data_default["meta"] and "selection" not in data_explicit["meta"]


def test_cli_selection_argparse_and_single_benchmark_rejected(tmp_path, monkeypatch) -> None:
    assert es_main.parse_args([]).selection == "mean_share"
    assert es_main.parse_args(["--selection", "lexicase"]).selection == "lexicase"
    with pytest.raises(SystemExit) as exc:
        es_main.main(["--selection", "bogus"])
    assert exc.value.code == 2  # argparse choices reject unknown selections
    monkeypatch.setattr(es_main, "source_config", lambda args: food_world_config(num_agents=16, map_size=16))
    single = ["--population", "4", "--elites", "2", "--seeds", "1", "--generations", "1", "--steps", "8"]
    single += ["--batch", "4", "--bench-every", "1", "--bench-seeds", "2", "--bench-top", "2"]
    assert es_main.main([*single, "--selection", "lexicase", "--out", str(tmp_path / "x")]) == 2
