"""Evolution-search race seeding and staged scoring tests."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")

import json  # noqa: E402

from es_helpers import _make_search

from evolutionary_neural_networks import snapshot  # noqa: E402
from evolutionary_neural_networks.es import __main__ as es_main  # noqa: E402
from evolutionary_neural_networks.es import runner as es_runner  # noqa: E402
from evolutionary_neural_networks.es.search import (  # noqa: E402
    RACE_KEEP,
    MultiArenaSearch,
    parse_race_seeds,
    race_kept_count,
    race_seed_sets,
    rows,
    train_seed_start,
    train_seeds,
)
from evolutionary_neural_networks.world.config import food_world_config  # noqa: E402


@pytest.fixture(scope="module")
def search():
    return _make_search()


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


def test_cli_race_seeds_logs_both_stages(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(es_runner, "source_config", lambda args: food_world_config(num_agents=16, map_size=16))
    out = tmp_path / "es_race"
    argv = ["--population", "4", "--elites", "2", "--seeds", "2", "--generations", "2", "--steps", "8"]
    argv += ["--batch", "4", "--bench-every", "1", "--bench-seeds", "2", "--bench-top", "2"]
    argv += ["--race-seeds", "1,2", "--out", str(out)]
    assert es_main.main(argv) == 0
    startup = capsys.readouterr().out
    assert "seed racing 1 then 2 seeds" in startup and "--seeds ignored" in startup
    rows_log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert len(rows_log) == 2
    for row in rows_log:
        assert row["stage1_seeds"] == 1 and row["stage2_seeds"] == 2
        assert row["race_kept"] == min(RACE_KEEP, 4)
        assert "stage1_mean" in row and "stage2_mean" in row and "stage1_max" in row and "stage2_max" in row
        assert row["fitness_mean"] == pytest.approx(row["stage1_mean"])  # stage-1 mean, not the blended array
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

    monkeypatch.setattr(es_runner, "source_config", lambda args: food_world_config(num_agents=16, map_size=16))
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
