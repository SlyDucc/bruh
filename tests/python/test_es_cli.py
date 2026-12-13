"""Evolution-search CLI, checkpoint resume, and arena-replay tests."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")

import json  # noqa: E402
import time  # noqa: E402

from es_helpers import _cli_log_and_genome_setup, _make_search

from evolutionary_neural_networks import snapshot  # noqa: E402
from evolutionary_neural_networks.bench.arena import SEED_OFFSET  # noqa: E402
from evolutionary_neural_networks.es import __main__ as es_main  # noqa: E402
from evolutionary_neural_networks.es import runner as es_runner  # noqa: E402
from evolutionary_neural_networks.es.search import (  # noqa: E402
    ArenaSearch,
    race_seed_sets,
    rows,
    take,
    train_seed_start,
)
from evolutionary_neural_networks.world.config import food_world_config  # noqa: E402


@pytest.fixture(scope="module")
def search():
    return _make_search()


def test_cli_trains_in_the_patch_arena(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(es_runner, "source_config", lambda args: food_world_config(num_agents=16, map_size=16))
    out = tmp_path / "es"
    argv = ["--population", "4", "--elites", "2", "--seeds", "1", "--generations", "1", "--steps", "8"]
    argv += ["--batch", "4", "--bench-seeds", "2", "--bench-top", "2", "--benchmark", "patch-v1", "--out", str(out)]
    assert es_main.main(argv) == 0
    assert snapshot.load_genomes(out / "genomes.npz")["meta"]["benchmark"] == "patch-v1"
    assert es_main.main([*argv[:-2], "--benchmark", "nope", "--out", str(tmp_path / "x")]) == 2


def test_cli_starts_from_a_genome_file(tmp_path, monkeypatch) -> None:
    """A search can start from the genome file of an earlier search; the source genomes come first, unchanged."""
    _cli_log_and_genome_setup(tmp_path, monkeypatch)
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

    monkeypatch.setattr(es_runner, "source_config", lambda args: food_world_config(num_agents=16, map_size=16))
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


def _encode_ids(pop):
    """A copy of `pop` with each genome's index in the first element of its first leaf."""
    leaves, treedef = jax.tree.flatten(pop)
    shape = np.asarray(leaves[0]).shape
    first = np.asarray(leaves[0], dtype=np.float64).reshape(rows(pop), -1).copy()
    first[:, 0] = np.arange(rows(pop)) * 10.0
    leaves[0] = jnp.asarray(first.reshape(shape))
    return jax.tree.unflatten(treedef, leaves)


def _decode_ids(params):
    first = np.asarray(jax.tree.leaves(params)[0], dtype=np.float64).reshape(rows(params), -1)
    return np.rint(first[:, 0] / 10.0).astype(int)


def test_race_stage2_scorer_scores_kept_genomes_by_identity(search, monkeypatch) -> None:
    """Stage 2 must score the kept genomes themselves, by identity, in stage-1 rank order.

    The fake scorer reads the genome index encoded in the params. Scoring any other
    genomes (for example the first `race_keep` rows) or assigning their scores to the
    wrong genomes changes the elites and fails here, unlike a position-only fake.
    """
    pop = _encode_ids(search.fresh(jax.random.PRNGKey(2), 6))
    s1, s2, _ = race_seed_sets(train_seed_start(0), (2, 2))
    stage1_by_id = {0: 10.0, 1: 0.0, 2: 8.0, 3: 9.0, 4: 1.0, 5: 5.0}  # kept: 0, 3, 2
    stage2_by_id = {0: 0.0, 1: 999.0, 2: 1.0, 3: 50.0, 4: 999.0, 5: 999.0}  # non-kept would win big
    scored_stage2 = []

    def fake(params, seeds):
        ids = _decode_ids(params)
        if list(seeds) == s1:
            assert sorted(ids.tolist()) == list(range(6))  # stage 1 scores the whole population
            table = stage1_by_id
        elif list(seeds) == s2:
            scored_stage2.append(ids.copy())
            table = stage2_by_id
        else:
            raise AssertionError(f"unexpected seeds {seeds}")
        return np.array([[table[int(i)]] * len(seeds) for i in ids], dtype=np.float64)

    monkeypatch.setattr(search, "train_scores", fake)
    g = search.step(jax.random.PRNGKey(0), pop, s1, elites=2, mut_std=0.1, race_stage2_seeds=s2, race_keep=3)
    assert [ids.tolist() for ids in scored_stage2] == [[0, 3, 2]]  # kept genomes, stage-1 rank order
    assert list(g.kept_indices) == [0, 3, 2]
    # Stage-2 ranking is genome 3 (50) then genome 2 (1), not stage 1's genome 0 then 3.
    assert list(g.order[:2]) == [3, 2]
    assert _decode_ids(take(g.params, jnp.arange(2))).tolist() == [3, 2]  # the elite genomes themselves
    np.testing.assert_allclose(g.stage2_fitness[[0, 2, 3]], [0.0, 1.0, 50.0])
    assert np.isnan(g.stage2_fitness[[1, 4, 5]]).all()
    assert set(int(i) for i in g.order[:2]) <= set(int(i) for i in g.kept_indices)


def test_race_reserve_picks_only_kept_genomes(monkeypatch) -> None:
    """With a growing brain, the speciation reserve after racing picks only among kept genomes."""
    gsearch = ArenaSearch(food_world_config(num_agents=16, map_size=16), "growing", steps=8, batch=4)
    pop = gsearch.fresh(jax.random.PRNGKey(2), 8)
    s1, s2, _ = race_seed_sets(train_seed_start(0), (2, 2))
    stage1 = np.array([10.0, 0.0, 8.0, 9.0, 1.0, 5.0, 7.0, 2.0])  # kept (top 6): 0, 3, 2, 6, 5, 7
    stage2_by_position = np.array([0.0, 50.0, 1.0, 2.0, 3.0, 4.0])  # rows are in kept (stage-1 rank) order

    def fake(params, seeds):
        n = rows(params)
        if list(seeds) == s1:
            return np.repeat(stage1[:n][:, None], len(seeds), axis=1)
        if list(seeds) == s2:
            return np.repeat(stage2_by_position[:n][:, None], len(seeds), axis=1)
        raise AssertionError(f"unexpected seeds {seeds}")

    monkeypatch.setattr(gsearch, "train_scores", fake)
    g = gsearch.step(
        jax.random.PRNGKey(0), pop, s1, elites=4, mut_std=0.1, reserve=2, race_stage2_seeds=s2, race_keep=6
    )
    assert list(g.kept_indices) == [0, 3, 2, 6, 5, 7]
    picks = [int(i) for i in g.order[:4]]
    assert len(set(picks)) == 4  # 2 fitness picks plus 2 reserve picks, all distinct
    assert set(picks) <= {0, 3, 2, 6, 5, 7}  # every pick was scored in stage 2
    assert not np.isnan(g.stage2_fitness[picks]).any()


def test_cli_resume_from_raced_checkpoint(tmp_path, monkeypatch, capsys) -> None:
    """A search continued from a raced checkpoint resumes racing on fresh training seeds."""
    monkeypatch.setattr(es_runner, "source_config", lambda args: food_world_config(num_agents=16, map_size=16))
    out = tmp_path / "es_race_resume"
    base = ["--population", "4", "--elites", "2", "--seeds", "7", "--steps", "8", "--batch", "4"]
    base += ["--bench-every", "1", "--bench-seeds", "2", "--bench-top", "2", "--race-seeds", "1,2"]
    assert es_main.main([*base, "--generations", "1", "--out", str(out)]) == 0
    startup = capsys.readouterr().out
    assert "--seeds ignored" in startup and "7 seeds" not in startup  # racing ignores --seeds
    first_meta = snapshot.load_genomes(out / "genomes.npz")["meta"]
    assert first_meta["generation"] == 0
    assert first_meta["next_train_seed"] == train_seed_start(0) + 3  # S1 + S2 training seeds
    out2 = tmp_path / "es_race_resume2"
    argv = [*base, "--generations", "1", "--genomes", str(out / "genomes.npz"), "--out", str(out2)]
    assert es_main.main(argv) == 0
    row = json.loads((out2 / "log.jsonl").read_text().splitlines()[0])
    assert row["generation"] == 1  # continues after the checkpoint generation, not from 0
    assert row["stage1_seeds"] == 1 and row["stage2_seeds"] == 2 and row["race_kept"] == 4
    assert row["fitness_mean"] == pytest.approx(row["stage1_mean"])
    meta = snapshot.load_genomes(out2 / "genomes.npz")["meta"]
    assert meta["generation"] == 1
    assert meta["next_train_seed"] == train_seed_start(0) + 6  # no raced training seed is reused
    assert meta["race_seeds"] == [1, 2] and meta["race_kept"] == 4


def test_cli_race_group_arena_and_mixed_group_mode(tmp_path, monkeypatch) -> None:
    """A raced run works in a multi-agent arena (num_alive > 1) in clonal and mixed group modes."""
    monkeypatch.setattr(es_runner, "source_config", lambda args: food_world_config(num_agents=16, map_size=16))
    for name, extra in (("clonal", []), ("mixed", ["--group-mode", "mixed"])):
        out = tmp_path / f"es_race_group_{name}"
        argv = ["--brain", "growing", "--benchmark", "pred-v1", "--population", "4", "--elites", "2"]
        argv += ["--seeds", "2", "--generations", "1", "--steps", "6", "--batch", "4"]
        argv += ["--bench-every", "1", "--bench-seeds", "2", "--bench-top", "2", "--race-seeds", "1,2"]
        assert es_main.main([*argv, *extra, "--out", str(out)]) == 0, name
        row = json.loads((out / "log.jsonl").read_text().splitlines()[0])
        assert row["stage1_seeds"] == 1 and row["stage2_seeds"] == 2 and row["race_kept"] == 4, name
        assert "stage1_mean" in row and "stage2_mean" in row, name
        assert row["fitness_mean"] == pytest.approx(row["stage1_mean"]), name


def test_cli_mixed_benchmarks_race_logs_actual_stage_totals(tmp_path, monkeypatch, capsys) -> None:
    """Mixed benchmarks round stage seeds up per benchmark; the log shows the allocated totals.

    Requesting 3 then 5 seeds across 2 benchmarks allocates 2 per benchmark in stage 1
    and 3 per benchmark in stage 2, so the actual totals are 4 and 6, not 3 and 5.
    """
    monkeypatch.setattr(es_runner, "source_config", lambda args: food_world_config(num_agents=16, map_size=16))
    out = tmp_path / "es_race_mixed"
    argv = ["--population", "4", "--elites", "2", "--seeds", "9", "--generations", "1", "--steps", "8"]
    argv += ["--batch", "4", "--bench-every", "1", "--bench-seeds", "2", "--bench-top", "2"]
    argv += ["--benchmark", "food-v1,patch-v1", "--race-seeds", "3,5", "--out", str(out)]
    assert es_main.main(argv) == 0
    startup = capsys.readouterr().out
    assert "seed racing 4 then 6 seeds/gen" in startup and "--seeds ignored" in startup
    assert "9 seeds/gen" not in startup
    row = json.loads((out / "log.jsonl").read_text().splitlines()[0])
    assert row["stage1_seeds"] == 4 and row["stage2_seeds"] == 6  # actual totals, rounded up per benchmark
    assert row["race_kept"] == 4
    assert row["fitness_mean"] == pytest.approx(row["stage1_mean"])
    meta = snapshot.load_genomes(out / "genomes.npz")["meta"]
    assert meta["next_train_seed"] == train_seed_start(0) + 10  # 4 stage-1 + 6 stage-2 training seeds
