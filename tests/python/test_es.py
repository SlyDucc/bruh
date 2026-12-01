"""Direct selection in the arena (es/), on CPU with a short arena. Needs JaxLife."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")

import json  # noqa: E402

from evolutionary_neural_networks import snapshot  # noqa: E402
from evolutionary_neural_networks.bench.arena import SEED_OFFSET  # noqa: E402
from evolutionary_neural_networks.es import __main__ as es_main  # noqa: E402
from evolutionary_neural_networks.es.search import (  # noqa: E402
    VAL_SEED_START,
    ArenaSearch,
    rows,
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


def test_step_breaks_fitness_ties_randomly(search, monkeypatch) -> None:
    pop = search.fresh(jax.random.PRNGKey(2), 6)
    monkeypatch.setattr(search, "food", lambda params, seeds: np.zeros((rows(params), len(seeds)), dtype=np.float64))
    seen = {tuple(search.step(jax.random.PRNGKey(k), pop, [1], elites=2, mut_std=0.1).order[:2]) for k in range(10)}
    assert len(seen) > 1 and seen != {(0, 1)}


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


def test_cli_validates_options() -> None:
    base = ["--population", "6", "--elites", "4", "--seeds", "1", "--generations", "1", "--steps", "4", "--batch", "4"]
    assert es_main.main([*base, "--bench-top", "5"]) == 2  # --bench-top > --elites
    assert es_main.main([*base, "--bench-top", "0"]) == 2
    assert es_main.main([*base, "--bench-seeds", "0"]) == 2
    assert es_main.main([*base[:-2], "--steps", "0"]) == 2
    assert es_main.main([*base[:-2], "--batch", "0"]) == 2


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
