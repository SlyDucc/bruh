"""Direct selection in the arena (es/), on CPU with a short arena. Needs JaxLife."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from es_helpers import _cli_log_and_genome_setup

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")


from evolutionary_neural_networks import snapshot  # noqa: E402
from evolutionary_neural_networks.bench.arena import SEED_OFFSET  # noqa: E402
from evolutionary_neural_networks.es import __main__ as es_main  # noqa: E402
from evolutionary_neural_networks.es import runner as es_runner  # noqa: E402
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
    _cli_log_and_genome_setup(tmp_path, monkeypatch)


def test_cli_saves_best_validation_genomes_on_drop(tmp_path, monkeypatch) -> None:
    """genomes-best.npz retains the highest-validation generation even if a later generation scores lower."""
    monkeypatch.setattr(es_runner, "source_config", lambda args: food_world_config(num_agents=16, map_size=16))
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
