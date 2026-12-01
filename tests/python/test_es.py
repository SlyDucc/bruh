"""Direct selection in the arena (es/), on CPU with a short arena. Needs JaxLife."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")

from evolutionary_neural_networks import snapshot  # noqa: E402
from evolutionary_neural_networks.es import __main__ as es_main  # noqa: E402
from evolutionary_neural_networks.es.search import ArenaSearch, rows, take, train_seeds  # noqa: E402
from evolutionary_neural_networks.world.config import food_world_config  # noqa: E402


@pytest.fixture(scope="module")
def search():
    return ArenaSearch(food_world_config(num_agents=16, map_size=16), "hebbian", steps=8, batch=4)


def test_train_seeds_are_new_and_not_benchmark_seeds() -> None:
    a, b = train_seeds(0, 4), train_seeds(1, 4)
    assert len(set(a + b)) == 8
    assert min(a) >= 1_000_000  # food-v1 uses seeds 0, 1, ... (keys SEED_OFFSET + seed)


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
    argv = ["--population", "4", "--elites", "2", "--seeds", "1", "--generations", "2", "--steps", "8"]
    argv += ["--batch", "4", "--bench-every", "1", "--bench-seeds", "2", "--bench-top", "2", "--out", str(out)]
    assert es_main.main(argv) == 0
    log = (out / "log.jsonl").read_text().splitlines()
    assert len(log) == 2 and '"skill_best"' in log[-1]
    data = snapshot.load_genomes(out / "genomes.npz")
    assert data["brain_types"] == ["hebbian"] and len(data["agents"]) == 2
    assert data["meta"]["generation"] == 1
    assert rows(data["genome_params"]["params"]["hebbian"]) == 2
    assert '"skill_top_learning_off"' in log[-1]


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
    args = es_main.parse_args(["--genomes", str(path), "--population", "5", "--mut-std", "0.1"])
    src = es_main.source_params(args)
    search = ArenaSearch(food_world_config(num_agents=16, map_size=16), "hebbian", steps=8, batch=4)
    pop, source = es_main.initial_population(args, search, jax.random.PRNGKey(0))
    assert source["count"] == 2 and rows(pop) == 5
    assert es_main.first_generation(args) == 2  # the earlier search ended with generation 1
    assert all(jax.tree.leaves(jax.tree.map(lambda a, b: np.allclose(a[:2], b), pop, src)))
    assert not all(jax.tree.leaves(jax.tree.map(lambda a, b: np.allclose(a[2:4], b), pop, src)))
