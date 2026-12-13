"""Tests for the scenarios package: population evolution on tiny pytrees."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.scenarios.evolve import evolve_population

pytestmark = pytest.mark.xdist_group("passes")


def _tiny_pop():
    """An (8, 4) population with a bias leaf, and fitness with a known top two."""
    rng = np.random.default_rng(7)
    genomes = {"w": rng.normal(size=(8, 4)).astype(np.float32), "b": rng.normal(size=(8,)).astype(np.float32)}
    fitness = jnp.asarray([0.0, 10.0, 2.0, 9.0, 1.0, 3.0, 4.0, 5.0], dtype=jnp.float32)
    return genomes, fitness


def test_elites_unchanged_bit_for_bit():
    genomes, fitness = _tiny_pop()
    out = evolve_population(genomes, fitness, jax.random.PRNGKey(0), elites=2, mut_std=0.05)
    for leaf in ("w", "b"):
        assert np.array_equal(np.asarray(out[leaf][:2]), genomes[leaf][[1, 3]])


def test_children_mutated_and_structure_preserved():
    genomes, fitness = _tiny_pop()
    out = evolve_population(genomes, fitness, jax.random.PRNGKey(0), elites=2, mut_std=0.05)
    assert jax.tree.structure(out) == jax.tree.structure(genomes)
    assert out["w"].shape == (8, 4)
    assert out["b"].shape == (8,)
    kids = np.asarray(out["w"][2:])
    elite_rows = genomes["w"][[1, 3]]
    for row in kids:
        assert not any(np.array_equal(row, elite) for elite in elite_rows)


def test_deterministic_for_same_key():
    genomes, fitness = _tiny_pop()
    first = evolve_population(genomes, fitness, jax.random.PRNGKey(3), elites=2, mut_std=0.05)
    again = evolve_population(genomes, fitness, jax.random.PRNGKey(3), elites=2, mut_std=0.05)
    other = evolve_population(genomes, fitness, jax.random.PRNGKey(4), elites=2, mut_std=0.05)
    for a, b in zip(jax.tree.leaves(first), jax.tree.leaves(again), strict=True):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    assert not np.array_equal(np.asarray(first["w"][2:]), np.asarray(other["w"][2:]))


def test_all_elites_keeps_every_genome():
    genomes, fitness = _tiny_pop()
    out = evolve_population(genomes, fitness, jax.random.PRNGKey(0), elites=8, mut_std=0.05)
    order = [1, 3, 7, 6, 5, 2, 4, 0]
    assert np.array_equal(np.asarray(out["w"]), genomes["w"][order])


def test_bad_elites_and_fitness_shape_raise():
    genomes, fitness = _tiny_pop()
    with pytest.raises(ValueError, match="elites"):
        evolve_population(genomes, fitness, jax.random.PRNGKey(0), elites=0, mut_std=0.05)
    with pytest.raises(ValueError, match="elites"):
        evolve_population(genomes, fitness, jax.random.PRNGKey(0), elites=9, mut_std=0.05)
    with pytest.raises(ValueError, match="fitness shape"):
        evolve_population(genomes, fitness[:4], jax.random.PRNGKey(0), elites=2, mut_std=0.05)
