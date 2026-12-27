"""Check the elites, children and random streams on small populations."""

import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.scenarios.evolution.evolve import evolve_population


def _tiny_pop():
    w, b = rng.split(rng.key(7))
    genomes = {"w": rng.normal(w, (8, 4)), "b": rng.normal(b, (8,))}
    fitness = torch.tensor([0.0, 10.0, 2.0, 9.0, 1.0, 3.0, 4.0, 5.0])
    return genomes, fitness


def test_elites_unchanged_bit_for_bit():
    genomes, fitness = _tiny_pop()
    out = evolve_population(genomes, fitness, rng.key(0), elites=2, mut_std=0.05)
    for leaf in ("w", "b"):
        assert torch.equal(out[leaf][:2], genomes[leaf][[1, 3]])


def test_children_mutated_and_structure_preserved():
    genomes, fitness = _tiny_pop()
    out = evolve_population(genomes, fitness, rng.key(0), elites=2, mut_std=0.05)
    assert out.keys() == genomes.keys()
    assert out["w"].shape == (8, 4)
    assert out["b"].shape == (8,)
    elite_rows = genomes["w"][[1, 3]]
    for row in out["w"][2:]:
        assert not any(torch.equal(row, elite) for elite in elite_rows)


def test_deterministic_for_same_key():
    genomes, fitness = _tiny_pop()
    first = evolve_population(genomes, fitness, rng.key(3), elites=2, mut_std=0.05)
    again = evolve_population(genomes, fitness, rng.key(3), elites=2, mut_std=0.05)
    other = evolve_population(genomes, fitness, rng.key(4), elites=2, mut_std=0.05)
    for name in genomes:
        assert torch.equal(first[name], again[name])
    assert not torch.equal(first["w"][2:], other["w"][2:])


def test_sorted_archive_keys_keep_the_same_mutation_draws():
    genomes, fitness = _tiny_pop()
    restored = dict(sorted(genomes.items()))
    first = evolve_population({"net": genomes}, fitness, rng.key(3), elites=2, mut_std=0.05)
    again = evolve_population({"net": restored}, fitness, rng.key(3), elites=2, mut_std=0.05)
    for name in genomes:
        assert torch.equal(first["net"][name], again["net"][name])


def test_all_elites_keeps_every_genome():
    genomes, fitness = _tiny_pop()
    out = evolve_population(genomes, fitness, rng.key(0), elites=8, mut_std=0.05)
    order = [1, 3, 7, 6, 5, 2, 4, 0]
    assert torch.equal(out["w"], genomes["w"][order])


def test_bad_elites_and_fitness_shape_raise():
    genomes, fitness = _tiny_pop()
    with pytest.raises(ValueError, match="elites"):
        evolve_population(genomes, fitness, rng.key(0), elites=0, mut_std=0.05)
    with pytest.raises(ValueError, match="elites"):
        evolve_population(genomes, fitness, rng.key(0), elites=9, mut_std=0.05)
    with pytest.raises(ValueError, match="fitness shape"):
        evolve_population(genomes, fitness[:4], rng.key(0), elites=2, mut_std=0.05)
