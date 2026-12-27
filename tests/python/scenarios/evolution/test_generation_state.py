"""Check what a generation passes to the next one: mutation keys, elite identities, capacity, and saved state."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.genome_io import save_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import ARCHITECTURES, matter_brain_config
from evolutionary_neural_networks.brains.registry import make_brain, make_mutator
from evolutionary_neural_networks.scenarios.evolution.capacity import Capacity
from evolutionary_neural_networks.scenarios.evolution.placement import population_order, slot_order
from evolutionary_neural_networks.scenarios.evolution.population import Evolution, load_population, population_state
from evolutionary_neural_networks.scenarios.evolution.selection import GenerationSelection, MemorySelection
from evolutionary_neural_networks.scenarios.runner.stage_runner import RunOptions
from evolutionary_neural_networks.scenarios.stage_common import random_population

ARGS = RunOptions(pop=4, seed=7, gens=5, elites=2, mut_std=0.1, eval_every=1)


def test_each_generation_mutates_with_its_own_key():
    def mutate(key, genome, std):
        return {"w": genome["w"] + std * rng.normal(key, (3,))}

    evolution = Evolution(ARGS, mutate, GenerationSelection())
    kids = [evolution.advance(gen, {"w": torch.zeros(4, 3)}, torch.arange(4))["w"][2:] for gen in range(3)]
    assert len(torch.cat(kids).unique(dim=0)) == 6


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_resume_replays_mutation_after_archive_sorts_the_genes(tmp_path, architecture):
    args = replace(ARGS, selection="memory")
    config = matter_brain_config(architecture=architecture)
    genomes = random_population(make_brain(config), args.pop, args.seed)
    memory = MemorySelection(args.elites)
    scores, _ = memory.observe([0.0, 1.0, 0.5, 0.25])
    state = population_state(1, 1, scores, memory)
    state["arguments"] = {"pop": args.pop, "seed": args.seed, "selection": "memory", "device": "cpu"}
    path = save_genome(tmp_path / "population.npz", genomes, config, state)

    expected = Evolution(args, make_mutator(config), memory).advance(1, genomes, scores)
    resumed = replace(args, resume_population=path)
    restored = MemorySelection(args.elites)
    gen, children = Evolution(resumed, make_mutator(config), restored).start(None)
    assert gen == 2
    assert restored.snapshot() == memory.snapshot()
    torch.testing.assert_close(children, expected, rtol=0, atol=0)


def test_identities_follow_the_elites():
    memory = MemorySelection(elites=2)
    memory.observe([0.1, 0.9, 0.2, 0.8])
    before = memory.population_identity()
    memory.advance([1, 3])
    after = memory.population_identity()
    assert after[:2] == (before[1], before[3])
    assert not set(after[2:]) & set(before)


def test_spawn_slots_change_with_the_generation_and_differ_from_the_population_order():
    slots = [slot_order(7, gen, 0, 16).tolist() for gen in range(3)]
    assert slots[0] != slots[1] != slots[2]
    assert all(slots[gen] != population_order(7, gen, 16).tolist() for gen in range(3))


@pytest.fixture(scope="module")
def saved():
    """Return `(genomes, config, state)` of a population after generation 1 in the memory mode."""
    config = matter_brain_config(hidden_max=2)
    memory = MemorySelection(elites=2)
    memory.observe([0.0, 1.0, 0.5, 0.25])
    state = population_state(1, 1, [0.0, 1.0, 0.5, 0.25], memory)
    arguments = {"pop": 4, "seed": 7, "elites": 2, "selection": "memory"}
    genomes = random_population(GrowingBrain(config), 4, 0)
    return genomes, config, {**state, "arguments": arguments}


def _load(tmp_path, genomes, config, state, start="resume_population"):
    path = save_genome(tmp_path / "population.npz", genomes, config, state)
    return load_population(path, replace(ARGS, selection="memory", **{start: path}))


def test_damaged_populations_do_not_start(tmp_path, saved):
    genomes, config, state = saved
    assert _load(tmp_path, *saved).state["gen"] == 1
    for scores in ([0.0, float("nan"), 0.5, 0.25], [0.0, 1.0]):
        with pytest.raises(ValueError, match="selection state"):
            _load(tmp_path, genomes, config, {**state, "fitness": scores})
    masked = {**genomes, "node_mask": genomes["node_mask"].clone()}
    masked["node_mask"][2, -1] = 0
    missing = {key: value for key, value in genomes.items() if key != "log_eta"}
    with pytest.raises(ValueError, match="Population leaves"):
        _load(tmp_path, missing, config, state, "init_population")
    short = {**genomes, "w0": genomes["w0"][:, :-1]}
    half = {**genomes, "w0": genomes["w0"].half()}
    for changed, message in ((masked, "masked output"), (short, "w0 must have shape"), (half, "dtype")):
        with pytest.raises(ValueError, match=message):
            _load(tmp_path, changed, config, state, "init_population")


def test_a_score_sum_above_its_count_is_refused():
    memory = MemorySelection(elites=1)
    memory.restore({"total": [2.0, 0.0], "count": [2, 0]}, 2)
    with pytest.raises(ValueError, match="selection scores"):
        memory.restore({"total": [2.1, 0.0], "count": [2, 0]}, 2)


def _capacity(state=None, start=None, **options):
    """Return a capacity tracker for a four-neuron brain, and the brains that it builds."""
    args = SimpleNamespace(auto_grow=True, growth_patience=2, sparse_synapses=True, resume_population=None)
    args.population = None if state is None else SimpleNamespace(state=state)
    vars(args).update({**options, **({start: "population.npz"} if start else {})})
    brains = []
    return Capacity(args, matter_brain_config(hidden_max=4), brains.append), brains


def _genomes(synapses):
    genomes = random_population(GrowingBrain(matter_brain_config(hidden_max=4)), 2, 0)
    mask = torch.zeros_like(genomes["conn_mask"])
    mask[:, -1, :synapses] = 1.0
    return {**genomes, "conn_mask": mask}


def test_growth_starts_a_new_count_of_full_generations():
    capacity, _brains = _capacity(sparse_synapses=False)
    genomes, widths = _genomes(16), []
    for _ in range(4):
        genomes = capacity.prepare(genomes)
        row = {"hidden_near_cap_frac": 1.0, "synapses_mean": 16.0}
        capacity.observe(row)
        widths.append(row["hidden_capacity"])
    assert widths == [4, 4, 6, 6]
    neurons, sources = 6 + 13, capacity.width
    assert sources == GrowingBrain(capacity.config).n_nodes
    assert row["synapse_density"] == pytest.approx(16 / (neurons * sources))


def test_four_fifths_of_full_brains_count_towards_growth():
    capacity, _brains = _capacity(sparse_synapses=False)
    capacity.prepare(_genomes(16))
    streaks = []
    for fraction in (0.8, 0.8, 0.79):
        capacity.observe({"hidden_near_cap_frac": fraction, "synapses_mean": 16.0})
        streaks.append(capacity.streak)
    assert streaks == [1, 2, 0]


def test_sparse_slots_never_shrink_within_a_run_or_its_continuation():
    state = {"capacity_streak": 1, "sparse_slots": 64}
    for start, first, streak in ((None, 32, 0), ("init_population", 32, 0), ("resume_population", 64, 1)):
        capacity, brains = _capacity(state if start else None, start)
        assert capacity.streak == streak
        for synapses in (32, 16):
            capacity.prepare(_genomes(synapses))
            assert capacity.slots == first
        assert [brain.slots for brain in brains] == [first]
