"""Check the seed streams, warm starts, metrics, and state builder that every stage shares."""

from types import SimpleNamespace
from weakref import ref

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.brains.registry import make_brain
from evolutionary_neural_networks.scenarios import stage_common
from evolutionary_neural_networks.scenarios.runner.stage_runner import initial_population
from evolutionary_neural_networks.scenarios.world import WorldConfig
from evolutionary_neural_networks.sim_adapter.agents.bodies import BodyConfig
from evolutionary_neural_networks.sim_adapter.cells import Config, initial_cells
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.tensors import tree_map, tree_stack


def _keys(keys):
    return {tuple(key.tolist()) for key in keys}


def test_each_generation_and_the_evaluation_draw_their_own_keys():
    train = [_keys(stage_common.train_keys(3, gen, 4)) for gen in range(5)]
    streams = [*train, _keys(stage_common.eval_keys(3, 4))]
    assert len(set().union(*streams)) == 6 * 4


@pytest.mark.parametrize(
    ("food", "control", "ratio"), [(6.0, 4.0, 1.5), (6.0, 0.0, float("inf")), (0.0, 0.0, 0.0), (0.0, 4.0, 0.0)]
)
def test_causal_ratio(food, control, ratio):
    assert stage_common.causal_ratio(food, control) == ratio


def test_capacity_metrics_count_only_the_hidden_neurons():
    genomes = {"node_mask": torch.ones((2, 5)), "conn_mask": torch.ones((2, 5, 7))}
    genomes["node_mask"][1, :3] = 0
    metrics = stage_common.capacity_metrics(genomes, h_max=3, n_out=2)
    assert (metrics["hidden_mean"], metrics["hidden_max"], metrics["hidden_near_cap_frac"]) == (1.5, 3.0, 0.5)
    assert metrics["synapses_max"] == 35
    assert "hidden_selected" not in metrics and "synapses_selected" not in metrics
    first = stage_common.capacity_metrics(genomes, h_max=3, n_out=2, selected=0)
    second = stage_common.capacity_metrics(genomes, h_max=3, n_out=2, selected=1)
    assert first == dict(metrics, hidden_selected=3, synapses_selected=35)
    assert second == dict(metrics, hidden_selected=0, synapses_selected=8)


def test_a_brain_is_near_its_cap_at_nine_tenths():
    genomes = {"node_mask": torch.ones((2, 12)), "conn_mask": torch.ones((2, 12, 14))}
    genomes["node_mask"][0, 0] = genomes["node_mask"][1, :2] = 0
    assert stage_common.capacity_metrics(genomes, h_max=10, n_out=2)["hidden_near_cap_frac"] == 0.5


def test_world_config_takes_every_world_option():
    args = SimpleNamespace(grid=(8, 10, 12), agents_per_world=3, physics_ticks=2, fluid_flow=True, eat_cost=0.5)
    config = stage_common.world_config(args)
    assert (config.grid.size_x, config.grid.size_y, config.grid.size_z) == (8, 10, 12)
    assert (config.max_agents, config.physics_ticks, config.fluid_flow) == (3, 2, True)
    assert config.body.eat_cost == 0.5


def test_the_body_takes_the_vision_and_eating_options():
    body = stage_common.sensing_body({"vision_rays": True, "vision_range": 9, "eat_cost": 0.5, "pop": 4})
    assert body == BodyConfig(vision_rays=True, vision_range=9, eat_cost=0.5)
    assert stage_common.sensing_body({"eat_cost": None}) == BodyConfig()


def test_state_builder_assigns_carries_and_keys_in_seed_major_order():
    class KeyBrain:
        def initialize_carry(self, key, obs):
            return {"seed": key, "empty": key.new_empty((0,))}

    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=2)
    chem = compile_catalog()
    cells = tree_stack([initial_cells(cfg.grid, chem) for _ in range(2)])
    keys = rng.split(rng.key(127))
    spawn = torch.tensor([[[2, 1, 2], [2, 1, 4]], [[3, 1, 2], [3, 1, 4]]], dtype=torch.int32)
    states = stage_common.build_batched_states(cfg, chem, KeyBrain(), cells, spawn, keys, groups=3)
    assert torch.equal(states.bodies.pos, spawn.repeat_interleave(3, dim=0))
    assert states.brain_carry["empty"].shape == (6, 2, 0)
    for index, seed in enumerate(keys):
        carry, world = rng.split(seed)
        rows = slice(index * 3, (index + 1) * 3)
        assert torch.equal(states.key[rows], rng.split(world, 3))
        assert torch.equal(states.brain_carry["seed"][rows], rng.split(carry, 6).reshape(3, 2, 2))


def test_state_builder_uses_the_current_catalog_without_holding_old_tables(monkeypatch):
    def air_temperature(cfg, chem, brain, keys, **kwargs):
        return chem.start_temp[chem.names.index("air")].expand(len(keys))

    monkeypatch.setattr(stage_common, "init_world", air_temperature)
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=1)
    base = compile_catalog()
    cells = tree_stack([initial_cells(cfg.grid, base)] * 2)
    brain, extras = object(), (torch.zeros((2, 1, 3)), rng.split(rng.key(127)), 1)
    previous = []
    for names, temp in ((base.names, 15.0), (base.names, 33.0), (base.names[::-1], 51.0)):
        temperatures = base.start_temp.clone()
        temperatures[names.index("air")] = temp
        chem = base.replace(names=names, start_temp=temperatures)
        previous.append(ref(chem))
        states = stage_common.build_batched_states(cfg, chem, brain, cells, *extras)
        np.testing.assert_array_equal(states, [temp, temp])
    del chem
    assert all(item() is None for item in previous)


def test_population_initializers_keep_instance_overrides():
    growing = GrowingBrain(matter_brain_config(hidden_max=2, init_conns=16))
    growing.init_conns = 1
    genomes = stage_common.random_population(growing, 2, 7)
    np.testing.assert_array_equal(genomes["conn_mask"].sum(axis=(1, 2)), [1, 1])
    sequence = make_brain(matter_brain_config(architecture="gru"))
    sequence.init = lambda rng, carry, obs: {"marker": torch.tensor(17, dtype=torch.int32)}
    np.testing.assert_array_equal(stage_common.random_population(sequence, 2, 7)["marker"], [17, 17])


def test_warm_start_mutates_by_the_given_size_and_run_seed():
    brain = GrowingBrain(matter_brain_config(hidden_max=2))
    genome = {"w": torch.zeros(3)}

    def mutate(key, genome, std):
        return {"w": genome["w"] + std * rng.normal(key, (3,))}

    def start(seed, std):
        return np.asarray(initial_population(brain, genome, 4, seed, mutate, std)["w"])

    base = start(1, 0.1)
    assert not base[0].any() and base[1:].all()
    np.testing.assert_allclose(start(1, 0.3), 3 * base, rtol=1e-5)
    assert not np.any(start(2, 0.1)[1:] == base[1:])


def test_mixed_start_appends_fresh_genomes_from_their_own_stream():
    brain = GrowingBrain(matter_brain_config(hidden_max=2))
    fresh = stage_common.random_population(brain, 4, 5)
    genome = tree_map(lambda x: x[0], fresh)
    mixed = initial_population(brain, genome, 4, 5, lambda key, g, std: g, 0.1, mix_fresh_frac=0.5)
    assert torch.equal(mixed["w0"][:2], torch.stack([genome["w0"]] * 2))
    assert not (mixed["w0"][2:, None] == fresh["w0"][None]).all(dim=(2, 3)).any()
    assert not torch.equal(mixed["w0"][2], mixed["w0"][3])


def test_chunked_outputs_keep_seed_group_and_agent_order_through_a_partial_batch():
    grouped = stage_common.grouped({"tag": torch.arange(6)}, groups=3, agents=2)
    genomes = stage_common.repeat_seeds(grouped, seeds=2)
    seeds = torch.tensor([10, 10, 10, 20, 20, 20])
    widths = []

    def rollout(genomes, worlds):
        widths.append(len(worlds))
        return genomes["tag"] + worlds[:, None], worlds

    tags, ids = stage_common.run_chunked(rollout, (genomes, seeds), max_worlds=4)
    assert widths == [4, 2]
    assert tags.dtype == ids.dtype == np.float32
    np.testing.assert_array_equal(tags, [[10, 11], [12, 13], [14, 15], [20, 21], [22, 23], [24, 25]])
    np.testing.assert_array_equal(ids, [10, 10, 10, 20, 20, 20])


def test_paired_rollout_duplicates_states_and_extras_for_the_two_genome_sets():
    states = {"seed": torch.tensor([11, 21])}
    extras = (torch.tensor([100, 200]),)

    def rollout(states, genomes, extra):
        return states["seed"] + extra, genomes

    a, b = stage_common.run_paired(rollout, states, torch.tensor([1, 2]), torch.tensor([3, 4]), extras)
    assert torch.equal(a[0], b[0]) and a[0].tolist() == [111, 221]
    assert a[1].tolist() == [1, 2]
    assert b[1].tolist() == [3, 4]
