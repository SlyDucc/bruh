"""Check the seed streams, warm starts, metrics, and state builder that every stage shares."""

from types import SimpleNamespace
from weakref import ref

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.brains.registry import make_brain
from evolutionary_neural_networks.matter.agents.bodies import BodyConfig
from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.world import WorldConfig
from evolutionary_neural_networks.scenarios import stage_common
from evolutionary_neural_networks.scenarios.runner.stage_runner import initial_population


def _keys(keys):
    return {tuple(np.asarray(key).tolist()) for key in keys}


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
    genomes = {"node_mask": np.ones((2, 5)), "conn_mask": np.ones((2, 5, 7))}
    genomes["node_mask"][1, :3] = 0
    metrics = stage_common.capacity_metrics(genomes, h_max=3, n_out=2)
    assert (metrics["hidden_mean"], metrics["hidden_max"], metrics["hidden_near_cap_frac"]) == (1.5, 3.0, 0.5)
    assert metrics["synapses_max"] == 35


def test_a_brain_is_near_its_cap_at_nine_tenths():
    genomes = {"node_mask": np.ones((2, 12)), "conn_mask": np.ones((2, 12, 14))}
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


def test_state_builder_follows_the_chemistry(monkeypatch):
    """The builder cache must not hand the worlds of one chemistry to another with the same brain and config."""
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=1)
    monkeypatch.setattr(stage_common, "_BATCH_BUILDERS", {})
    monkeypatch.setattr(stage_common, "init_world", lambda cfg, chem, *args, **kwargs: jnp.float32(chem.value))
    cells = jax.tree.map(lambda x: jnp.stack([x, x]), initial_cells(cfg.grid, compile_catalog()))
    brain, extras = object(), (jnp.zeros((2, 1, 3)), jnp.zeros((2, 2)), 1)
    chems = [SimpleNamespace(value=value) for value in (1.0, 2.0)]
    for chem in chems:
        states = stage_common.build_batched_states(cfg, chem, brain, cells, *extras)
        np.testing.assert_array_equal(states, [chem.value] * 2)


def test_state_builder_reuses_catalog_layout_without_holding_old_tables(monkeypatch):
    def air_temperature(cfg, chem, *args, **kwargs):
        return chem.start_temp[chem.names.index("air")]

    cache = {}
    monkeypatch.setattr(stage_common, "_BATCH_BUILDERS", cache)
    monkeypatch.setattr(stage_common, "init_world", air_temperature)
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=1)
    base = compile_catalog()
    cells = jax.tree.map(lambda x: x[None], initial_cells(cfg.grid, base))
    brain, extras = object(), (jnp.zeros((1, 1, 3)), jnp.zeros((1, 2)), 1)
    previous = []
    for names, temp in ((base.names, 15.0), (base.names, 33.0), (base.names[::-1], 51.0)):
        chem = base.replace(names=names, start_temp=base.start_temp.at[names.index("air")].set(temp))
        previous.append(ref(chem))
        states = stage_common.build_batched_states(cfg, chem, brain, cells, *extras)
        np.testing.assert_array_equal(states, [temp])
    del chem
    assert len(cache) == 2
    assert all(item() is None for item in previous)


def test_population_initializers_keep_instance_overrides():
    growing = GrowingBrain(matter_brain_config(hidden_max=2, init_conns=16))
    growing.init_conns = 1
    genomes = stage_common.random_population(growing, 2, 7)
    np.testing.assert_array_equal(genomes["conn_mask"].sum(axis=(1, 2)), [1, 1])
    sequence = make_brain(matter_brain_config(architecture="gru"))
    sequence.init = lambda rng, carry, obs: {"marker": jnp.int32(17)}
    np.testing.assert_array_equal(stage_common.random_population(sequence, 2, 7)["marker"], [17, 17])


def test_warm_start_mutates_by_the_given_size_and_run_seed():
    brain = GrowingBrain(matter_brain_config(hidden_max=2))
    genome = {"w": jnp.zeros(3)}

    def mutate(key, genome, std):
        return {"w": genome["w"] + std * jax.random.normal(key, (3,))}

    def start(seed, std):
        return np.asarray(initial_population(brain, genome, 4, seed, mutate, std)["w"])

    base = start(1, 0.1)
    assert not base[0].any() and base[1:].all()
    np.testing.assert_allclose(start(1, 0.3), 3 * base, rtol=1e-5)
    assert not np.any(start(2, 0.1)[1:] == base[1:])


def test_mixed_start_appends_fresh_genomes_from_their_own_stream():
    brain = GrowingBrain(matter_brain_config(hidden_max=2))
    fresh = stage_common.random_population(brain, 4, 5)
    genome = jax.tree.map(lambda x: x[0], fresh)
    mixed = initial_population(brain, genome, 4, 5, lambda key, g, std: g, 0.1, mix_fresh_frac=0.5)
    np.testing.assert_array_equal(mixed["w0"][:2], np.stack([genome["w0"]] * 2))
    assert not (np.asarray(mixed["w0"][2:, None]) == np.asarray(fresh["w0"][None])).all(axis=(2, 3)).any()
    assert not np.array_equal(mixed["w0"][2], mixed["w0"][3])
