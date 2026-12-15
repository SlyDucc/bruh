"""Replay sparse and reference world steps through a complete movement cycle."""

from dataclasses import replace

import jax
import pytest
from test_step_speed import _assert_same_tree
from test_world_step import CFG, _jitted_setup

from evolutionary_neural_networks.matter.agents.senses import sense_all
from evolutionary_neural_networks.matter.world import step_world


@pytest.mark.slow
@pytest.mark.parametrize("capacity", [64, 1], ids=["sparse", "overflow"])
def test_sparse_world_replay(chem, canonical_brain, capacity):
    """Compare observations, action events, reward metrics and every state leaf after each tick."""
    setup = _jitted_setup(chem, canonical_brain, CFG)
    start = setup["stacked_s"]
    material = start.cells.material.at[1, 2:5, 5, 2:5].set(chem.names.index("water"))
    start = start.replace(cells=start.cells.replace(material=material))

    def runner(config):
        def step(state, genomes):
            obs = sense_all(state.cells, state.bodies, chem, config.body)
            following, metrics = step_world(state, genomes, chem, canonical_brain, config, record_events=True)
            return following, metrics, obs

        return jax.jit(jax.vmap(step))

    reference = runner(CFG)
    sparse = runner(replace(CFG, move_capacity=capacity))
    full_state = sparse_state = start
    full_reward = sparse_reward = 0
    for tick in range(8):
        expected = reference(full_state, setup["stacked_g"])
        actual = sparse(sparse_state, setup["stacked_g"])
        _assert_same_tree(expected, actual, f"tick {tick}")
        full_state, sparse_state = expected[0], actual[0]
        full_reward = full_reward + expected[1]["reward_delta"]
        sparse_reward = sparse_reward + actual[1]["reward_delta"]
        _assert_same_tree(
            full_reward + full_state.bodies.energy,
            sparse_reward + sparse_state.bodies.energy,
            f"fitness at tick {tick}",
        )
