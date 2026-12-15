"""Replay sparse and reference world steps through a complete movement cycle."""

from dataclasses import replace

import jax
import pytest
from test_step_speed import _assert_same_tree
from test_world_step import CFG, _jitted_setup

from evolutionary_neural_networks.matter.agents.senses import sense_all
from evolutionary_neural_networks.matter.world import step_world


@pytest.mark.slow
def test_sparse_world_replay(chem, canonical_brain):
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
    sparse = runner(replace(CFG, move_capacity=64))
    full_state = sparse_state = start
    for tick in range(8):
        expected = reference(full_state, setup["stacked_g"])
        actual = sparse(sparse_state, setup["stacked_g"])
        _assert_same_tree(expected, actual, f"tick {tick}")
        full_state, sparse_state = expected[0], actual[0]
