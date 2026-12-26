"""Replay sparse and reference world steps through a complete movement cycle.

For GPU replay use JAX_PLATFORMS=cuda,cpu so the host can receive branch callbacks.
"""

from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest
from _schedule_helpers import _assert_same_tree
from test_world_step import CFG, _jitted_setup

from evolutionary_neural_networks.matter.agents.senses import sense_all
from evolutionary_neural_networks.matter.world import init_world, resolve_step, step_world
from sim import step as physics_step


@pytest.mark.parametrize(
    ("capacity", "cuda_passes", "error"),
    [(0, (), "capacity must be positive"), (1, ("move",), "mutually exclusive"), (None, ("unknown",), "Unknown CUDA")],
)
def test_world_rejects_invalid_passes(chem, canonical_logit_brain, capacity, cuda_passes, error):
    state = init_world(CFG, chem, canonical_logit_brain, jax.random.PRNGKey(0))
    config = replace(CFG, move_capacity=capacity, cuda_passes=cuda_passes)
    with pytest.raises(ValueError, match=error):
        resolve_step(state, jnp.zeros((CFG.max_agents, 13), jnp.float32), state.brain_carry, chem, config)


@pytest.mark.slow
@pytest.mark.parametrize(("capacity", "branch"), [(128, "selected"), (64, "mixed"), (1, "fallback")])
def test_sparse_world_replay(chem, canonical_brain, capacity, branch, monkeypatch):
    calls = []
    sparse_move = physics_step.sparse_move_batch

    def observe(*args, **kwargs):
        result, fallback = sparse_move(*args, **kwargs)
        # A trace sees both branches. Read the device's decision once per movement tick.
        jax.debug.callback(lambda flag: calls.append("fallback" if flag else "selected"), fallback, ordered=True)
        return result, fallback

    monkeypatch.setattr(physics_step, "sparse_move_batch", observe)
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
    jax.effects_barrier()
    assert len(calls) == 8
    expected_branches = {"selected", "fallback"} if branch == "mixed" else {branch}
    assert set(calls) == expected_branches
