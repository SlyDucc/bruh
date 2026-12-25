"""Rollouts with the brains and the Rust world in two programs (ADR 0037)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.world import SplitRollout, WorldConfig, init_world, run_steps
from evolutionary_neural_networks.scenarios.runner.chunked_rollout import ChunkedRollout
from evolutionary_neural_networks.scenarios.stage_common import random_population

WORLDS, AGENTS, STEPS = 3, 2, 6


@pytest.fixture(scope="module")
def batch(chem):
    config = WorldConfig(grid=Config(12, 8, 12), max_agents=AGENTS, physics_ticks=2, rust_physics=True)
    brain = GrowingBrain(matter_brain_config())
    worlds = [init_world(config, chem, brain, jax.random.PRNGKey(seed)) for seed in range(WORLDS)]
    states = jax.tree.map(lambda *leaves: jnp.stack(leaves), *worlds)
    # The last world starves, so that a chunked rollout drops it.
    energy = states.bodies.energy.at[-1].set(0.0)
    states = states.replace(bodies=states.bodies.replace(energy=energy, health=states.bodies.health.at[-1].set(5.0)))
    genomes = jax.tree.map(
        lambda leaf: leaf.reshape(WORLDS, AGENTS, *leaf.shape[1:]), random_population(brain, WORLDS * AGENTS, 0)
    )
    return config, brain, states, genomes


def test_a_split_rollout_matches_run_steps(chem, batch) -> None:
    config, brain, states, genomes = batch
    run = jax.jit(jax.vmap(lambda state, genome: run_steps(state, genome, chem, brain, config, STEPS, 4)))
    expected = run(states, genomes)
    # The last device is a second one where JAX has several.
    actual = SplitRollout(chem, brain, config, jax.devices()[-1]).run(states, genomes, STEPS, 4)
    paths = jax.tree_util.tree_leaves_with_path(expected)
    for (path, want), got in zip(paths, jax.tree.leaves(actual), strict=True):
        got, want = (np.asarray(value.astype(jnp.float32)) for value in (got, want))
        np.testing.assert_allclose(got, want, atol=1e-5, rtol=1e-5, err_msg=jax.tree_util.keystr(path))


def test_a_chunked_rollout_drops_dead_worlds_with_split_devices(chem, batch) -> None:
    config, brain, states, genomes = batch
    whole, split = (ChunkedRollout(chem, config, STEPS, chunk_steps=2, compact_sizes=(2,)) for _ in range(2))
    split._splits = True
    results = [rollout.food_alive(brain, states, genomes) for rollout in (whole, split)]
    for want, got in zip(*results, strict=True):
        np.testing.assert_allclose(got, want, atol=1e-4)
    assert split.steps_run == whole.steps_run < WORLDS * STEPS
