"""Compare native and reference physics with the real agent loop."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sim import native
from sim.cells import Config
from sim.chemistry import compile_catalog


def replay(lower, *inputs):
    with native.reference():
        baseline = lower()
    candidate = lower()
    for operation in ("sim_step", "bruh_observe"):
        assert operation in candidate.as_text() and operation not in baseline.as_text()
    assert "xla_python" not in candidate.as_text()
    # Timing-based GPU autotuning can select different arithmetic for the same brain update.
    # Fix the compiler choice on both sides of this byte comparison. Training keeps its usual settings.
    options = {"xla_gpu_autotune_level": 0} if jax.default_backend() == "gpu" else None
    reference = baseline.compile(compiler_options=options)(*inputs)
    result = candidate.compile(compiler_options=options)(*inputs)
    assert jax.tree.structure(reference) == jax.tree.structure(result)
    for (path, a), b in zip(jax.tree.leaves_with_path(result), jax.tree.leaves(reference), strict=True):
        left, right = np.asarray(a), np.asarray(b)
        assert left.shape == right.shape and left.dtype == right.dtype, path
        assert left.tobytes() == right.tobytes(), jax.tree_util.keystr(path)
    return result


@pytest.mark.parametrize(("ticks", "fluid"), [(1, False), (4, False), (1, True)])
def test_agent_replay(ticks, fluid):
    from evolutionary_neural_networks.brains.growing import GrowingBrain
    from evolutionary_neural_networks.brains.io import matter_brain_config
    from evolutionary_neural_networks.matter.world import WorldConfig, advance_world, init_world
    from evolutionary_neural_networks.matter.world.step import observe_world
    from evolutionary_neural_networks.scenarios.stage_common import random_population
    from evolutionary_neural_networks.viewer.matter_sim import build_demo_cells

    chem = compile_catalog()
    cfg = WorldConfig(grid=Config(16, 12, 16), max_agents=4, physics_ticks=ticks, fluid_flow=fluid)
    brain = GrowingBrain(matter_brain_config())
    genomes = random_population(brain, cfg.max_agents, 0)
    states = []
    for seed in (1000, 1001):
        cells, spots = build_demo_cells(cfg.grid, chem, seed)
        spawn = spots[np.linspace(0, len(spots) - 1, cfg.max_agents).round().astype(int)]
        states.append(init_world(cfg, chem, brain, jax.random.PRNGKey(seed), spawn, cells))
    batch = jax.tree.map(lambda *a: jnp.stack(a), *states)

    def rollout(state, genes):
        def step(s, t):
            obs = observe_world(s, chem, cfg)
            after, food, logits, actions = advance_world(
                s, genes, chem, brain, cfg, rate_tick=t * ticks, record_events=True
            )
            return after, (obs, food, logits, actions, after.last_reward_delta)

        return jax.lax.scan(step, state, jnp.arange(16, dtype=jnp.int32))

    def lower():
        return jax.jit(jax.vmap(rollout, (0, None))).lower(batch, genomes)

    result = replay(lower, batch, genomes)
    np.testing.assert_array_equal(result[0].tick, [16 * ticks, 16 * ticks])


def test_scripted_irrigation():
    """Compare food, survival, digging, flooding, planting and growth over 800 ticks."""
    from evolutionary_neural_networks.matter.scripted import ChainAgent
    from evolutionary_neural_networks.matter.world import WorldConfig, init_world
    from evolutionary_neural_networks.scenarios.tasks.stage3 import build_stage3_cells, make_stage3_rollout

    agent = ChainAgent()
    chem = compile_catalog()
    cfg = WorldConfig(grid=Config(16, 10, 16), max_agents=1, physics_ticks=4)
    rooms = []
    for side in range(4):
        cells, spawn, masks = build_stage3_cells(cfg.grid, chem, seed=50000 + side, side=side)
        state = init_world(cfg, chem, agent, jax.random.PRNGKey(side), spawn_pos=spawn, cells=cells)
        rooms.append((state, masks["berm_mask"], masks["terrace_mask"]))
    states, berms, terraces = jax.tree.map(lambda *xs: jnp.stack(xs), *rooms)
    genes = jax.tree.map(lambda a: jnp.broadcast_to(a, (4, 1, *a.shape)), agent.default_params())
    inputs = states, genes, berms, terraces

    def lower():
        return make_stage3_rollout(chem, agent, cfg, 200).lower(*inputs)

    replay(lower, *inputs)
