"""Replay the same agents with a native step and with actions, physics and body effects run separately."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.io import ARCHITECTURES, matter_brain_config
from evolutionary_neural_networks.brains.registry import make_brain
from sim.cells import Config
from sim.chemistry import compile_catalog


def replay(lower, cfg, *inputs):
    baseline = lower(replace(cfg, move_capacity=32))
    candidate = lower(cfg)
    assert "@sim_ticks" in baseline.as_text() and "@sim_step" not in baseline.as_text()
    assert "@sim_step" in candidate.as_text() and "@bruh_observe" in candidate.as_text()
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


@pytest.mark.parametrize(
    ("architecture", "ticks", "fluid"),
    [(name, 1, False) for name in ARCHITECTURES] + [("growing", 4, False), ("growing", 1, True)],
)
def test_agent_replay(architecture, ticks, fluid):
    from evolutionary_neural_networks.matter.world import WorldConfig, advance_world, init_world
    from evolutionary_neural_networks.matter.world.step import observe_world
    from evolutionary_neural_networks.scenarios.stage_common import random_population
    from evolutionary_neural_networks.viewer.matter_sim import build_demo_cells

    chem = compile_catalog()
    cfg = WorldConfig(grid=Config(16, 12, 16), max_agents=4, physics_ticks=ticks, fluid_flow=fluid)
    brain = make_brain(matter_brain_config(architecture=architecture))
    genomes = random_population(brain, cfg.max_agents, 0)
    states = []
    for seed in (1000, 1001):
        cells, spots = build_demo_cells(cfg.grid, chem, seed)
        spawn = spots[np.linspace(0, len(spots) - 1, cfg.max_agents).round().astype(int)]
        states.append(init_world(cfg, chem, brain, jax.random.PRNGKey(seed), spawn, cells))
    batch = jax.tree.map(lambda *a: jnp.stack(a), *states)

    def rollout(state, genes, config):
        def step(s, t):
            obs = observe_world(s, chem, config)
            after, food, logits, actions = advance_world(
                s, genes, chem, brain, config, rate_tick=t * ticks, record_events=True
            )
            return after, (obs, food, logits, actions, after.last_reward_delta, after.cells, after.bodies)

        return jax.lax.scan(step, state, jnp.arange(16, dtype=jnp.int32))

    def lower(config):
        run = jax.vmap(lambda s, g: rollout(s, g, config), (0, None))
        return jax.jit(run).lower(batch, genomes)

    result = replay(lower, cfg, batch, genomes)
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

    def lower(config):
        return make_stage3_rollout(chem, agent, config, 200).lower(*inputs)

    _, _, dug, wet, *_ = replay(lower, cfg, *inputs)
    assert dug.all() and wet.all()
