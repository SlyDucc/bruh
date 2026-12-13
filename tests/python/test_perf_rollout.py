"""Parity tests for perf-1 traced spawns and batched state building.

The sequential reference below is a frozen copy of the legacy per-seed
stage builder (static spawn tuple, per-seed jit). The batched builder
must match it leaf-for-leaf exactly.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.io import BrainAction
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.world import WorldConfig, init_world, reset_bodies
from evolutionary_neural_networks.scenarios.stage3 import build_stage3_cells
from evolutionary_neural_networks.scenarios.stage_common import build_batched_states

CATALOG_DIR = Path(__file__).resolve().parents[2] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
GRID = Config(12, 8, 12)


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog(CATALOG_DIR)


@pytest.fixture(scope="module")
def seed_inputs(chem: Chemistry):
    """Return the two-seed cells, spawns, and keys shared by both group cases.

    `build_stage3_cells` is seeded per seed and side, so both
    parametrizations already built these exact inputs; sharing the
    module-scoped build keeps the bit-for-bit comparison unchanged.
    """
    keys = jax.random.split(jax.random.PRNGKey(7), 2)
    cells_list, spawns = [], []
    for i in range(2):
        cells, spawn, _meta = build_stage3_cells(GRID, chem, seed=11 + i, side=i % 4)
        cells_list.append(cells)
        spawns.append(spawn)
    cells_batch = jax.tree.map(lambda *xs: jnp.stack(xs), *cells_list)
    spawn_batch = jnp.asarray(np.concatenate(spawns, axis=0), jnp.int32).reshape(2, 1, 3)
    return keys, cells_list, spawns, cells_batch, spawn_batch


class _StubBrain:
    """Deterministic brain whose carry is its split key."""

    def initialize_carry(self, key, obs=None):
        return {"key": key}

    def default_params(self) -> dict:
        return {}

    def apply(self, params, carry, obs):
        return BrainAction(logits=jnp.zeros((13,), jnp.float32)), carry


def _legacy_build(cfg, chem, brain, cells, spawn_tuple, key, groups: int):
    """Frozen copy of the pre-perf per-seed builder logic."""
    base = init_world(cfg, chem, brain, key, spawn_pos=np.asarray(spawn_tuple), cells=cells)
    agents = int(cfg.max_agents)
    if groups == 1:
        return jax.tree.map(lambda x: jnp.broadcast_to(x, (1,) + x.shape), base)
    key_a, key_b = jax.random.split(key)
    carry_keys = jax.random.split(key_a, groups * agents).reshape(groups, agents, 2)
    carries = jax.vmap(lambda kk: jax.vmap(lambda k: brain.initialize_carry(k, None))(kk))(carry_keys)
    states = jax.tree.map(lambda x: jnp.broadcast_to(x, (groups,) + x.shape), base)
    return states.replace(brain_carry=carries, key=jax.random.split(key_b, groups))


def _assert_same(a, b) -> None:
    """Assert two pytrees have exactly equal leaves."""
    leaves_a = jax.tree.leaves(a)
    leaves_b = jax.tree.leaves(b)
    assert len(leaves_a) == len(leaves_b)
    for leaf_a, leaf_b in zip(leaves_a, leaves_b, strict=True):
        assert np.array_equal(np.asarray(leaf_a), np.asarray(leaf_b))


def test_traced_spawn_init_and_reset_match_eager(chem: Chemistry) -> None:
    """Jitted init_world/reset_bodies with traced spawn match the eager path."""
    cfg = WorldConfig(grid=GRID, max_agents=1, physics_ticks=1)
    brain = _StubBrain()
    cells, spawn, _meta = build_stage3_cells(GRID, chem, seed=5, side=0)
    key = jax.random.PRNGKey(3)
    eager = init_world(cfg, chem, brain, key, spawn_pos=np.asarray(spawn), cells=cells)

    @jax.jit
    def make(cells_, spawn_, key_):
        return init_world(cfg, chem, brain, key_, spawn_pos=spawn_, cells=cells_)

    traced = make(cells, jnp.asarray(spawn, jnp.int32), key)
    _assert_same(traced, eager)

    @jax.jit
    def reset(state, spawn_, key_):
        return reset_bodies(state, cfg, chem, brain, key_, spawn_pos=spawn_)

    eager_reset = reset_bodies(eager, cfg, chem, brain, jax.random.PRNGKey(9), spawn_pos=np.asarray(spawn))
    traced_reset = reset(eager, jnp.asarray(spawn, jnp.int32), jax.random.PRNGKey(9))
    _assert_same(traced_reset, eager_reset)


@pytest.mark.parametrize("groups", (1, 3))
def test_build_batched_states_matches_sequential_reference(chem: Chemistry, groups: int, seed_inputs) -> None:
    """Batched building matches the frozen per-seed builder bit-for-bit."""
    cfg = WorldConfig(grid=GRID, max_agents=1, physics_ticks=1)
    brain = _StubBrain()
    keys, cells_list, spawns, cells_batch, spawn_batch = seed_inputs
    legacy = [
        _legacy_build(cfg, chem, brain, cells_list[i], tuple(map(tuple, spawns[i].tolist())), keys[i], groups)
        for i in range(2)
    ]
    expected = jax.tree.map(lambda *xs: jnp.stack(xs), *legacy)
    expected_flat = jax.tree.map(lambda x: x.reshape((2 * groups,) + x.shape[2:]), expected)
    batched = build_batched_states(cfg, chem, brain, cells_batch, spawn_batch, keys, groups)
    _assert_same(batched, expected_flat)
