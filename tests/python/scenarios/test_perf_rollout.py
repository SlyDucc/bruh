"""Parity tests for traced spawns and batched state building.

The sequential reference below is a frozen copy of the per-seed stage builder (static spawn tuple, per-seed jit). The
batched builder must match it leaf-for-leaf exactly.
"""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.io import BrainAction
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.world import WorldConfig, init_world, reset_bodies
from evolutionary_neural_networks.scenarios import stage_common
from evolutionary_neural_networks.scenarios.stage_common import build_batched_states
from evolutionary_neural_networks.scenarios.tasks.stage3 import build_stage3_cells

GRID = Config(12, 8, 12)


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog()


@pytest.fixture(scope="module")
def seed_inputs(chem: Chemistry):
    """Return the two-seed cells, spawns, and keys shared by both group cases."""
    keys = jax.random.split(jax.random.PRNGKey(7), 2)
    cells_list, spawns = [], []
    for i in range(2):
        cells, spawn, _meta = build_stage3_cells(GRID, chem, seed=11 + i, side=i % 4)
        cells_list.append(cells)
        spawns.append(spawn)
    cells_batch = _numpy_stack(*cells_list)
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


def _numpy_stack(*trees):
    """Stack same-shaped pytrees leaf-wise in numpy, then transfer each leaf to jax once."""
    return jax.tree.map(lambda *xs: jnp.asarray(np.stack([np.asarray(x) for x in xs])), *trees)


def _legacy_builder(cfg, chem, brain, groups: int):
    """One jit of the frozen per-seed builder for one group count (per-seed `init_world`, broadcast or vmap stub
    carries).
    """

    @jax.jit
    def build(cells_, spawn_, key_):
        base = init_world(cfg, chem, brain, key_, spawn_pos=spawn_, cells=cells_)
        agents = int(cfg.max_agents)
        if groups == 1:
            return jax.tree.map(lambda x: jnp.broadcast_to(x, (1,) + x.shape), base)
        key_a, key_b = jax.random.split(key_)
        carry_keys = jax.random.split(key_a, groups * agents).reshape(groups, agents, 2)
        carries = jax.vmap(lambda kk: jax.vmap(lambda k: brain.initialize_carry(k, None))(kk))(carry_keys)
        states = jax.tree.map(lambda x: jnp.broadcast_to(x, (groups,) + x.shape), base)
        return states.replace(brain_carry=carries, key=jax.random.split(key_b, groups))

    return build


def _assert_same(a, b) -> None:
    leaves_a = jax.tree.leaves(a)
    leaves_b = jax.tree.leaves(b)
    assert len(leaves_a) == len(leaves_b)
    for leaf_a, leaf_b in zip(leaves_a, leaves_b, strict=True):
        assert np.array_equal(np.asarray(leaf_a), np.asarray(leaf_b))


def test_traced_spawn_init_and_reset_match_eager(chem: Chemistry) -> None:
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
    build_legacy = _legacy_builder(cfg, chem, brain, groups)
    legacy = [build_legacy(cells_list[i], jnp.asarray(spawns[i], jnp.int32), keys[i]) for i in range(2)]
    expected = _numpy_stack(*legacy)
    expected_flat = jax.tree.map(
        lambda x: jnp.asarray(np.asarray(x).reshape((2 * groups,) + np.asarray(x).shape[2:])), expected
    )
    batched = build_batched_states(cfg, chem, brain, cells_batch, spawn_batch, keys, groups)
    _assert_same(batched, expected_flat)


def test_batch_cache_reuses_equal_configs_and_separates_placement(chem, seed_inputs, monkeypatch):
    cache = {}
    monkeypatch.setattr(stage_common, "_BATCH_BUILDERS", cache)
    keys, _, _, cells, spawn = seed_inputs
    brain = _StubBrain()
    cfg = WorldConfig(grid=GRID, max_agents=1, physics_ticks=1)

    def build(config):
        return build_batched_states(config, chem, brain, cells, spawn, keys, 1)

    original = build(cfg)
    _assert_same(original, build(replace(cfg, body=replace(cfg.body))))
    assert len(cache) == 1
    alternate = replace(cfg, body=replace(cfg.body, allow_place=not cfg.body.allow_place))
    build(alternate)
    assert len(cache) == 2
    _assert_same(original, build(cfg))


def test_builder_sharing_requires_config_defined_carry(chem, seed_inputs, monkeypatch):
    from evolutionary_neural_networks.brains.growing import GrowingBrain
    from evolutionary_neural_networks.brains.io import matter_brain_config

    cache = {}
    monkeypatch.setattr(stage_common, "_BATCH_BUILDERS", cache)
    keys, _, _, cells, spawn = seed_inputs
    cfg = WorldConfig(grid=GRID, max_agents=1, physics_ticks=1)
    for brain in (GrowingBrain(matter_brain_config()), GrowingBrain(matter_brain_config())):
        build_batched_states(cfg, chem, brain, cells, spawn, keys, 1)
    assert len(cache) == 1
    for brain in (_StubBrain(), _StubBrain()):
        build_batched_states(cfg, chem, brain, cells, spawn, keys, 1)
    assert len(cache) == 3


@pytest.mark.parametrize("architecture", ["growing", "gru"])
def test_builder_preserves_an_instance_carry_override(chem, seed_inputs, monkeypatch, architecture):
    from evolutionary_neural_networks.brains.io import matter_brain_config
    from evolutionary_neural_networks.brains.registry import make_brain

    monkeypatch.setattr(stage_common, "_BATCH_BUILDERS", {})
    keys, _, _, cells, spawn = seed_inputs
    cfg = WorldConfig(grid=GRID, max_agents=1)
    config = matter_brain_config(architecture=architecture)
    build_batched_states(cfg, chem, make_brain(config), cells, spawn, keys, 1)
    changed = make_brain(config)
    changed.initialize_carry = lambda key, obs: {"marker": jnp.int32(17)}
    out = build_batched_states(cfg, chem, changed, cells, spawn, keys, 1)
    np.testing.assert_array_equal(out.brain_carry["marker"], [[17], [17]])


@pytest.mark.parametrize("architecture,slots,rules", [("gru", 0, False), ("growing", 32, False), ("growing", 0, True)])
def test_builder_releases_built_in_brains(chem, seed_inputs, monkeypatch, architecture, slots, rules):
    from weakref import ref

    from evolutionary_neural_networks.brains.io import matter_brain_config
    from evolutionary_neural_networks.brains.registry import make_brain

    cache = {}
    monkeypatch.setattr(stage_common, "_BATCH_BUILDERS", cache)
    keys, _, _, cells, spawn = seed_inputs
    cfg = WorldConfig(grid=GRID, max_agents=1)
    config = replace(matter_brain_config(architecture=architecture), input_rules=rules)
    for _ in range(2):
        brain = make_brain(config, float_slots=slots)
        previous = ref(brain)
        jax.block_until_ready(build_batched_states(cfg, chem, brain, cells, spawn, keys, 1))
        del brain
        assert previous() is None
    assert len(cache) == 1
