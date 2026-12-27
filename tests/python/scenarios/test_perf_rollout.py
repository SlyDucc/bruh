"""Check that batched world setup preserves per-seed spawns, group keys and brain memory."""

from dataclasses import replace
from weakref import ref

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.brains.registry import make_brain
from evolutionary_neural_networks.scenarios.stage_common import build_batched_states
from evolutionary_neural_networks.scenarios.tasks.stage3 import build_stage3_cells
from evolutionary_neural_networks.scenarios.world import WorldConfig, init_world, reset_bodies
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.tensors import tree_map, tree_stack

GRID = Config(12, 8, 12)
CFG = WorldConfig(grid=GRID, max_agents=1, physics_ticks=1)


@pytest.fixture(scope="module")
def chem():
    return compile_catalog()


@pytest.fixture(scope="module")
def seed_inputs(chem):
    keys = rng.split(rng.key(7), 2)
    worlds = [build_stage3_cells(GRID, chem, seed=11 + i, side=i) for i in range(2)]
    cells = tree_stack([world[0] for world in worlds])
    spawn = torch.as_tensor(np.stack([world[1] for world in worlds]), dtype=torch.int32)
    return cells, spawn, keys


class _KeyBrain:
    """Expose the exact key passed to each agent through its memory."""

    def initialize_carry(self, key, obs=None):
        return {"key": key}


def _assert_same(actual, expected):
    def compare(left, right):
        assert left.shape == right.shape and left.dtype == right.dtype
        assert torch.equal(left.reshape(-1).view(torch.uint8), right.reshape(-1).view(torch.uint8))

    tree_map(compare, actual, expected)


def test_tensor_spawn_init_and_reset_match_numpy(chem) -> None:
    brain = _KeyBrain()
    cells, spawn, _ = build_stage3_cells(GRID, chem, seed=5, side=0)
    positions = torch.as_tensor(spawn, dtype=torch.int32)
    key = rng.key(3)
    expected = init_world(CFG, chem, brain, key, spawn_pos=np.asarray(spawn), cells=cells)
    actual = init_world(CFG, chem, brain, key, spawn_pos=positions, cells=cells)
    _assert_same(actual, expected)
    reset_key = rng.key(9)
    _assert_same(
        reset_bodies(actual, CFG, chem, brain, reset_key, spawn_pos=positions),
        reset_bodies(expected, CFG, chem, brain, reset_key, spawn_pos=np.asarray(spawn)),
    )


def _sequential_states(cfg, chem, cells, spawn, keys, groups):
    rows = []
    for index, key in enumerate(keys):
        grid = tree_map(lambda x, index=index: x[index], cells)
        state = init_world(cfg, chem, _KeyBrain(), key, spawn_pos=spawn[index], cells=grid)
        if groups == 1:
            rows.append(state)
            continue
        carry_key, world_key = rng.split(key)
        carries = rng.split(carry_key, groups * cfg.max_agents).reshape(groups, cfg.max_agents, 2)
        for carry, world in zip(carries, rng.split(world_key, groups), strict=True):
            rows.append(state.replace(brain_carry={"key": carry}, key=world))
    return tree_stack(rows)


@pytest.mark.parametrize("groups", (1, 3))
def test_build_batched_states_matches_sequential_reference(chem, groups, seed_inputs) -> None:
    cells, spawn, keys = seed_inputs
    expected = _sequential_states(CFG, chem, cells, spawn, keys, groups)
    batched = build_batched_states(CFG, chem, _KeyBrain(), cells, spawn, keys, groups)
    _assert_same(batched, expected)


@pytest.mark.parametrize("architecture", ["growing", "gru"])
def test_builder_preserves_an_instance_carry_override(chem, seed_inputs, architecture):
    config = matter_brain_config(architecture=architecture)
    build_batched_states(CFG, chem, make_brain(config), *seed_inputs, 1)
    changed = make_brain(config)
    changed.initialize_carry = lambda key, obs: {"marker": key.new_tensor(17)}
    out = build_batched_states(CFG, chem, changed, *seed_inputs, 1)
    assert torch.equal(out.brain_carry["marker"], torch.tensor([[17], [17]]))


@pytest.mark.parametrize("architecture,slots,rules", [("gru", 0, False), ("growing", 32, False), ("growing", 0, True)])
def test_builder_releases_built_in_brains(chem, seed_inputs, architecture, slots, rules):
    config = replace(matter_brain_config(architecture=architecture), input_rules=rules)
    for _ in range(2):
        brain = make_brain(config, float_slots=slots)
        previous = ref(brain)
        build_batched_states(CFG, chem, brain, *seed_inputs, 1)
        del brain
        assert previous() is None
