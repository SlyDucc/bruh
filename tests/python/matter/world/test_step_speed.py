"""Check rollout timing, state and metrics against individual world steps."""

from itertools import product

import pytest
import torch
from _schedule_helpers import _assert_same_tree

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.io import N_ACTIONS, BrainAction
from evolutionary_neural_networks.scenarios.world import WorldConfig, init_world, run_steps, step_world
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.step import DEFAULT_PASS_RATES, pass_rates_for_ticks
from evolutionary_neural_networks.tensors import tree_stack

pytestmark = pytest.mark.xdist_group("world")

SMALL_GRID = Config(4, 4, 4)
AGENTS = 2


class _CounterBrain:
    """Keep a step counter to expose missed or duplicated updates."""

    def initialize_carry(self, key, obs=None):
        return {"key": key, "step": key.new_zeros(())}

    def apply(self, params, carry, obs):
        return BrainAction(logits=params), {"key": carry["key"], "step": carry["step"] + 1}


@pytest.fixture(scope="module")
def brain():
    return _CounterBrain()


@pytest.fixture(scope="module")
def init_state(chem, brain):
    cfg = WorldConfig(grid=SMALL_GRID, max_agents=AGENTS)
    return init_world(cfg, chem, brain, rng.key(0))


def _compare_steps(chem, brain, cfg, state, n_steps, rate_start):
    genomes = torch.zeros((*state.bodies.alive.shape, N_ACTIONS))
    actual = run_steps(state, genomes, chem, brain, cfg, n_steps, rate_start_tick=rate_start)
    rows = []
    for index in range(n_steps):
        tick = rate_start + index * cfg.physics_ticks
        state, metrics = step_world(state, genomes, chem, brain, cfg, rate_tick=tick)
        rows.append(metrics)
    time_axis = state.bodies.alive.ndim - 1
    expected = state, tree_stack(rows, dim=time_axis)
    _assert_same_tree(actual, expected, f"k={cfg.physics_ticks} start={rate_start} steps={n_steps}")
    assert (actual[0].brain_carry["step"] == n_steps).all()


def test_pass_rates_for_ticks_preserves_life_cadence() -> None:
    assert pass_rates_for_ticks(1) == (1, 1, 1, 1, 1, 1, 2, 1, 2)
    assert pass_rates_for_ticks(2) == (1, 1, 1, 1, 1, 1, 4, 1, 4)
    assert pass_rates_for_ticks(3) == (1, 1, 1, 1, 1, 1, 6, 1, 6)
    assert pass_rates_for_ticks(4) == DEFAULT_PASS_RATES
    assert pass_rates_for_ticks(8) == DEFAULT_PASS_RATES


@pytest.mark.parametrize(("clock", "expected"), [(2**31 - 3, 2), (2**31 - 1, 1)])
def test_run_steps_wraps_the_signed_rate_clock(chem, brain, init_state, clock, expected) -> None:
    """Life runs at 2147483646 and -2147483646 when those multiples of six fall within the rollout."""
    cfg = WorldConfig(grid=SMALL_GRID, max_agents=AGENTS, physics_ticks=3)
    genomes = torch.zeros((AGENTS, N_ACTIONS))

    def age(start):
        after, _ = run_steps(init_state, genomes, chem, brain, cfg, 2, rate_start_tick=start)
        return after.cells.age[0, 0, 0]

    assert age(clock % 6 - 6) == 1
    assert age(clock) == expected


@pytest.mark.parametrize("batched", [False, True])
def test_run_steps_zero_steps_returns_init_state(chem, brain, init_state, batched) -> None:
    state = tree_stack([init_state, init_state]) if batched else init_state
    genomes = torch.zeros((*state.bodies.alive.shape, N_ACTIONS))
    for ticks in (1, 2, 5):
        cfg = WorldConfig(grid=SMALL_GRID, max_agents=AGENTS, physics_ticks=ticks)
        after, metrics = run_steps(state, genomes, chem, brain, cfg, 0, rate_start_tick=3)
        _assert_same_tree(after, state, f"k={ticks} n_steps=0 state")
        _, row = step_world(state, genomes, chem, brain, cfg)
        assert metrics.keys() == row.keys()
        for key, tensor in metrics.items():
            assert tensor.dtype == row[key].dtype
            expected = list(row[key].shape)
            expected.insert(state.tick.ndim, 0)
            assert list(tensor.shape) == expected


@pytest.mark.parametrize(("physics_ticks", "n_steps", "start"), list(product((1, 2, 3, 4, 5, 8), (1, 2), (0, 3))))
def test_run_steps_matches_each_step(chem, brain, init_state, physics_ticks, n_steps, start) -> None:
    cfg = WorldConfig(grid=SMALL_GRID, max_agents=AGENTS, physics_ticks=physics_ticks)
    _compare_steps(chem, brain, cfg, init_state, n_steps, start)


@pytest.mark.parametrize("physics_ticks", (1, 4))
def test_run_steps_canonical_grid(chem, brain, physics_ticks) -> None:
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=AGENTS, physics_ticks=physics_ticks)
    state = init_world(cfg, chem, brain, rng.key(0))
    _compare_steps(chem, brain, cfg, state, 1, 0)


@pytest.mark.parametrize("physics_ticks", (1, 4, 8))
def test_run_steps_batched_rate_offsets(chem, brain, physics_ticks) -> None:
    cfg = WorldConfig(grid=SMALL_GRID, max_agents=AGENTS, physics_ticks=physics_ticks)
    states = init_world(cfg, chem, brain, rng.split(rng.key(3), 3))
    _compare_steps(chem, brain, cfg, states, 5, 3)


@pytest.mark.slow
def test_run_steps_bit_exact_full_matrix_slow(chem, brain, init_state) -> None:
    for ticks, start, length in product(range(1, 9), (0, 3), (1, 2, 3, 5, 8, 9)):
        cfg = WorldConfig(grid=SMALL_GRID, max_agents=AGENTS, physics_ticks=ticks)
        _compare_steps(chem, brain, cfg, init_state, length, start)
