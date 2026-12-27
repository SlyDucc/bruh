"""Check native pass schedules against visible changes in motion, age, odor and dig progress."""

import pytest
import torch
from _schedule_helpers import _assert_same_tree

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.scenarios.world import WorldConfig, init_world, run_steps
from evolutionary_neural_networks.sim_adapter.cells import Config, initial_cells
from evolutionary_neural_networks.sim_adapter.step import DEFAULT_PASS_RATES, pass_rates_for_ticks, run_ticks

pytestmark = pytest.mark.xdist_group("passes")

GRID = Config(8, 8, 8)


def _int32(value):
    return (value + (1 << 31)) % (1 << 32) - (1 << 31)


@pytest.mark.parametrize(
    ("start", "ticks", "rate_tick"),
    [(0, 5, None), (1, 4, None), (7, 15, None), (3, 14, 4), (2**31 - 1, 3, None), (71, 8, 2**31 - 3)],
)
def test_every_pass_follows_its_clock(chem, start, ticks, rate_tick) -> None:
    cells = initial_cells(GRID, chem)
    cells.odor.fill_(1)
    cells.material[2:6, 4:6, 2:6] = chem.names.index("water")
    key = rng.key(5)
    passes = ("move", "fields", "life")
    out = run_ticks(cells, chem, key, start, ticks, passes, (1, 2, 3), rate_tick)
    schedule = [_int32((start if rate_tick is None else rate_tick) + i) for i in range(ticks)]
    assert (out.age == sum(t % 3 == 0 for t in schedule)).all()
    decay = run_ticks(cells, chem, key, start, sum(t % 2 == 0 for t in schedule), ("fields",))
    assert torch.equal(out.odor, decay.odor)
    # The rate clock cannot change the phase or random stream of a pass that runs on every tick.
    moving = cells
    for offset in range(ticks):
        moving = run_ticks(moving, chem, key, _int32(start + offset), 1, ("move",))
    assert torch.equal(out.material, moving.material)


@pytest.mark.parametrize("phase", range(8))
def test_rated_movement_uses_the_pass_phase_and_the_physical_tick_key(chem, phase):
    cells = initial_cells(GRID, chem)
    cells.material[1:7:2, 2:7:2, 2:6] = chem.names.index("water")
    cells.material[2:7:2, 1:6:2, 2:6] = chem.names.index("sand")
    key = rng.key(11)
    tick = 16 + phase
    expected = run_ticks(cells, chem, key, tick, 1, ("move",))
    actual = run_ticks(cells, chem, key, tick, 1, ("move",), (3,), rate_tick=3 * phase)
    _assert_same_tree(actual, expected, f"movement phase {phase}")


def test_a_rated_pass_uses_its_own_phase_even_when_the_world_tick_differs(chem):
    cells = initial_cells(GRID, chem)
    sand = chem.names.index("sand")
    cells.material[3, 5, 3] = sand
    key = rng.key(5)
    # Phase 0 pairs rows 4 and 5. Phase 2 pairs rows 5 and 6.
    falling = run_ticks(cells, chem, key, 2, 1, ("move",), (3,), rate_tick=0)
    still = run_ticks(cells, chem, key, 0, 1, ("move",), (3,), rate_tick=6)
    assert falling.material[3, 4, 3] == sand
    assert still.material[3, 5, 3] == sand


def test_same_residue_can_cross_the_signed_clock_limit(chem) -> None:
    cells = initial_cells(GRID, chem)
    cells.odor.fill_(1)

    def advance(clock):
        return run_ticks(cells, chem, rng.key(5), 0, 3, ("fields",), (3,), rate_tick=clock)

    # Ticks 1, 2, 3 run the pass once. INT32_MAX, INT32_MIN and INT32_MIN + 1 all skip it.
    assert (advance(1).odor < cells.odor).all()
    assert torch.equal(advance(2**31 - 1).odor, cells.odor)


def test_every_pass_runs_on_every_tick_without_rates(chem) -> None:
    cells = initial_cells(GRID, chem)
    cells.odor.fill_(1)
    key = rng.key(5)
    out = run_ticks(cells, chem, key, 6, 4, ("life", "fields"))
    assert (out.age == 4).all()
    expected = run_ticks(cells, chem, key, 6, 4, ("fields",), (1,))
    assert torch.equal(out.odor, expected.odor)


def test_slow_passes_do_not_scale_their_rates(chem) -> None:
    """A pass at rate 2 makes the same change in 8 ticks as 4 runs at rate 1 (ADR 0032)."""
    cells = initial_cells(GRID, chem)
    cells.odor.fill_(1)
    key = rng.key(5)
    slow = run_ticks(cells, chem, key, 0, 8, passes=("fields",), rates=(2,))
    fast = run_ticks(cells, chem, key, 0, 4, passes=("fields",), rates=(1,))
    assert torch.equal(slow.odor, fast.odor)


def test_a_changed_site_loses_its_dig_progress(chem) -> None:
    cells = initial_cells(GRID, chem)
    cells.dig_progress.fill_(2)
    cells.material[3, 3, 3] = chem.names.index("rot")
    cells.age[3, 3, 3] = 24
    out = run_ticks(cells, chem, rng.key(5), 0, 1, ("life",))
    assert out.material[3, 3, 3] == chem.names.index("air")
    expected = torch.full_like(cells.dig_progress, 2)
    expected[3, 3, 3] = 0
    assert torch.equal(out.dig_progress, expected)


def test_short_steps_keep_the_slow_passes_on_the_same_agent_steps() -> None:
    assert pass_rates_for_ticks(1) == (1, 1, 1, 1, 1, 1, 2, 1, 2)
    assert pass_rates_for_ticks(2) == (1, 1, 1, 1, 1, 1, 4, 1, 4)
    assert pass_rates_for_ticks(3) == (1, 1, 1, 1, 1, 1, 6, 1, 6)
    for ticks in (0, 4, 5):
        assert pass_rates_for_ticks(ticks) == DEFAULT_PASS_RATES


@pytest.mark.parametrize("ticks", [1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize("rates", [True, False])
def test_world_schedule_uses_an_independent_clock_per_world(chem, canonical_logit_brain, ticks, rates):
    cfg = WorldConfig(GRID, max_agents=2, physics_ticks=ticks, use_pass_rates=rates)
    brain = canonical_logit_brain
    state = init_world(cfg, chem, brain, rng.split(rng.key(11), 3))
    starts = [1, 0, 2**31 - 1]
    schedule = torch.tensor(starts, dtype=torch.int32)
    final, _ = run_steps(state, torch.zeros(3, 2, 13), chem, brain, cfg, 3, rate_start_tick=schedule)
    period = pass_rates_for_ticks(ticks)[6] if rates else 1
    expected = [sum(_int32(start + i) % period == 0 for i in range(3 * ticks)) for start in starts]
    assert final.cells.age[:, 3, 3, 3].tolist() == expected
    assert final.tick.tolist() == [3 * ticks] * 3
    assert schedule.tolist() == starts
