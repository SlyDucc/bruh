"""Check native multi-tick scheduling against individual ticks on the same cells."""

import pytest
import torch
from _schedule_helpers import _assert_same_tree

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.sim_adapter.cells import Config, initial_cells
from evolutionary_neural_networks.sim_adapter.step import DEFAULT_PASS_RATES, DEFAULT_PASSES, run_tick, run_ticks
from evolutionary_neural_networks.tensors import tree_stack

pytestmark = pytest.mark.xdist_group("world")


def _demo_cells(chem):
    cells = initial_cells(Config(4, 4, 4), chem)
    material = cells.material.clone()
    placed = "1,1,1=wood 1,2,1=wood 2,2,1=wood 1,1,2=sand 1,2,2=sand 2,1,3=water"
    placed += " 2,2,3=water 3,3,3=rock 0,3,2=plant 3,1,3=oil 2,3,0=fire"
    for item in placed.split():
        coord_text, name = item.split("=")
        material[tuple(int(v) for v in coord_text.split(","))] = chem.names.index(name)
    temp = chem.start_temp[material.long()].to(torch.bfloat16)
    return cells.replace(material=material, temp=temp)


@pytest.mark.parametrize("passes", [3, len(DEFAULT_PASSES)])
@pytest.mark.parametrize(
    ("start", "count", "rate_tick"),
    [(0, 1, 0), (0, 2, 0), (0, 4, 0), (0, 8, 0), (0, 12, 0), (0, 19, 0), (3, 12, None), (2, 7, 2), (3, 7, 0)],
)
def test_run_ticks_matches_each_tick(chem, passes, start, count, rate_tick) -> None:
    cells, key = _demo_cells(chem), rng.key(11)
    names, rates = DEFAULT_PASSES[:passes], DEFAULT_PASS_RATES[:passes]
    actual = run_ticks(cells, chem, key, start, count, passes=names, rates=rates, rate_tick=rate_tick)
    expected = cells
    for offset in range(count):
        schedule = (start if rate_tick is None else rate_tick) + offset
        expected = run_tick(expected, chem, key, start + offset, passes=names, rates=rates, rate_tick=schedule)
    _assert_same_tree(actual, expected, f"count={count} start={start} rates={rates}")


def test_run_ticks_batch_keeps_world_keys(chem) -> None:
    cells = _demo_cells(chem)
    keys = rng.split(rng.key(11), 3)
    batch = tree_stack([cells] * len(keys))
    actual = run_ticks(batch, chem, keys, 3, 19, rates=DEFAULT_PASS_RATES)
    expected = tree_stack([run_ticks(cells, chem, key, 3, 19, rates=DEFAULT_PASS_RATES) for key in keys])
    _assert_same_tree(actual, expected, "three independent worlds")
