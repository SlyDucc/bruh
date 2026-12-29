"""Submit tick ranges and preparation requests to Sim's schedule."""

import ctypes as ct
import math
from functools import cache

import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks._native import function
from evolutionary_neural_networks.tensors import tree_map

from ._buffers import Buffers, check_season_ticks
from .cells import Cells, FluidCells
from .chemistry import Chemistry

DEFAULT_PASSES = ("move", "support", "react", "heat", "fire", "charge", "life", "fields", "moisture")
_OPERATIONS = {name: i for i, name in enumerate(DEFAULT_PASSES)} | {"flow": 9, "refresh": 17, "hydrate": 20}


@cache
def pass_rates_for_ticks(physics_ticks: int) -> tuple[int, ...]:
    """Read Sim's schedule for the requested number of ticks per agent step."""
    if not 0 <= physics_ticks < 2**31:
        raise ValueError(f"invalid tick count {physics_ticks}")
    rates = (ct.c_int * len(DEFAULT_PASSES))()
    function("pass_rates", None, ct.c_int, ct.POINTER(ct.c_int))(physics_ticks, rates)
    return tuple(rates)


DEFAULT_PASS_RATES = pass_rates_for_ticks(4)


def rate_cycle_period(rates: tuple[int, ...] | None) -> int:
    if rates is None:
        return 1
    if any(rate < 1 for rate in rates):
        raise ValueError("pass rates must be positive")
    return math.lcm(*rates)


def _schedule(passes, rates, flow):
    if rates is None:
        rates = (1,) * len(passes)
    options = []
    for name, rate in zip(passes, rates, strict=True):
        if not 0 < rate < 2**31:
            raise ValueError(f"invalid {name} rate {rate}")
        name = "flow" if name == "move" and flow else name
        if name == "flow" and not flow:
            raise ValueError("flow requires a FluidCells world")
        options.extend((_OPERATIONS[name], int(rate)))
    return options


def _advance(
    cells,
    chem,
    key,
    start,
    count,
    passes,
    rates=None,
    rate_tick=None,
    *,
    season_ticks=0,
    direct=False,
    iterations=16,
    changed=None,
    reload=None,
    saturation=None,
):
    if not 0 <= count < 2**31:
        raise ValueError(f"invalid tick count {count}")
    if not passes or count == 0:
        check_season_ticks(season_ticks)
        return cells
    buf = Buffers(cells.material.shape, chem, isinstance(cells, FluidCells), season_ticks=season_ticks)
    settings = _schedule(passes, rates, buf.flow)
    result = buf.cells(tree_map(torch.clone, cells))
    buf.add("key", key.expand(*buf.batch, 2), (*buf.batch, 2), torch.int32)
    buf.add("tick", buf.clock(start), buf.batch, torch.int32)
    buf.add("rate_tick", buf.clock(start if rate_tick is None else rate_tick), buf.batch, torch.int32)
    buf.optional("changed", changed, buf.shape, torch.bool)
    buf.optional("reload", reload, buf.shape, torch.bool)
    if saturation is not None:
        saturation = torch.full(buf.batch, saturation, device=buf.device, dtype=torch.float32)
    buf.optional("saturation", saturation, buf.batch, torch.float32)
    buf.workspace(2)
    buf.call("ticks", int(count), direct, iterations, len(passes), *settings)
    return result


def run_ticks(
    cells, chem, key, start_tick, n_ticks, passes=DEFAULT_PASSES, rates=None, rate_tick=None, *, season_ticks=0
):
    """Advance selected passes from start_tick. A positive season_ticks sets the full year in physics ticks."""
    return _advance(cells, chem, key, start_tick, n_ticks, passes, rates, rate_tick, season_ticks=season_ticks)


def run_tick(cells, chem, key, tick, passes=DEFAULT_PASSES, rates=None, rate_tick=None, *, season_ticks=0):
    return run_ticks(cells, chem, key, tick, 1, passes, rates, rate_tick, season_ticks=season_ticks)


def hydrate_cells(cells: Cells, chem: Chemistry, *, steps=12, ground_saturation=0.0, seed=0) -> Cells:
    """Prepare moisture in a generated world before spawning agents."""
    if cells.moisture is None or (steps <= 0 and ground_saturation <= 0):
        return cells
    key = randomness.key(seed, device=cells.material.device)
    hydrated = _advance(
        cells, chem, key, 0, 1, ("hydrate",), direct=True, iterations=max(0, steps), saturation=ground_saturation
    )
    return cells.replace(moisture=hydrated.moisture)
