"""Verify that raw physics, public steps and training share the same seasonal clock."""

from dataclasses import replace

import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.scenarios.world import WorldConfig
from evolutionary_neural_networks.sim_adapter import _buffers, environment, native
from evolutionary_neural_networks.sim_adapter.cells import Config, initial_cells
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.sim_adapter.step import pass_rates_for_ticks, run_tick, run_ticks
from evolutionary_neural_networks.tensors import tree_leaves


@pytest.fixture(params=["cpu", "cuda"] if native.cuda_available() else ["cpu"])
def catalog(request):
    with torch.device(request.param):
        yield compile_catalog()


def _identical(left, right):
    for a, b in zip(tree_leaves(left), tree_leaves(right), strict=True):
        assert (a.shape, a.dtype, a.device) == (b.shape, b.dtype, b.device)
        assert torch.equal(a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8))


def test_raw_physics_uses_a_full_year_of_world_ticks(catalog):
    cells = initial_cells(Config(16, 8, 16), catalog)
    key = rng.key(13)
    default = run_tick(cells, catalog, key, 0, ("life",))
    _identical(default, run_tick(cells, catalog, key, 0, ("life",), season_ticks=0))
    assert (default.light[:, -1, :] == 1).all()
    start = run_tick(cells, catalog, key, 0, ("life",), season_ticks=64)
    mid = run_tick(cells, catalog, key, 32, ("life",), season_ticks=64)
    wrap = run_ticks(cells, catalog, key, 63, 2, ("life",), season_ticks=64)
    assert start.light[0, -1, 0] < mid.light[0, -1, 0]
    assert start.light[8, -1, 0] > mid.light[8, -1, 0]
    assert torch.equal(start.light, wrap.light)


def test_dark_season_preserves_a_seed_until_daylight_returns(catalog):
    cells = initial_cells(Config(16, 8, 16), catalog)
    seed, soil, plant = (catalog.names.index(name) for name in ("seed", "soil", "plant"))
    site, below = (2, 2, 3), (2, 1, 3)
    cells.material[site], cells.material[below] = seed, soil
    cells.moisture[below] = 255
    cells.temp[site] = 20
    catalog.emit_chance[seed, 0] = 1
    key = rng.key(3)
    winter = run_tick(cells, catalog, key, 8, ("life",), season_ticks=64)
    assert winter.material[site] == seed
    assert winter.age[site] == cells.age[site]
    spring = run_tick(winter, catalog, key, 40, ("life",), season_ticks=64)
    assert spring.material[site] == plant


def test_training_and_playback_use_each_world_tick_even_with_a_shared_pass_clock(catalog):
    cfg = WorldConfig(Config(48, 16, 48), max_agents=2, season_ticks=64)
    state = environment.reset(cfg, catalog, rng.key(17).expand(2, -1))
    state = state._replace(tick=torch.tensor([0, 32], dtype=torch.int32))
    idle = environment.Actions(torch.zeros(2, 2, 6), torch.zeros(2, 2, dtype=torch.uint8), torch.zeros(2, 2, 1))
    public = environment.step(state, idle, catalog, cfg, rate_tick=0)
    training, _, _, _ = environment.step_with_metrics(state, idle, catalog, cfg, rate_tick=0, snapshot=False)
    _identical(public, training)
    light = public.cells.light
    assert light[0, 0, -1, 0] < light[1, 0, -1, 0]
    assert light[0, 24, -1, 0] > light[1, 24, -1, 0]
    (cells, _, _), _, key, _ = environment.act(state.cells, state.bodies, idle, catalog, cfg.body, state.key)
    raw = run_ticks(
        cells,
        catalog,
        key,
        state.tick,
        cfg.physics_ticks,
        rates=pass_rates_for_ticks(cfg.physics_ticks),
        rate_tick=0,
        season_ticks=cfg.season_ticks,
    )
    _identical(public.cells, raw)


@pytest.mark.parametrize("period", [-1, 2**31, 1.5, True])
def test_invalid_season_never_reaches_native_integer_conversion(catalog, period):
    cfg = WorldConfig(Config(8, 8, 8))
    cells = initial_cells(cfg.grid, catalog)
    with pytest.raises(ValueError, match="season_ticks"):
        run_tick(cells, catalog, rng.key(3), 0, season_ticks=period)
    with pytest.raises(ValueError, match="season_ticks"):
        environment.reset(replace(cfg, season_ticks=period), catalog, rng.key(3))


def test_a_legacy_library_cannot_silently_run_a_constant_sky(monkeypatch, catalog):
    original = _buffers.function

    def legacy(name, *args):
        if name == "bruh_settings_size":
            raise AttributeError(name)
        return original(name, *args)

    monkeypatch.setattr(_buffers, "function", legacy)
    _buffers._require_seasons.cache_clear()
    cfg = WorldConfig(Config(8, 8, 8))
    environment.reset(cfg, catalog, rng.key(4))
    with pytest.raises(RuntimeError, match="matching Sim adapter"):
        environment.reset(replace(cfg, season_ticks=64), catalog, rng.key(4))
