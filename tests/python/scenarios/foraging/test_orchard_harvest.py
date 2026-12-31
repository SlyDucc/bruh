"""Check recurrent fruit placement, timing, native physics and replay across a mixed batch."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import (
    checkpoint,
    climate,
    lineage,
    search,
    seasonal,
    seasonal_evaluation,
)
from evolutionary_neural_networks.scenarios.foraging.harvest import _sites
from evolutionary_neural_networks.scenarios.foraging.mixed_terrain import _margin
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice
from evolutionary_neural_networks.scenarios.stage_common import world_sequence
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.viewer import joint, joint_catalog


def _trial():
    return climate.Trial(climate.Climate(16), 2, 16, "ecosystem", map_mix=(1, 1, 1, 1), harvest_every=8)


def _batch(trial, start=0, count=3):
    game = trial.ecosystem()
    state, seeds, chem, _ = next(game.worlds(checkpoint.initialize(23), world_sequence(start, count)))
    return state, trial.harvest(game, state.cells, chem, seeds)


@pytest.mark.parametrize(
    "flags",
    [
        "--harvest-every 120",
        "--map-mix 1 0 0 1 --harvest-every 120",
        "--map-mix 0 1 0 0 --harvest-every -1",
        "--map-mix 0 1 0 0 --harvest-jitter 1",
        "--map-mix 0 1 0 0 --harvest-every 8 --harvest-jitter 4",
    ],
)
def test_reject_invalid_harvest_before_training(flags):
    with pytest.raises(SystemExit):
        seasonal.parse_args(f"--start a --out b {flags}".split())


def test_calendar_uses_elapsed_steps_and_preserves_map_specific_draws():
    trial = _trial()
    state, harvest = _batch(trial)
    assert harvest.dates.tolist() == [[-1] * 4, [4, 12, 20, 28], [4, 12, 20, 28]]
    assert _batch(trial, 3, 1)[1] is None
    assert _batch(replace(trial, harvest_every=0))[1] is None
    for i in range(32):
        added = harvest.additions(state.replace(step=state.step + i))
        expected = [0, 2, 2] if i % 8 == 4 else [0, 0, 0]
        assert added.flatten(1).sum(1).tolist() == expected
    jitter = replace(trial, harvest_jitter=3)
    _, both = _batch(jitter)
    _, single = _batch(jitter, 2, 1)
    assert torch.equal(harvest.sites, both.sites)
    assert torch.equal(both.dates[2], single.dates[0])
    assert torch.equal(both.sites[2], single.sites[0])
    assert (both.dates - harvest.dates).abs().max() <= 3
    assert not torch.equal(both.dates, harvest.dates)


def test_harvest_respects_a_body_across_the_cell_boundary_and_preserves_old_recordings():
    state, harvest = _batch(_trial(), 1, 1)
    state = state.replace(step=state.step + 4, bodies=state.bodies.continuous())
    first = int(harvest.additions(state).flatten().nonzero()[0, 0])
    _, _, height, side = state.cells.material.shape
    x, y, z = first // (side * height), first // side % height, first % side
    state.bodies.pos[0, 0] = torch.tensor([x - 1, y, z])
    state.bodies.pose[0, 0, 0] = 0.25
    assert not harvest.additions(state).flatten()[first]
    assert replace(harvest, legacy_cells=True).additions(state).flatten()[first]
    # The rounded bottom clears the crop from above. A dead body leaves no obstacle.
    state.bodies.pos[0, 0, 1] = y + 1
    assert harvest.additions(state).flatten()[first]
    state.bodies.pos[0, 0, 1] = y
    state.bodies.alive[0, 0] = False
    assert harvest.additions(state).flatten()[first]
    state.bodies.alive[0, 0] = True
    state.bodies.pose[0, 0, 0] = 0.15
    assert harvest.additions(state).flatten()[first]


def test_dates_shift_both_ways_and_sites_stay_on_each_plateau():
    trial = replace(_trial(), harvest_jitter=3)
    game = trial.ecosystem()
    state, seeds, chem, _ = next(game.worlds(checkpoint.initialize(23), world_sequence(1, 2)))
    harvest = trial.harvest(game, state.cells, chem, seeds)
    shift = harvest.dates - torch.tensor([4, 12, 20, 28])
    assert shift.min() < 0 < shift.max()
    assert not torch.equal(harvest.dates[0], harvest.dates[1])
    footprint, top = game.plateau(state.cells, chem, seeds)
    _, _, height, side = state.cells.material.shape
    for sites, mask, y in zip(harvest.sites, footprint, top, strict=True):
        assert mask[sites // (side * height), sites % side].all()
        assert (sites // side % height == y).all()


def test_maps_with_the_same_plateau_use_their_own_site_order():
    first = _margin(16, 0)
    twin = next(seed for seed in range(1, 200) if np.array_equal(_margin(16, seed), first))
    a, b = _sites(0, 16, 16), _sites(twin, 16, 16)
    assert not np.array_equal(a, b)
    np.testing.assert_array_equal(np.sort(a), np.sort(b))


def test_training_siblings_receive_the_harvest():
    parent = replace(
        checkpoint.initialize(13),
        lifetime_rate=0.56,
        voice=Voice(torch.zeros(WIDTH)),
        feedback=torch.zeros(search.BASE - WIDTH),
    )
    family = lineage.Family.sample(parent, 19, 2)
    trial = _trial()
    with_crops, without = (
        lineage.simulate(family, t, 1, 2, detail=True)["counts"] for t in (trial, replace(trial, harvest_every=0))
    )
    np.testing.assert_array_equal(with_crops[:, :, 4, 1] - without[:, :, 4, 1], 2)


def test_harvest_skips_crops_agents_builds_and_missing_soil_without_resetting_the_world():
    state, harvest = _batch(_trial(), 1, 1)
    cells = state.cells
    sites = harvest.sites[0]
    material = cells.material.flatten()
    _, _, height, side = cells.material.shape
    original = material[sites].clone()
    candidates = sites[(original == harvest.air) & (material[sites - side] == harvest.soil)]
    assert len(candidates) == 3
    a, b, c = candidates
    brick = compile_catalog().names.index("brick")
    material[a] = brick
    state.bodies.pos[0, 0] = torch.stack((b // (side * height), b // side % height, b % side))
    state = state.replace(step=state.step + 4)
    cells.age.fill_(42)
    cells.dig_progress.fill_(7)
    after = harvest.apply(state)
    assert after.bodies is state.bodies
    assert torch.equal(after.step, state.step)
    changed = (after.cells.material != cells.material).flatten()
    rim = sites[material[sites - side] == harvest.rock]
    assert changed.sum() == 2 and changed[c] and changed[rim].sum() == 1
    assert cells.material.flatten()[c] == harvest.air and after.cells.material.flatten()[c] == harvest.fruit
    for name in ("age", "burn", "charge", "dig_progress", "moisture"):
        before, current = getattr(cells, name).flatten(), getattr(after.cells, name).flatten()
        assert current[c] == 0 and torch.equal(current[~changed], before[~changed])
    material[c - side] = harvest.air
    assert harvest.additions(state).flatten()[rim].sum() == 2
    material[rim] = brick
    assert not harvest.additions(state).any()


def test_replay_keeps_calendar_and_simulates_the_same_crops(tmp_path):
    trial = _trial()
    agent = checkpoint.initialize(71)
    actual = climate.collect(agent, trial, 0, 4, detail=True, record=True)
    prior = climate.collect(agent, replace(trial, harvest_every=0), 0, 4, detail=True, record=True)
    for key in ("track", "actions", "counts", "stock"):
        np.testing.assert_array_equal(actual[key][[0, 3]], prior[key][[0, 3]])
        np.testing.assert_array_equal(actual[key][:, :4], prior[key][:, :4])
    np.testing.assert_array_equal(actual["counts"][:, 4, 1] - prior["counts"][:, 4, 1], [0, 2, 2, 0])
    out = tmp_path / "winner"
    scores = seasonal_evaluation.record(out, agent, 6, trial, 0, 4)
    assert scores["foraged_between_visits"] <= scores["returned_for_crop"] <= scores["ate_on_plateau"]
    assert scores["by_map"]["ecosystem"]["upper_crop_meals"] == 0
    item = joint_catalog.describe(out)
    assert item["options"]["trial"].harvest_every == 8
    replay = joint.load(item, 1)
    replay.reset_state()
    fruit = compile_catalog().names.index("fruit")
    for step in range(replay.limit):
        assert (replay._state.cells.material == fruit).sum() == actual["counts"][1, step, 1] - 2 * (step % 8 == 4)
        replay.step_once()
    assert replay.status()["step"] == 32


def test_returns_require_two_local_meals_by_the_same_agent_and_an_exit():
    mask = np.zeros((3, 16, 16), dtype=bool)
    mask[:, 8:12, 1:9] = True
    track = np.zeros((3, 3, 2, len(climate.FIELDS)))
    track[..., 5] = 1
    track[..., 6:9] = [8, 6, 4]
    track[..., 13] = 20
    track[:, 1, :, 6:9] = [6, 4, 4]
    names = compile_catalog().names
    target = np.zeros((3, 3, 2, 4), dtype=int)
    target[:] = [9, 6, 4, names.index("fruit")]
    target[:, 1] = [5, 4, 4, names.index("seed")]
    # World zero has a real trip and a return with a carried snack outside.
    target[0, 1, 1, 3] = names.index("air")
    # One agent stays up high. Its partner reaches across the rim from outside.
    track[1, 1, 0, 6:9] = [8, 6, 4]
    track[1, 1, 1, 6:9] = [7, 5, 4]
    target[1, 1] = [8, 6, 4, names.index("seed")]
    # A crop buried in the plateau is not an upper meal.
    target[1, 1, 0] = [8, 4, 4, names.index("seed")]
    # Neither partner completes both visits in world two.
    track[2, 0, 0, 13] = 0
    track[2, 2, 1, 13] = 0
    stats = seasonal_evaluation.orchard_access(track, mask, np.array([6, 5, 6]), target=target)
    assert stats["upper_crop_meals"] == 10
    assert stats["returned_for_crop"] == 3
    assert stats["foraged_between_visits"] == 1
