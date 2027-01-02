"""Check hollow outcrops, finite wood fires and the transfer of burning fuel by actual Sim interactions."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import checkpoint, climate, enclosure, seasonal
from evolutionary_neural_networks.scenarios.stage_common import world_sequence
from evolutionary_neural_networks.scenarios.world import resolve_step

ARGS = "--start source --out out --survival --caves --outcrop-cover 1 --embers 4 --side 20".split()


def _open(trial):
    return next(trial.ecosystem().worlds(checkpoint.initialize(37), world_sequence(2560, 4)))


def test_caves_have_headroom_and_embers_keep_positions_and_existing_resources():
    trial = seasonal._trial(seasonal.parse_args(ARGS))
    active, _, chem, _ = _open(trial)
    cold = _open(replace(trial, embers=0))[0]
    bare = _open(replace(trial, outcrop_cover=0))[0]
    rock, air, wood = (chem.names.index(k) for k in ("rock", "air", "wood"))
    m = active.cells.material
    assert torch.equal(m, cold.cells.material)
    assert torch.equal(active.bodies.pos, cold.bodies.pos)
    assert torch.equal(bare.cells.burn, active.cells.burn)
    assert not cold.cells.burn.any()
    change = m != bare.cells.material
    assert (m[change] == rock).all() and (bare.cells.material[change] == air).all()
    free = (m[:, :, 3] == air) & (m[:, :, 4] == air)
    assert ((m[:, :, 5] == rock) & free).flatten(1).sum(1).min() > 12
    lit = active.cells.burn > 0
    assert lit.flatten(1).sum(1).tolist() == [4] * 4
    assert (m[lit] == wood).all()
    assert (active.cells.burn[lit] == chem.burn_ticks[wood]).all()


@pytest.mark.parametrize("args", [["--embers", "-1"], ["--caves", "--side", "8"]])
def test_bad_cave_options_fail_before_the_first_batch(args):
    with pytest.raises(SystemExit):
        seasonal.parse_args([*ARGS, *args])


def test_burning_wood_can_be_carried_and_can_light_another_piece():
    trial = seasonal._trial(seasonal.parse_args(ARGS))
    state, ids, chem, cfg = _open(trial)
    wood, air = (chem.names.index(k) for k in ("wood", "air"))
    state.cells.material[:, 1:-1, 3:-1, 1:-1] = air
    state.cells.material[:, 7:9, 3, 6] = wood
    state.cells.burn.zero_()
    state.cells.burn[0, 7, 3, 6] = chem.burn_ticks[wood]
    state.bodies.pos[:] = torch.tensor([[6, 3, 6], [15, 3, 15]])
    state.bodies.facing.zero_()
    weather = climate.Weather.prepare(trial.climate, state.cells, chem, ids)
    readings = []
    edits = []
    for step in range(40):
        cmd = torch.zeros(4, 2, 13)
        if step < 2:
            cmd[:, 0, 9 + step] = 1
        _, heat = weather.apply(state)
        after, _, events = resolve_step(state, cmd, None, chem, cfg, heat=heat, record_events=True)
        edits.append(climate._edits(events[-1], state.bodies, after.bodies))
        readings.append(enclosure.record(after, chem))
        state = after
    assert state.cells.burn[0, 8, 3, 6] > 0
    assert not state.cells.burn[1:, 8, 3, 6].any()
    data = {key: torch.stack([r[key] for r in readings], 1).numpy() for key in readings[0]}
    data.update(track=np.ones((4, 40, 2, 17)), edits=torch.stack(edits, 1).numpy())
    counts = enclosure.fire(data)
    assert counts["pickups"] == counts["placements"] == counts["placers"] == counts["carriers"] == 1
    assert counts["adjacent_bodies"] == 1
    assert not data["near_burning_wood"][0, 0, 0] and data["near_burning_wood"][0, 1, 0]


def test_fire_warms_a_chamber_but_contact_can_overheat_the_same_body():
    clock = climate.Climate(320, low=-40, reach=3, heat_per_energy=0.6, wind_turn_steps=10, max_active=0.2)
    trial = climate.Trial(clock, years=1, side=20, habitat="wind_plain", survival=True, compacted_soil=True)
    pairs = world_sequence(5709, 1) * 4
    state, seeds, chem, cfg = next(trial.ecosystem().worlds(checkpoint.initialize(42), pairs))
    grid = state.cells.material
    grid[:, 1:-1, 3:-1, 1:-1] = chem.names.index("air")
    grid[:, 5:11, 3:6, 3:10] = chem.names.index("rock")
    grid[:, 6:10, 3:5, 4:10] = chem.names.index("air")
    wood = chem.names.index("wood")
    grid[:, 7, 3, 4] = wood
    state.cells.burn[1::2, 7, 3, 4] = chem.burn_ticks[wood]
    state.cells.temp.fill_(20)
    state.bodies.pos[:] = torch.tensor([[7, 3, 5], [14, 3, 14]])
    state.bodies.pos[2:, 0, 2] = 6
    state.bodies.energy.fill_(cfg.body.max_energy)
    state.bodies.body_temp.fill_(32)
    state = state.replace(step=state.step + 80, bodies=state.bodies.continuous())
    weather = climate.Weather.prepare(clock, state.cells, chem, seeds)
    commands = torch.zeros(4, 2, 13)
    effort = torch.ones_like(state.bodies.energy)
    temps = []
    for _ in range(160):
        _, heat = weather.apply(state)
        heat = replace(heat, effort=effort, active_cost=torch.empty_like(effort))
        state, _, _ = resolve_step(state, commands, None, chem, cfg, heat=heat)
        temps.append(state.bodies.body_temp[:, 0])
    core = torch.stack(temps)
    assert core[:, 3].min() > core[:, 2].min()
    assert core[:, 1].max() > cfg.body.temp_comfort_hi
    assert state.bodies.alive[:, 0].bool().tolist() == [True, False, True, True]
