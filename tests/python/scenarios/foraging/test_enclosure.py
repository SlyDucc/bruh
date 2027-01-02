"""Check occupied geometry separately from wind reduction, survival and the origin of a shelter."""

from dataclasses import replace

import numpy as np
import torch

from evolutionary_neural_networks.scenarios.foraging import checkpoint, climate, enclosure
from evolutionary_neural_networks.scenarios.foraging.weather import Climate, Weather
from evolutionary_neural_networks.scenarios.stage_common import world_sequence
from evolutionary_neural_networks.scenarios.world import resolve_step
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog


def test_neighbors_distinguish_each_world_and_face_at_non_square_strides():
    grid = torch.arange(2 * 8 * 6 * 10).view(2, 8, 6, 10)
    positions = torch.tensor([[[1, 2, 3], [5, 4, 1]], [[6, 3, 8], [2, 1, 4]]], dtype=torch.int32)
    faces = enclosure.neighbors(grid, positions)
    for i, world in enumerate(positions.tolist()):
        for j, (x, y, z) in enumerate(world):
            center = grid[i, x, y, z]
            assert torch.equal(faces[i, j] - center, torch.tensor([-60, 60, -1, 1, 10, -10, 10 if y == 4 else 20]))


def test_occupancy_ignores_the_shell_powder_and_dead_bodies_and_restarts_after_a_move():
    chem = compile_catalog(device="cpu")
    faces = np.full((1, 9, 1, 7), chem.names.index("wood"))
    track = np.zeros((1, 9, 1, 17))
    track[:, :-1, :, 11] = 1
    track[:, 3:, :, 6] = 1
    faces[0, 5, 0, 4] = chem.names.index("air")
    faces[0, 6, 0, 2] = chem.names.index("bedrock")
    faces[0, 7, 0, 1] = chem.names.index("ash")
    assert enclosure.measure(faces, track, chem) == dict(
        open_top_steps=[0, 0, 0, 0, 1],
        roofed_steps=[0, 0, 0, 2, 5],
        enclosed_bodies=1,
        longest_stay=3,
        enclosed_steps_with_powders=6,
        higher_ceiling_steps=1,
    )


def _cold_front():
    clock = Climate(320, low=-40, reach=3, wind_turn_steps=10, max_active=0.2, heat_per_energy=0.6)
    trial = climate.Trial(clock, years=1, side=20, habitat="wind_plain", survival=True, compacted_soil=True)
    state, seeds, chem, cfg = next(trial.ecosystem().worlds(checkpoint.initialize(7), world_sequence(150, 4)))
    cells = state.cells.material
    wood = chem.names.index("wood")
    cells[:, 1:-1, 3:-1, 1:-1] = chem.names.index("air")
    state.cells.temp.fill_(20)
    state.bodies.pos[:] = torch.tensor([[6, 3, 6], [14, 3, 14]])
    state.bodies.energy.fill_(cfg.body.max_energy)
    state.bodies.body_temp.fill_(32)
    # Opposed walls, open top, missing wall, and a complete enclosure. One cap supports the roof span.
    cells[:, 5, 3, 6] = cells[:, 7, 3, 6] = wood
    cells[1:, 6, 3, 5] = wood
    cells[[1, 3], 6, 3, 7] = wood
    cells[2:, 5:7, 4, 6] = wood
    state = state.replace(step=state.step + 80, bodies=state.bodies.continuous())
    return state, Weather.prepare(clock, state.cells, chem, seeds), chem, cfg


def test_heat_exchange_distinguishes_an_open_side_and_an_open_top_in_changing_wind():
    state, weather, chem, cfg = _cold_front()
    commands = torch.zeros(4, 2, 13)
    effort = torch.ones_like(state.bodies.energy)
    directions = set()
    for _ in range(160):
        _, heat = weather.apply(state)
        heat = replace(heat, effort=effort, active_cost=torch.empty_like(effort))
        state, _, _ = resolve_step(state, commands, None, chem, cfg, heat=heat)
        directions.add(heat.direction[-1].item())
        assert heat.readings[-1, 0, 6] == 0
    assert len(directions) == 4
    assert state.bodies.alive[:, 0].bool().tolist() == [False, False, False, True]
    assert state.bodies.energy[:, 0].min() > 0
    assert state.cells.material[-1, 6, 4, 6] == chem.names.index("wood")
