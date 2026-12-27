"""Exercise ray vision through the native observation and scripted forager interfaces."""

import numpy as np
import torch
from _bodies_helpers import _bodies, _cells, _mid, _rays

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.genome_io import tile_genome
from evolutionary_neural_networks.brains.io import BrainObs
from evolutionary_neural_networks.scenarios.scripted import ReactiveForager
from evolutionary_neural_networks.scenarios.world import WorldConfig, init_world, step_world
from evolutionary_neural_networks.sim_adapter.agents import BodyConfig, sense_all
from evolutionary_neural_networks.sim_adapter.cells import Config, initial_cells
from evolutionary_neural_networks.tensors import updated

_CENTER_RAY = 13
LEFT, RIGHT = 0, 8


def _empty_world(chem, shape=(32, 16, 32)):
    cells = initial_cells(Config(*shape), chem)
    cells.material.fill_(chem.names.index("air"))
    return cells


def test_foveated_ray_spots_distant_fruit_and_occludes_behind_rock(chem):
    fruit = chem.names.index("fruit")
    rock = chem.names.index("rock")
    cells = _empty_world(chem)
    cells = cells.replace(material=updated(cells.material, (22, 6, 10), fruit))
    bodies = _bodies([(4, 6, 10), (4, 6, 10)], [0, 0], alive=[True, False])
    rays = _rays(cells, bodies, chem, 24)
    assert rays.shape == (2, 27, 10)
    np.testing.assert_array_equal(rays[1], 0.0)
    hit = rays[0, _CENTER_RAY]
    want_rgb = np.asarray(chem.color[fruit], dtype=np.float32) / 255.0
    np.testing.assert_allclose(hit[:3], want_rgb, atol=1e-5)
    np.testing.assert_allclose(hit[7], 1.0 / (1.0 + 18.0), atol=1e-5)
    assert hit[8] == 0.0 and hit[9] == 0.0
    # Place rock between eye (x=4) and fruit (x=22): rock at x=9 (d=5) must occlude the fruit.
    occluded = cells.replace(material=updated(cells.material, (9, 6, 10), rock))
    rays_occ = _rays(occluded, bodies, chem, 24)
    hit_occ = rays_occ[0, _CENTER_RAY]
    rock_rgb = np.asarray(chem.color[rock], dtype=np.float32) / 255.0
    np.testing.assert_allclose(hit_occ[:3], rock_rgb, atol=1e-5)
    np.testing.assert_allclose(hit_occ[7], 1.0 / (1.0 + 5.0), atol=1e-5)


def test_rays_hit_the_first_face_of_a_sealed_corner(chem):
    cells = _empty_world(chem)
    bodies = _bodies([(4, 4, 4)], [0])
    rock, soil, fruit = map(chem.names.index, ("rock", "soil", "fruit"))
    mat = cells.material
    mat[5, 4, 4], mat[4, 4, 5], mat[5, 4, 5] = rock, soil, fruit
    rays = _rays(cells, bodies, chem, 1)
    # At 32 degrees the ray exits the eye voxel through the front. At 50 it exits through the right side.
    for index, expected in ((_CENTER_RAY + 3, rock), (_CENTER_RAY + 4, soil)):
        hit = np.asarray(rays[0, index])
        np.testing.assert_allclose(hit[:3], np.asarray(chem.color[expected]) / 255.0, atol=1e-6)
        assert hit[7] == 0.5


def test_shallow_ray_hits_a_body_between_integer_distances(chem):
    cells = _empty_world(chem)
    cells = cells.replace(material=updated(cells.material, (8, 4, 5), chem.names.index("fruit")))
    bodies = _bodies([(4, 4, 4), (8, 4, 4)], [0, 2])

    # The 8-degree ray enters the body's cell at distance 3.53 and leaves it at 3.59.
    short, long = _rays(cells, bodies, chem, 3), _rays(cells, bodies, chem, 4)
    np.testing.assert_array_equal(short[0, _CENTER_RAY + 1], 0.0)
    hit = np.asarray(long[0, _CENTER_RAY + 1])
    assert hit[9] == 1.0 and hit[7] == np.float32(0.2)


def test_foveated_ray_spots_distant_agent_and_integrates_with_sense_all(chem):
    cells = _empty_world(chem)
    bodies = _bodies([(4, 6, 10), (19, 6, 10)], [0, 2])
    cfg_patch = BodyConfig(vision_rays=False)
    cfg_rays = BodyConfig(vision_rays=True, vision_range=24)
    sp_patch, sc_patch, aim_patch = sense_all(cells, bodies, chem, cfg_patch)
    sp_rays, sc_rays, aim_rays = sense_all(cells, bodies, chem, cfg_rays)
    assert sp_rays.shape == (2, 54, 10)
    np.testing.assert_allclose(np.asarray(sp_rays[:, :27, :]), np.asarray(sp_patch[:, :27, :]))
    np.testing.assert_allclose(np.asarray(sc_rays), np.asarray(sc_patch))
    np.testing.assert_allclose(np.asarray(aim_rays), np.asarray(aim_patch))
    # Both agents face each other at distance 15 along x and detect presence on the center ray.
    for idx in (0, 1):
        center = np.asarray(sp_rays[idx, 27 + _CENTER_RAY])
        assert center[8] == 0.0 and center[9] == 1.0
        np.testing.assert_allclose(center[7], 1.0 / (1.0 + 15.0), atol=1e-5)


def test_shallow_pitch_rays_spot_elevated_and_lower_food_and_reactive_steers(chem):
    fruit = chem.names.index("fruit")
    sand = chem.names.index("sand")
    cells = _empty_world(chem)
    # Agent stands on a dune edge (y=5 platform at x<=6) looking across a y=4 valley to fruit at (14, 5, 10) (dy=-1).
    cells.material[:, 4] = sand
    cells.material[:7, 5] = sand
    cells.material[14, 5, 10] = fruit
    bodies = _bodies([(4, 6, 10)], [0])
    cfg = BodyConfig(vision_rays=True, vision_range=24)
    sp, sc, aim = sense_all(cells, bodies, chem, cfg)
    down_center = 4
    hit = np.asarray(sp[0, 27 + down_center])
    want_rgb = np.asarray(chem.color[fruit], dtype=np.float32) / 255.0
    np.testing.assert_allclose(hit[:3], want_rgb, atol=1e-5)
    assert hit[7] > 0.0 and hit[8] == 0.0

    agent = ReactiveForager(vision_rays=True)
    obs = BrainObs(
        spatial=sp[0], scalar=sc[0], aim_features=aim[0], reward_delta=torch.tensor(0.0), born=torch.tensor(False)
    )
    act, _ = agent.apply(agent.default_params(), agent.initialize_carry(rng.key(0)), obs)
    logits = np.asarray(act.logits)
    assert logits[1] > 0.33 and abs(logits[0]) < 0.33

    # Also verify upward +6 deg ray spots fruit 1 voxel higher at distance 10.
    cells.material[14, 5, 10] = chem.names.index("air")
    cells.material[14, 7, 10] = fruit
    sp_up, _, _ = sense_all(cells, bodies, chem, cfg)
    up_center = 22
    hit_up = np.asarray(sp_up[0, 27 + up_center])
    np.testing.assert_allclose(hit_up[:3], want_rgb, atol=1e-5)
    assert hit_up[7] > 0.0 and hit_up[8] == 0.0


def test_reactive_forager_rays_reaches_diagonal_food_without_livelock(chem) -> None:
    """Wide-angle diagonal food at `(3, 3)` causes sidestepping and eating rather than R/L turning livelock."""

    grid = Config(16, 10, 16)
    cells = initial_cells(grid, chem)
    cells.material[1:-1, 1:3, 1:-1] = chem.names.index("soil")
    cells.material[8, 3, 8] = chem.names.index("fruit")
    cfg = WorldConfig(grid=grid, body=BodyConfig(vision_rays=True, vision_range=24), max_agents=1, physics_ticks=1)
    brain = ReactiveForager(vision_rays=True)
    state = init_world(
        cfg, chem, brain, rng.key(0), spawn_pos=torch.tensor([[5, 3, 5]], dtype=torch.int32), cells=cells
    )
    state = state.replace(bodies=state.bodies.replace(facing=torch.zeros(1, dtype=torch.int32)))
    params = tile_genome(brain.default_params(), 1)
    total_food = 0.0
    for _ in range(16):
        state, metrics = step_world(state, params, chem, brain, cfg, rate_tick=state.tick)
        total_food += float(metrics["food_eaten"][0])
    assert total_food > 0.0
    assert tuple(state.bodies.pos[0].tolist()) != (5, 3, 5)


def test_rays_turn_with_the_body(chem) -> None:
    """The first and last yaw look 50 degrees to the left and right, and each pitch row looks to its own side."""
    cells = _cells(chem, size=16)
    cells.material.zero_()
    cells.light.fill_(0.5)
    ahead, right = [(1, 0), (0, 1), (-1, 0), (0, -1)], [(0, 1), (-1, 0), (0, -1), (1, 0)]
    sand = _mid(chem, "sand")
    for facing in range(4):
        (fx, fz), (rx, rz) = ahead[facing], right[facing]
        beside = updated(cells.material, (8 + fx + rx, 8, 8 + fz + rz), sand)
        bodies = _bodies([(8, 8, 8)], facing=[facing])
        rays = _rays(cells.replace(material=beside), bodies, chem, 12)[0].reshape(3, 9, 10)
        hit = np.asarray(rays[1, :, 7]) > 0
        assert hit[RIGHT] and not hit[LEFT], facing
        assert float(rays[1, RIGHT, 7]) == 0.5 and float(rays[1, RIGHT, 6]) == 0.5  # One step away, and the light.
        np.testing.assert_array_equal(rays[1, LEFT], 0)
    # The ray at 8 degrees leaves the world at (15, 8, 9), so it never sees the sand next to that cell.
    edge = cells.replace(material=updated(cells.material, (15, 8, 10), sand))
    rays = _rays(edge, _bodies([(8, 8, 8)]), chem, 12)[0].reshape(3, 9, 10)
    assert float(rays[1, 5, 7]) == 0 and float(rays[1, 6, 7]) > 0
    floor = cells.replace(material=updated(cells.material, (slice(None), 7), sand))
    rows = np.asarray(_rays(floor, _bodies([(8, 8, 8)]), chem, 7)[0, :, 7]).reshape(3, 9)
    assert (rows[0] > 0).any() and not rows[1:].any()
