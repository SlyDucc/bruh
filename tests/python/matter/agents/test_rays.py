"""Unit tests for foveated forward raycasting (`matter.agents.rays`) and `sense_all` integration."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.io import BrainObs
from evolutionary_neural_networks.matter.agents.bodies import Bodies, BodyConfig
from evolutionary_neural_networks.matter.agents.rays import (
    N_RAYS,
    PITCH_ANGLES_DEG,
    YAW_ANGLES_DEG,
    _ray_proximity,
    cast_rays_all,
)
from evolutionary_neural_networks.matter.agents.senses import _mat_table, sense_all
from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.scripted import ReactiveForager

_CENTER_RAY = PITCH_ANGLES_DEG.index(0.0) * len(YAW_ANGLES_DEG) + YAW_ANGLES_DEG.index(0.0)


def _empty_world(chem, shape=(32, 16, 32)):
    cells = initial_cells(Config(*shape), chem)
    air = chem.names.index("air")
    return cells.replace(material=jnp.full(shape, air, dtype=jnp.uint8))


def _bodies(positions, facings, alive=None):
    n = len(positions)
    if alive is None:
        alive = [True] * n
    return Bodies(
        pos=jnp.asarray(positions, dtype=jnp.int32),
        facing=jnp.asarray(facings, dtype=jnp.int32),
        energy=jnp.full((n,), 100.0, dtype=jnp.float32),
        health=jnp.full((n,), 100.0, dtype=jnp.float32),
        body_temp=jnp.full((n,), 20.0, dtype=jnp.float32),
        grounded=jnp.ones((n,), dtype=jnp.bool_),
        inv_mat=jnp.zeros((n, 1), dtype=jnp.uint8),
        inv_temp=jnp.full((n, 1), 20.0, dtype=jnp.bfloat16),
        inv_age=jnp.zeros((n, 1), dtype=jnp.uint8),
        inv_burn=jnp.zeros((n, 1), dtype=jnp.uint8),
        inv_has=jnp.zeros((n, 1), dtype=jnp.bool_),
        alive=jnp.asarray(alive, dtype=jnp.bool_),
    )


def test_ray_proximity_rounds_the_bucket_like_native_float32():
    # A straight ray enters each voxel half a cell before its center. Avoid building a 2**24-cell table.
    limit = 1 << 24
    entry = np.array([limit - 1.5, limit - 0.5, limit + 0.5, limit + 1.5])
    proximity = _ray_proximity(entry, limit + 1)
    expected = np.float32(2.0**-24)
    assert proximity.dtype == np.float32
    np.testing.assert_array_equal(proximity, [expected, expected, expected, 0])
    np.testing.assert_array_equal(_ray_proximity(entry, limit), [expected, expected, 0, 0])


def test_foveated_ray_spots_distant_fruit_and_occludes_behind_rock():
    chem = compile_catalog()
    fruit = chem.names.index("fruit")
    rock = chem.names.index("rock")
    cells = _empty_world(chem)
    cells = cells.replace(material=cells.material.at[22, 6, 10].set(fruit))
    bodies = _bodies([(4, 6, 10), (4, 6, 10)], [0, 0], alive=[True, False])
    rays = np.asarray(jax.jit(lambda c, b: cast_rays_all(c, b, chem, _mat_table(chem), 24))(cells, bodies))
    assert rays.shape == (2, N_RAYS, 10)
    np.testing.assert_array_equal(rays[1], 0.0)
    hit = rays[0, _CENTER_RAY]
    want_rgb = np.asarray(chem.color[fruit], dtype=np.float32) / 255.0
    np.testing.assert_allclose(hit[:3], want_rgb, atol=1e-5)
    np.testing.assert_allclose(hit[7], 1.0 / (1.0 + 18.0), atol=1e-5)
    assert hit[8] == 0.0 and hit[9] == 0.0
    # Place rock between eye (x=4) and fruit (x=22): rock at x=9 (d=5) must occlude the fruit.
    occluded = cells.replace(material=cells.material.at[9, 6, 10].set(rock))
    rays_occ = np.asarray(cast_rays_all(occluded, bodies, chem, _mat_table(chem), 24))
    hit_occ = rays_occ[0, _CENTER_RAY]
    rock_rgb = np.asarray(chem.color[rock], dtype=np.float32) / 255.0
    np.testing.assert_allclose(hit_occ[:3], rock_rgb, atol=1e-5)
    np.testing.assert_allclose(hit_occ[7], 1.0 / (1.0 + 5.0), atol=1e-5)


def test_rays_hit_the_first_face_of_a_sealed_corner(chem):
    cells = _empty_world(chem)
    bodies = _bodies([(4, 4, 4)], [0])
    rock, soil, fruit = map(chem.names.index, ("rock", "soil", "fruit"))
    mat = np.array(cells.material)
    mat[5, 4, 4], mat[4, 4, 5], mat[5, 4, 5] = rock, soil, fruit
    cast = jax.jit(lambda c, b: cast_rays_all(c, b, chem, _mat_table(chem), vision_range=1))
    rays = cast(cells.replace(material=jnp.asarray(mat)), bodies)
    # At 32 degrees the ray exits the eye voxel through the front. At 50 it exits through the right side.
    for index, expected in ((_CENTER_RAY + 3, rock), (_CENTER_RAY + 4, soil)):
        hit = np.asarray(rays[0, index])
        np.testing.assert_allclose(hit[:3], np.asarray(chem.color[expected]) / 255.0, atol=1e-6)
        assert hit[7] == 0.5


def test_shallow_ray_hits_a_body_between_integer_distances(chem):
    cells = _empty_world(chem)
    cells = cells.replace(material=cells.material.at[8, 4, 5].set(chem.names.index("fruit")))
    bodies = _bodies([(4, 4, 4), (8, 4, 4)], [0, 2])

    # The 8-degree ray enters the body's cell at distance 3.53 and leaves it at 3.59.
    @jax.jit
    def cast(c, b):
        table = _mat_table(chem)
        return cast_rays_all(c, b, chem, table, 3), cast_rays_all(c, b, chem, table, 4)

    short, long = cast(cells, bodies)
    np.testing.assert_array_equal(short[0, _CENTER_RAY + 1], 0.0)
    hit = np.asarray(long[0, _CENTER_RAY + 1])
    assert hit[9] == 1.0 and hit[7] == np.float32(0.2)


def test_foveated_ray_spots_distant_agent_and_integrates_with_sense_all():
    chem = compile_catalog()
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


def test_shallow_pitch_rays_spot_elevated_and_lower_food_and_reactive_steers():
    chem = compile_catalog()
    fruit = chem.names.index("fruit")
    sand = chem.names.index("sand")
    cells = _empty_world(chem)
    # Agent stands on a dune edge (y=5 platform at x<=6) looking across a y=4 valley to fruit at (14, 5, 10) (dy=-1).
    mat = cells.material.at[:, 4, :].set(sand).at[:7, 5, :].set(sand).at[14, 5, 10].set(fruit)
    cells = cells.replace(material=mat)
    bodies = _bodies([(4, 6, 10)], [0])
    cfg = BodyConfig(vision_rays=True, vision_range=24)
    sp, sc, aim = sense_all(cells, bodies, chem, cfg)
    down_center = 0 * len(YAW_ANGLES_DEG) + YAW_ANGLES_DEG.index(0.0)
    hit = np.asarray(sp[0, 27 + down_center])
    want_rgb = np.asarray(chem.color[fruit], dtype=np.float32) / 255.0
    np.testing.assert_allclose(hit[:3], want_rgb, atol=1e-5)
    assert hit[7] > 0.0 and hit[8] == 0.0

    # ReactiveForager(vision_rays=True) walks forward toward the downward-center fruit ray instead of turning back.
    agent = ReactiveForager(vision_rays=True)
    obs = BrainObs(
        spatial=sp[0], scalar=sc[0], aim_features=aim[0], reward_delta=jnp.float32(0.0), born=jnp.bool_(False)
    )
    act, _ = agent.apply(agent.default_params(), agent.initialize_carry(jax.random.PRNGKey(0)), obs)
    logits = np.asarray(act.logits)
    assert logits[1] > 0.33 and abs(logits[0]) < 0.33

    # Also verify upward +6 deg ray spots fruit 1 voxel higher at distance 10.
    cells_up = cells.replace(
        material=cells.material.at[14, 5, 10].set(chem.names.index("air")).at[14, 7, 10].set(fruit)
    )
    sp_up, _, _ = sense_all(cells_up, bodies, chem, cfg)
    up_center = 2 * len(YAW_ANGLES_DEG) + YAW_ANGLES_DEG.index(0.0)
    hit_up = np.asarray(sp_up[0, 27 + up_center])
    np.testing.assert_allclose(hit_up[:3], want_rgb, atol=1e-5)
    assert hit_up[7] > 0.0 and hit_up[8] == 0.0


def test_reactive_forager_rays_reaches_diagonal_food_without_livelock() -> None:
    """Wide-angle diagonal food at `(3, 3)` causes sidestepping and eating rather than R/L turning livelock."""
    from evolutionary_neural_networks.brains.genome_io import tile_genome
    from evolutionary_neural_networks.matter.scripted import ReactiveForager
    from evolutionary_neural_networks.matter.world import WorldConfig, init_world, step_world

    chem = compile_catalog()
    grid = Config(16, 10, 16)
    base = initial_cells(grid, chem)
    mat = np.array(base.material)
    mat[1:-1, 1:3, 1:-1] = chem.names.index("soil")
    mat[8, 3, 8] = chem.names.index("fruit")
    cells = base.replace(material=jnp.asarray(mat, jnp.uint8))
    cfg = WorldConfig(grid=grid, body=BodyConfig(vision_rays=True, vision_range=24), max_agents=1, physics_ticks=1)
    brain = ReactiveForager(vision_rays=True)
    s0 = init_world(cfg, chem, brain, jax.random.PRNGKey(0), spawn_pos=np.asarray([[5, 3, 5]], np.int32), cells=cells)
    s0 = s0.replace(bodies=s0.bodies.replace(facing=jnp.asarray([0], jnp.int32)))
    params = tile_genome(brain.default_params(), 1)

    @jax.jit
    def run(state0):
        def body(state, _):
            nxt, metrics = step_world(state, params, chem, brain, cfg, rate_tick=state.tick)
            return nxt, metrics["food_eaten"][0]

        end, foods = jax.lax.scan(body, state0, None, length=16)
        return end.bodies.pos[0], foods.sum()

    end_pos, total_food = run(s0)
    assert float(total_food) > 0.0
    assert tuple(int(v) for v in np.asarray(end_pos)) != (5, 3, 5)
