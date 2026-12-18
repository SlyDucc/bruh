"""Unit tests for foveated forward raycasting (`matter.agents.rays`) and `sense_all` integration."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.agents.bodies import Bodies, BodyConfig
from evolutionary_neural_networks.matter.agents.rays import N_RAYS, PITCH_ANGLES_DEG, YAW_ANGLES_DEG, cast_rays_all
from evolutionary_neural_networks.matter.agents.senses import _mat_table, sense_all
from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import compile_catalog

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
    assert hit[8] == 1.0 and hit[9] == 0.0
    # Place rock between eye (x=4) and fruit (x=22): rock at x=9 (d=5) must occlude the fruit.
    occluded = cells.replace(material=cells.material.at[9, 6, 10].set(rock))
    rays_occ = np.asarray(cast_rays_all(occluded, bodies, chem, _mat_table(chem), 24))
    hit_occ = rays_occ[0, _CENTER_RAY]
    rock_rgb = np.asarray(chem.color[rock], dtype=np.float32) / 255.0
    np.testing.assert_allclose(hit_occ[:3], rock_rgb, atol=1e-5)
    np.testing.assert_allclose(hit_occ[7], 1.0 / (1.0 + 5.0), atol=1e-5)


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
        assert center[8] == 1.0 and center[9] == 1.0
        np.testing.assert_allclose(center[7], 1.0 / (1.0 + 15.0), atol=1e-5)
