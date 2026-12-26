"""Check the exact values of the body scalars, wet colors, hearing, and long-range rays."""

import jax.numpy as jnp
import numpy as np
import pytest
from _senses_helpers import _bodies, _cells, _mid

from evolutionary_neural_networks.matter.agents.bodies import BodyConfig
from evolutionary_neural_networks.matter.agents.rays import N_RAYS, YAW_ANGLES_DEG, cast_rays_all
from evolutionary_neural_networks.matter.agents.senses import _ear_scalars, _mat_table

pytestmark = pytest.mark.xdist_group("passes")

LEFT, RIGHT = 0, len(YAW_ANGLES_DEG) - 1


def test_body_scalars(chem, canonical_pass_jits) -> None:
    """Energy counts from its limit of 150, health from 100, and body temperature from 20 degrees."""
    bodies = _bodies([(3, 1, 3), (5, 1, 5)], facing=[2, 0]).replace(
        energy=jnp.array([75.0, 0.0]),
        health=jnp.array([40.0, 100.0]),
        body_temp=jnp.array([45.0, 20.0]),
        grounded=jnp.array([True, False]),
        oxygen=jnp.array([0.25, 1.0]),
    )
    _, scalar, _ = canonical_pass_jits["sense_all"](_cells(chem), bodies)
    want = [0.5, 0.4, np.tanh(0.5), 1, 0, 0, 1, 0] + [0] * 7 + [0.25]
    np.testing.assert_allclose(scalar[0], want, atol=1e-6)
    np.testing.assert_allclose(scalar[1, :8], [0, 1, 0, 0, 1, 0, 0, 0], atol=1e-6)


def test_wet_soil_looks_darker_near_and_far(chem, canonical_pass_jits) -> None:
    cells = _cells(chem, {(4, 1, 3): "soil"})
    cells = cells.replace(moisture=cells.moisture.at[4, 1, 3].set(255))
    bodies = _bodies([(3, 1, 3)])
    wet = 0.65 * np.asarray(chem.color[_mid(chem, "soil")], np.float32) / 255
    _, _, aim = canonical_pass_jits["sense_all"](cells, bodies)
    np.testing.assert_allclose(aim[0, :3], wet, atol=1e-6)
    rays = cast_rays_all(cells, bodies, chem, _mat_table(chem), 6)
    np.testing.assert_allclose(rays[0, N_RAYS // 2, :3], wet, atol=1e-6)


def test_hearing(chem) -> None:
    """A listener hears each other living body with a weight that falls with distance, up to twice the radius."""
    cfg = BodyConfig(signal_channels=2, hearing_radius=4.0)
    spots = [(1, 1, 1), (4, 1, 1), (1, 1, 9), (1, 1, 10), (2, 1, 1)]
    bodies = _bodies(spots, facing=[1, 0, 0, 0, 0], alive=[True] * 4 + [False])
    bodies = bodies.replace(signal=jnp.array([[9.0, 9.0], [0.3, 0.4], [0.0, -1.0], [9.0, 9.0], [9.0, 9.0]]))
    ears = _ear_scalars(bodies, cfg)
    near, far = 1 / (1 + 3 / 4), 1 / (1 + 8 / 4)  # Bodies 1 and 2. Body 3 is out of reach, and body 4 is dead.
    loud = 0.5 * near + 1.0 * far
    # The listener faces +z, so body 2 is ahead of it, and body 1 on +x is on its left.
    want = [np.tanh(0.3 * near), np.tanh(0.4 * near - far), far / loud, -0.5 * near / loud]
    np.testing.assert_allclose(ears[0], want, rtol=1e-5)
    np.testing.assert_array_equal(ears[4], 0)
    one_channel = bodies.replace(
        signal=bodies.signal[:, :1]
    )  # A world saved with fewer channels reads zero in the rest.
    heard = _ear_scalars(one_channel, cfg)[0]
    assert heard.shape == (4,)
    np.testing.assert_allclose(heard[:2], [np.tanh(0.3 * near), 0], rtol=1e-5)
    silent = np.asarray(_ear_scalars(bodies, BodyConfig(signal_channels=2, allow_hear=False)))
    assert silent.tobytes() == bytes(silent.nbytes)  # A negative zero reveals a sign to a deaf listener.


def test_rays_turn_with_the_body(chem) -> None:
    """The first and last yaw look 50 degrees to the left and right, and each pitch row looks to its own side."""
    cells = _cells(chem, size=16)
    cells = cells.replace(material=cells.material * 0, light=cells.light.at[...].set(0.5))
    ahead, right = [(1, 0), (0, 1), (-1, 0), (0, -1)], [(0, 1), (-1, 0), (0, -1), (1, 0)]
    sand = _mid(chem, "sand")
    for facing in range(4):
        (fx, fz), (rx, rz) = ahead[facing], right[facing]
        beside = cells.material.at[8 + fx + rx, 8, 8 + fz + rz].set(sand)
        bodies = _bodies([(8, 8, 8)], facing=[facing])
        rays = cast_rays_all(cells.replace(material=beside), bodies, chem, _mat_table(chem), 12)[0].reshape(3, 9, 10)
        hit = np.asarray(rays[1, :, 7]) > 0
        assert hit[RIGHT] and not hit[LEFT], facing
        assert float(rays[1, RIGHT, 7]) == 0.5 and float(rays[1, RIGHT, 6]) == 0.5  # One step away, and the light.
        np.testing.assert_array_equal(rays[1, LEFT], 0)  # This ray leaves the world without a hit.
    # The ray at 8 degrees leaves the world at (15, 8, 9), so it never sees the sand next to that cell.
    edge = cells.replace(material=cells.material.at[15, 8, 10].set(sand))
    rays = cast_rays_all(edge, _bodies([(8, 8, 8)]), chem, _mat_table(chem), 12)[0].reshape(3, 9, 10)
    assert float(rays[1, YAW_ANGLES_DEG.index(8.0), 7]) == 0 and float(rays[1, YAW_ANGLES_DEG.index(18.0), 7]) > 0
    floor = cells.replace(material=cells.material.at[:, 7].set(sand))
    rows = np.asarray(cast_rays_all(floor, _bodies([(8, 8, 8)]), chem, _mat_table(chem), 7)[0, :, 7]).reshape(3, 9)
    assert (rows[0] > 0).any() and not rows[1:].any()  # Only the first pitch row looks down.
