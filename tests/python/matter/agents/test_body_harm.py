"""Check harm, healing, limits, burial, and support for one body per rule."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _bodies_helpers import _bodies, _cells

from evolutionary_neural_networks.matter.agents.bodies import (
    BodyConfig,
    apply_body_effects,
    compute_grounded,
    occupancy_mask,
    resolve_burial,
)

pytestmark = pytest.mark.xdist_group("passes")

CFG = BodyConfig()
AWAY = (3, 3, 3)


def _harm(chem, cells, bodies, extra=0.0):
    """Return the bodies and rewards after one step of body effects without step costs."""
    zeros = jnp.zeros_like(bodies.energy)
    run = jax.jit(lambda b, c, x: apply_body_effects(b, c, chem, CFG, bodies.energy, bodies.health, zeros, zeros + x))
    return run(bodies, cells, extra)


def test_fire_harms_from_every_side_once(chem) -> None:
    sides = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    fires = [tuple(p + s for p, s in zip(AWAY, side, strict=True)) for side in sides]
    bodies = _bodies([AWAY], energy=[50.0])
    for fire in fires:
        assert float(_harm(chem, _cells(chem, {fire: "fire"}), bodies)[0].health[0]) == 95, fire
    # The worst neighbor counts, not the sum, and other damage adds to it.
    assert float(_harm(chem, _cells(chem, dict.fromkeys(fires, "fire")), bodies, 7.0)[0].health[0]) == 100 - 5 - 7


def test_limits_of_energy_health_and_temperature(chem) -> None:
    """The bodies are well fed, hungry, over both limits, out of energy, cold, and dead."""
    bodies = _bodies(
        [(1 + i, 1, 1) for i in range(6)],
        energy=[80.0, 70.0, 170.0, -3.0, 50.0, 170.0],
        health=[50.0, 50.0, 100.0, 50.0, 50.0, 30.0],
        temps=[20.0, 20.0, 20.0, 20.0, -20.0, 90.0],
        alive=[True] * 5 + [False],
    )
    after, reward = _harm(chem, _cells(chem), bodies)
    cold = 0.85 * -20 + 0.15 * 20
    chill = CFG.temp_harm_rate * (CFG.temp_comfort_lo - cold)
    np.testing.assert_allclose(after.energy, [80, 70, 150, 0, 50, 170])
    np.testing.assert_allclose(after.health, [50.5, 50, 100, 46, 50 - chill, 30], rtol=1e-6)
    np.testing.assert_allclose(after.body_temp, [20, 20, 20, 20, cold, 90], rtol=1e-6)
    np.testing.assert_allclose(reward, [0.5, 0, -20, 3 - 4, -chill, 0], rtol=1e-5)
    np.testing.assert_array_equal(after.alive, [True] * 5 + [False])


def test_a_body_breathes_with_only_its_airway_under_water(chem) -> None:
    bodies = _bodies([AWAY]).replace(oxygen=jnp.array([0.5]))
    after, _ = _harm(chem, _cells(chem, {(3, 4, 3): "water"}), bodies)
    assert float(after.oxygen[0]) == 0.5 + CFG.oxygen_recovery


def test_burial_under_a_body_and_under_the_top(chem) -> None:
    """A buried body stays and takes damage below another body and below the top shell. A dead one is left alone."""
    cells = _cells(chem, {(2, 2, 2): "sand", (4, 6, 4): "sand", (6, 2, 6): "sand"})
    cells = cells.replace(material=cells.material.at[:, 7].set(0))  # Air in the top shell.
    bodies = _bodies([(2, 2, 2), (2, 3, 2), (4, 6, 4), (6, 2, 6)], alive=[True, True, True, False])
    after, crush = jax.jit(lambda b, c: resolve_burial(b, c, chem, CFG))(bodies, cells)
    np.testing.assert_array_equal(after.pos, bodies.pos)
    np.testing.assert_allclose(crush, [CFG.crush_damage, 0, CFG.crush_damage, 0])


def test_support_and_occupancy_count_only_living_bodies(chem) -> None:
    """The bodies stand on a living body, stand on a dead one, float in water, and hang in the air."""
    cells = _cells(chem, {(5, 4, 5): "water"})
    spots = [(2, 4, 2), (2, 3, 2), (4, 4, 4), (4, 3, 4), (5, 4, 5), (1, 4, 1)]
    bodies = _bodies(spots, alive=[True, True, True, False, True, True])
    grounded = compute_grounded(bodies, cells, chem)
    assert np.asarray(grounded)[[0, 2, 4, 5]].tolist() == [True, False, True, False]
    shared = _bodies([AWAY, AWAY], alive=[True, False])  # A dead body does not hide the living one in its cell.
    assert bool(occupancy_mask(shared, (8, 8, 8))[AWAY])
