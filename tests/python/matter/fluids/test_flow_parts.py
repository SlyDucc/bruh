"""Check single parts of the ADR 0020 solver against hand-worked values."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _cells_move_helpers import _cells_with_fields

from evolutionary_neural_networks.matter.cells import interior_mask
from evolutionary_neural_networks.matter.fluids import parcels
from evolutionary_neural_networks.matter.fluids.diffusion import gas_diffusion_pass
from evolutionary_neural_networks.matter.fluids.flow import (
    enable_flow,
    flow_pass,
)
from evolutionary_neural_networks.matter.fluids.pressure import project_velocity
from sim import native

_counterflow = native.reference_function("fluids.flow", "_counterflow")
_interface_head = native.reference_function("fluids.flow", "_interface_head")
_predict = native.reference_function("fluids.flow", "_predict")
_spill = native.reference_function("fluids.flow", "_spill")
_transport = native.reference_function("fluids.flow", "_transport")

pytestmark = pytest.mark.xdist_group("passes")

G = parcels.GRAVITY_M_S2


def test_starting_pressure_adds_the_load_above_and_the_gas_head(chem):
    """A gas pocket under a ceiling starts with the head of open gas at the same height."""
    layout = {(2, 1, 2): "water", (2, 2, 2): "water", (4, 5, 4): "rock", (4, 1, 4): "water"}
    cells = _cells_with_fields(chem, 8, layout)
    pressure = np.asarray(enable_flow(cells, chem).pressure_pa)
    step = G * float(chem.cell_size_m)
    air, water = (float(chem.density[chem.names.index(name)]) for name in ("air", "water"))
    open_air = [air * step * (0.5 + 6 - y) for y in range(1, 7)]
    np.testing.assert_allclose(pressure[1, 1:7, 1], open_air, rtol=1e-3)
    np.testing.assert_allclose(pressure[4, 2:5, 4], open_air[1:4], rtol=1e-3)
    np.testing.assert_allclose(pressure[2, 2, 2], (4 * air + 0.5 * water) * step, rtol=1e-3)
    np.testing.assert_allclose(pressure[2, 1, 2], (4 * air + 1.5 * water) * step, rtol=1e-3)
    assert pressure[4, 5, 4] == 0 and np.all(pressure[:, 0] == 0) and np.all(pressure[:, -1] == 0)


def test_walls_slow_the_flow_beside_them(chem):
    cells = enable_flow(_cells_with_fields(chem, 10, {(4, 4, 3): "rock", (5, 4, 3): "rock"}), chem)
    cells = cells.replace(velocity_m_s=cells.velocity_m_s.at[0].set(1.0))
    speed = _predict(cells, chem, parcels.fluid_density(cells, chem))[0]
    assert 0 < speed[4, 4, 4] < speed[4, 4, 5] < 1


def test_viscosity_spreads_a_jet_to_its_neighbors(chem):
    thick = chem.replace(viscosity=jnp.full_like(chem.viscosity, 0.06))
    cells = enable_flow(_cells_with_fields(chem, 10, {}), chem)
    cells = cells.replace(velocity_m_s=cells.velocity_m_s.at[0, 4, 4, 4].set(1.0))
    speed = _predict(cells, thick, parcels.fluid_density(cells, thick))[0]
    dt = float(chem.tick_s)
    shear = 0.06 / float(chem.density[0]) * dt / float(chem.cell_size_m) ** 2
    total = 1 + 6 * shear + 0.25 * dt
    np.testing.assert_allclose(speed[4, 4, 4], 1 / total, rtol=1e-3)
    for near in ((5, 4, 4), (3, 4, 4), (4, 5, 4), (4, 3, 4), (4, 4, 5), (4, 4, 3)):
        np.testing.assert_allclose(speed[near], shear / total, rtol=1e-3)


@pytest.mark.parametrize("axis", [0, 2])
@pytest.mark.parametrize("sign", [1, -1])
def test_water_spills_off_a_ledge_toward_the_opening(chem, axis, sign):
    edge, opening = [4, 4, 4], [4, 4, 4]
    opening[axis] += sign
    layout = {tuple(edge): "water", (4, 3, 4): "rock"}
    # Rock under the other sides leaves one opening.
    for other in ((5, 3, 4), (3, 3, 4), (4, 3, 5), (4, 3, 3)):
        if (other[0], 4, other[2]) != tuple(opening):
            layout[other] = "rock"
    cells = enable_flow(_cells_with_fields(chem, 10, layout), chem)
    air, water = chem.names.index("air"), chem.names.index("water")
    # Water as thick as syrup makes the drag term visible.
    thick = chem.replace(viscosity=chem.viscosity.at[water].set(500.0))
    rho = parcels.fluid_density(cells, thick)
    velocity, spill = _spill(cells, thick, rho, jnp.zeros_like(cells.velocity_m_s))
    face = (axis, *np.minimum(edge, opening))
    assert np.argwhere(np.asarray(spill)).tolist() == [list(face)]
    dt, density = float(chem.tick_s), float(chem.density[water])
    drag = float(thick.viscosity[air] + thick.viscosity[water]) / density / float(chem.cell_size_m) ** 2
    speed = dt * 0.5 * G * (density - float(chem.density[air])) / density / (1 + dt * drag)
    np.testing.assert_allclose(velocity[face], sign * speed, rtol=1e-3)
    away = cells.replace(velocity_m_s=cells.velocity_m_s.at[face].set(-5.0 * sign))
    assert not _spill(away, thick, rho, away.velocity_m_s)[1].any()


@pytest.mark.parametrize("sign", [1, -1])
def test_a_ready_spill_swaps_the_two_parcels(chem, sign):
    cells = _cells_with_fields(chem, 8, {(3, 3, 3): "water"})
    spill = jnp.zeros((3, 8, 8, 8), bool).at[0, 3, 3, 3].set(True)
    still = jnp.zeros((8, 8, 8), bool)
    for ready, target in ((1.0, 4), (0.5, 3)):
        pending = jnp.zeros((3, 8, 8, 8)).at[0, 3, 3, 3].set(sign * ready)
        moved, changed = _transport(cells, pending, spill, still, jax.random.PRNGKey(0))
        assert moved.material[target, 3, 3] == chem.names.index("water")
        assert changed.sum() == (2 if target == 4 else 0)


def test_interface_head_covers_water_surfaces_except_water_above_gas(chem):
    cells = _cells_with_fields(chem, 10, {(4, 4, 4): "water", (4, 5, 4): "water"})
    head = np.asarray(_interface_head(cells, chem, parcels.fluid_density(cells, chem)))
    air, water = (float(chem.density[chem.names.index(name)]) for name in ("air", "water"))
    faces = {
        (axis, 4 - side * (axis == 0), y, 4 - side * (axis == 2)) for axis in (0, 2) for side in (0, 1) for y in (4, 5)
    }
    faces.add((1, 4, 5, 4))
    assert set(map(tuple, np.argwhere(head).tolist())) == faces
    np.testing.assert_allclose(head[head > 0], 0.5 * G * float(chem.cell_size_m) * (water - air), rtol=1e-3)


def test_counterflow_starts_only_at_free_unstable_pairs(chem):
    layout = {(x, 4, 3): "water" for x in (1, 3, 5, 7)}
    layout[7, 3, 3] = "rock"
    cells = enable_flow(_cells_with_fields(chem, 10, layout), chem)
    reserved = ~interior_mask(cells.material.shape)
    reserved = reserved.at[3, 3, 3].set(True).at[5, 4, 3].set(True)
    moved, changed = _counterflow(cells, chem, reserved)
    assert not changed.any()
    air, water = (float(chem.density[chem.names.index(name)]) for name in ("air", "water"))
    speed = float(chem.tick_s) * G * (air - water) / water
    np.testing.assert_allclose(moved.exchange_m_s[1, 3, 3], speed, rtol=1e-2)
    np.testing.assert_allclose(
        moved.exchange_displacement[1, 3, 3], speed * float(chem.tick_s / chem.cell_size_m), rtol=1e-2
    )
    assert np.count_nonzero(moved.exchange_m_s) == np.count_nonzero(moved.exchange_displacement) == 1

    ready = cells.replace(exchange_displacement=cells.exchange_displacement.at[1, 3, 3].set(-1))
    moved, changed = _counterflow(ready, chem, reserved)
    assert np.argwhere(np.asarray(changed)).tolist() == [[1, 3, 3], [1, 4, 3]]
    assert moved.material[1, 3, 3] == chem.names.index("water") and moved.material[1, 4, 3] == chem.names.index("air")


def test_level_surface_step_holds_back_the_flow(chem):
    """The interface threshold only removes speed. It never adds any."""
    cells = _cells_with_fields(chem, 8, {(x, 1, 3): "water" for x in range(1, 4)})
    predicted = jnp.zeros((3, 8, 8, 8)).at[0, 3, 1, 3].set(0.5)
    rest = jnp.zeros((8, 8, 8))
    free, _ = project_velocity(cells, chem, predicted, rest, 0)
    held, _ = project_velocity(cells, chem, predicted, rest, 0, interface_pa=jnp.full((3, 8, 8, 8), 100.0))
    stopped, _ = project_velocity(cells, chem, predicted, rest, 0, interface_pa=jnp.full((3, 8, 8, 8), 1e6))
    assert 0 < held[0, 3, 1, 3] < free[0, 3, 1, 3] == 0.5
    assert not stopped.any()


def test_reserved_gas_does_not_diffuse(chem):
    layout = {(x, y, z): "steam" for x in range(1, 7) for y in range(1, 7) for z in range(1, 4)}
    cells = _cells_with_fields(chem, 8, layout)
    reserved = jnp.zeros(cells.material.shape, bool).at[:4].set(True)
    changed = np.zeros(cells.material.shape, bool)
    for seed in range(16):
        out = gas_diffusion_pass(cells, chem, jax.random.PRNGKey(seed), 1.0, reserved=reserved)
        changed |= np.asarray(out.material != cells.material)
    assert not changed[:4].any() and changed[4:].any()


def test_mixed_parcels_lose_their_motion(chem):
    """A diffusion exchange resets the faces of both parcels, because new matter has no force history."""
    layout = {(x, y, z): "smoke" if z < 4 else "air" for x in range(1, 7) for y in range(1, 7) for z in range(1, 7)}
    level = chem.replace(density=chem.density.at[chem.names.index("smoke")].set(chem.density[0]))
    cells = enable_flow(_cells_with_fields(level, 8, layout), level)
    cells = cells.replace(displacement=cells.displacement.at[2, 1:6, 1:6, 1:6].set(0.5))
    cells = cells.replace(velocity_m_s=cells.velocity_m_s.at[2, 1:6, 1:6, 1:6].set(0.05))
    out = flow_pass(cells, level, jax.random.PRNGKey(0), 0, diffusivity_m2_s=1.0)
    mixed = np.asarray(out.material != cells.material)
    faces = np.asarray(out.displacement[2])
    assert mixed.any() and not faces[mixed].any() and faces[1:6, 1:6, 1:6].any()
