"""The Rust face solver gives the same fluids as the eager JAX solver."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _native_helpers import assert_same_cells, random_cells

from evolutionary_neural_networks.matter.cells import Config, initial_cells, interior_mask
from evolutionary_neural_networks.matter.fluids.flow import enable_flow
from evolutionary_neural_networks.matter.native import FLOW_FIELDS, run_native_ticks
from evolutionary_neural_networks.matter.physics.move import move_pass
from evolutionary_neural_networks.matter.step import run_tick

pytestmark = pytest.mark.xdist_group("native_flow")

GRID = Config(12, 8, 8)


def _boxes(chem, boxes):
    """Fill `(x, y, z, material name)` boxes of an air room at the start temperature of each material."""
    cells = initial_cells(GRID, chem)
    material, temp = np.array(cells.material), np.array(cells.temp, np.float32)
    for x, y, z, name in boxes:
        material[x, y, z] = chem.names.index(name)
        temp[x, y, z] = chem.start_temp[chem.names.index(name)]
    return cells.replace(material=jnp.asarray(material), temp=jnp.asarray(temp).astype(jnp.bfloat16))


def _scene(name, chem):
    inside = slice(1, -1)
    if name == "dam":
        water = (slice(1, 5), slice(1, 6), inside, "water")
        return _boxes(chem, [water, (8, slice(1, 4), inside, "brick")])
    if name == "pool":
        water = (inside, slice(1, 3), inside, "water")
        return _boxes(chem, [water, (slice(4, 7), 3, slice(2, 5), "sand"), (8, 1, 3, "steam"), (3, 5, 3, "smoke")])
    cells = random_cells(chem, GRID, 5)
    if name == "gases":
        ids = jnp.asarray([chem.names.index(gas) for gas in ("air", "steam", "smoke")], jnp.uint8)
        cells = cells.replace(material=jnp.where(interior_mask(cells.material.shape), ids[cells.material % 3], 1))
    return cells


def _moving(cells, chem, seed):
    """Start with random motion and part-filled faces, so parcels cross faces from the first tick."""
    rng = np.random.default_rng(seed)
    flow = enable_flow(cells, chem)
    draws = {
        "velocity_m_s": rng.normal(0, 2, flow.velocity_m_s.shape),
        "displacement": rng.uniform(-1, 1, flow.displacement.shape),
        "exchange_m_s": rng.uniform(-2, 0, flow.exchange_m_s.shape),
        "exchange_displacement": rng.uniform(-1, -0.8, flow.exchange_displacement.shape),
    }
    return flow.replace(**{name: jnp.asarray(value, jnp.float32) for name, value in draws.items()})


def _run(cells, chem, key, start, ticks):
    """Run movement alone in both engines, tick by tick, and compare every field after each tick."""
    native = jax_cells = cells
    for tick in range(start, start + ticks):
        jax_cells = run_tick(jax_cells, chem, key, tick, passes=(move_pass,))
        native = run_native_ticks(native, chem, key, tick, 1, (0,), (1,), tick)
        assert_same_cells(native, jax_cells, f"tick={tick}")
        for name in FLOW_FIELDS:
            got, want = np.asarray(getattr(native, name)), np.asarray(getattr(jax_cells, name))
            wrong = np.argwhere(got != want)
            assert not len(wrong), f"tick={tick} {name}: {len(wrong)} differ, worst {np.abs(got - want).max()}"
    return native


@pytest.mark.parametrize("name", ["dam", "pool", "random"])
def test_face_solver_matches_jax(chem, name):
    start = _moving(_scene(name, chem), chem, 2)
    after = _run(start, chem, jax.random.PRNGKey(3), 0, 5)
    water = chem.names.index("water")
    moved = (np.asarray(after.material) == water) != (np.asarray(start.material) == water)
    assert moved.sum() >= 8


def test_gas_mixing_matches_jax(chem):
    """In a 1 cm cell about 1 unlike pair in 17 mixes per tick, against 1 in 10,000 at the default size."""
    small = chem.replace(cell_size_m=jnp.float32(0.01))
    _run(enable_flow(_scene("gases", small), small), small, jax.random.PRNGKey(5), 0, 3)


def test_a_batch_of_worlds_matches_single_worlds(chem):
    """Face vectors have an extra axis, so a batch must not mix the world axis with the direction axis."""
    worlds = [_moving(_scene(name, chem), chem, 2) for name in ("dam", "pool")]
    keys = jax.random.split(jax.random.PRNGKey(1), 2)

    def run(cells, key):
        return run_native_ticks(cells, chem, key, 0, 6, (0,), (1,), 0)

    batch = jax.vmap(run)(jax.tree.map(lambda *leaves: jnp.stack(leaves), *worlds), keys)
    for index, (world, key) in enumerate(zip(worlds, keys, strict=True)):
        single = run(world, key)
        for got, want in zip(jax.tree.leaves(batch), jax.tree.leaves(single), strict=True):
            np.testing.assert_array_equal(np.asarray(got[index]), np.asarray(want))
