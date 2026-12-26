"""Check soaking, wicking and drying against a plain loop over the cells of a random porous grid."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.chemistry.compile import load_catalog
from evolutionary_neural_networks.matter.physics.moisture import hydrate_cells, moisture_pass

pytestmark = pytest.mark.xdist_group("passes")

FACES = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
UP = FACES.index((0, 1, 0))


def _cells(chem: Chemistry, seed: int):
    rng = np.random.default_rng(seed)
    cells = initial_cells(Config(8, 8, 8), chem)
    names = ("soil", "sand", "clay", "wood", "rock", "air", "water")
    ids = [chem.names.index(name) for name in names]
    shape = cells.material.shape
    return cells.replace(
        material=jnp.asarray(rng.choice(ids, shape, p=[0.25, 0.2, 0.2, 0.15, 0.05, 0.1, 0.05]), jnp.uint8),
        moisture=jnp.asarray(rng.integers(0, 256, shape), jnp.uint8),
        temp=jnp.asarray(rng.choice([-20.0, 1.0, 20.0, 50.0, 90.0], shape), jnp.bfloat16),
    )


def _wicking(a, b) -> float:
    """Return the conductance of one pair: harmonic mean of the wicking rates, capped for stability."""
    if min(a.water_capacity, b.water_capacity) <= 0 or a.water_wicking + b.water_wicking <= 0:
        return 0.0
    mean = 2 * a.water_wicking * b.water_wicking / (a.water_wicking + b.water_wicking)
    return min(mean, min(a.water_capacity, b.water_capacity) / 8)


def _expected(cells, tick_s: float) -> np.ndarray:
    """Return the moisture in units of 1/255 before storage rounds it."""
    records = load_catalog().materials
    kinds = [[[records[i] for i in row] for row in plane] for plane in np.asarray(cells.material)]
    start, temp = np.asarray(cells.moisture) / 255.0, np.asarray(cells.temp, dtype=np.float32)
    shape = start.shape
    soaked, wet = np.zeros(shape), np.zeros(shape, bool)

    def near(cell):
        faces = [tuple(np.add(cell, face)) for face in FACES]
        return [(i, n, kinds[n[0]][n[1]][n[2]]) for i, n in enumerate(faces) if min(n) >= 0 and max(n) < 8]

    for cell in np.ndindex(shape):
        capacity = kinds[cell[0]][cell[1]][cell[2]].water_capacity
        sources = [i for i, _, kind in near(cell) if kind.water_source]
        level = min(start[cell], capacity)
        wet[cell] = bool(sources)
        soaked[cell] = level + (capacity - level) * (0.5 if UP in sources else 0.25) * wet[cell]
    out = np.zeros(shape)
    for cell in np.ndindex(shape):
        kind = kinds[cell[0]][cell[1]][cell[2]]
        if kind.water_capacity <= 0:
            continue
        full = soaked[cell] / kind.water_capacity
        level = soaked[cell]
        for _, n, other in near(cell):
            if other.water_capacity > 0:
                level += _wicking(kind, other) * (soaked[n] / other.water_capacity - full)
        level = min(max(level, 0.0), kind.water_capacity)
        if not wet[cell] and any("empty" in other.tags for _, _, other in near(cell)):
            level = max(0.0, level - kind.evap_rate * tick_s * min(max(temp[cell] / 20.0, 0.1), 3.0))
        out[cell] = level * 255.0
    return out


def test_moisture_pass_follows_every_rule(chem: Chemistry) -> None:
    run = jax.jit(lambda cells, key: moisture_pass(cells, chem, key, 0).moisture)
    for seed in range(3):
        cells = _cells(chem, seed)
        expected = _expected(cells, float(chem.tick_s))
        # Averaging the random storage rounding makes small drying steps visible.
        draws = [np.asarray(run(cells, jax.random.PRNGKey(i)), dtype=np.float32) for i in range(200)]
        assert np.max(np.abs(np.asarray(draws) - expected)) < 1.001
        np.testing.assert_allclose(np.mean(draws, axis=0), expected, atol=0.2)


def test_hydrate_seeds_only_powder_up_to_the_requested_saturation(chem: Chemistry) -> None:
    cells = _cells(chem, 0)
    low = cells.replace(moisture=jnp.full_like(cells.moisture, 40))
    out = np.asarray(hydrate_cells(low, chem, steps=0, ground_saturation=0.5).moisture)
    for name, expected in (("soil", 89), ("clay", 108), ("sand", 45), ("wood", 40), ("rock", 40)):
        cells_of_kind = np.asarray(cells.material) == chem.names.index(name)
        np.testing.assert_array_equal(out[cells_of_kind], expected)


def test_hydrate_uses_the_current_capacity_and_saturation(chem: Chemistry) -> None:
    soil = chem.names.index("soil")
    cells = initial_cells(Config(4, 4, 4), chem)
    cells = cells.replace(material=cells.material.at[1, 1, 1].set(soil))
    for capacity, saturation, expected in ((1.0, 1.0, 255), (0.4, 1.0, 102), (0.4, 0.5, 51)):
        catalog = chem.replace(water_capacity=chem.water_capacity.at[soil].set(capacity))
        wet = hydrate_cells(cells, catalog, steps=0, ground_saturation=saturation)
        assert int(wet.moisture[1, 1, 1]) == expected
