"""Check every emit rule against a plain loop over the source cells, with random emit tables."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.biology.life import life_pass
from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.schema.base import ANY, DOWN, E_MAX, SELF, UP

pytestmark = pytest.mark.xdist_group("passes")

# Air is the only empty material, and none of these kinds ages.
KINDS = ("air", "smoke", "rock", "sand", "soil", "glass")
FACES = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
AROUND = [step for step in np.ndindex(3, 3, 3) if step != (1, 1, 1)]


def _random_tables(chem: Chemistry, rng: np.random.Generator) -> Chemistry:
    """Return emit rules that always or never pass their chance draw."""
    ids = [chem.names.index(name) for name in KINDS]
    shape = chem.emit_product.shape
    sources = np.zeros(shape, bool)
    sources[ids[1:]] = True

    def pick(values, dtype=jnp.float32):
        return jnp.asarray(rng.choice(values, shape), dtype)

    return chem.replace(
        emit_product=jnp.where(sources, pick([-1, *ids, *ids], jnp.int32), -1),
        emit_dir=pick([UP, DOWN, ANY, SELF], jnp.int32),
        emit_chance=pick([0.0, 1.0, 1.0, 1.0]),
        emit_need=pick([-1, -1, *ids], jnp.int32),
        emit_need_below=pick([-1, -1, -1, *ids], jnp.int32),
        emit_min_light=pick([0.0, 0.0, 0.5, 1.0]),
        emit_need_moisture_below=pick([0.0, 0.0, 0.3, 0.7]),
        emit_consume_moisture_below=pick([0.0, 0.1, 0.6]),
        emit_temp_lo=pick([-np.inf, -np.inf, 20.0]),
        emit_temp_hi=pick([np.inf, np.inf, 20.0]),
        transparency=jnp.where(jnp.arange(shape[0]) == chem.names.index("glass"), 0.5, chem.transparency > 0.1),
        water_capacity=jnp.asarray(rng.choice([0.0, 0.5, 1.0], shape[0]), jnp.float32),
    )


def _light(material: np.ndarray, chem: Chemistry) -> np.ndarray:
    """Return the light of each cell: the product of the transparencies of the interior cells above it."""
    light = np.ones(material.shape)
    for y in range(material.shape[1] - 3, -1, -1):
        light[:, y] = light[:, y + 1] * chem.transparency[material[:, y + 1]]
    return light


def _fires(cell, slot, material, fields, chem) -> bool:
    """Return whether one source cell passes every condition of one slot."""
    rule, below = (material[cell], slot), (cell[0], cell[1] - 1, cell[2])
    light, moisture, temp = fields
    damp, under = 0.0, -1
    if cell[1] > 0:
        under = material[below]
        damp = min(moisture[below] / 255.0, chem.water_capacity[under])
    near = [tuple(np.add(cell, step) - 1) for step in AROUND]
    around = {material[n] for n in near if min(n) >= 0 and max(n) < 8}
    return bool(
        chem.emit_product[rule] >= 0
        and chem.emit_chance[rule] == 1.0
        and (chem.emit_need[rule] < 0 or chem.emit_need[rule] in around)
        and (chem.emit_need_below[rule] < 0 or chem.emit_need_below[rule] == under)
        and light[cell] >= chem.emit_min_light[rule]
        and damp >= chem.emit_need_moisture_below[rule]
        and chem.emit_temp_lo[rule] <= temp[cell] <= chem.emit_temp_hi[rule]
    )


def _expected(cells, chem: Chemistry, key):
    """Return `(material, written, moisture)` after all slots, one write at a time."""
    start = np.asarray(cells.material).astype(int)
    fields = _light(start, chem), np.asarray(cells.moisture), np.asarray(cells.temp, dtype=np.float32)
    material, moisture, written = start.copy(), fields[1].astype(int), np.zeros(start.shape, bool)
    for slot, slot_key in enumerate(jax.random.split(key, E_MAX)):
        choice = np.asarray(jax.random.randint(jax.random.split(slot_key)[1], start.shape, 0, len(FACES)))
        writes = []
        for cell in np.ndindex(start.shape):
            if _fires(cell, slot, start, fields, chem):
                arrow = chem.emit_dir[start[cell], slot]
                step, turn = {UP: ((0, 1, 0), 0), DOWN: ((0, -1, 0), 1), SELF: ((0, 0, 0), 8)}.get(
                    arrow, (FACES[choice[cell]], 2 + choice[cell])
                )
                writes.append((turn, cell, tuple(np.add(cell, step))))
        for turn, cell, target in sorted(writes):
            inside = min(target) >= 0 and max(target) < 8
            if not inside or written[target] or (turn < 8 and not chem.empty[material[target]]):
                continue
            material[target], written[target] = chem.emit_product[start[cell], slot], True
            if cell[1] > 0:
                below = cell[0], cell[1] - 1, cell[2]
                used = round(float(chem.emit_consume_moisture_below[start[cell], slot]) * 255)
                moisture[below] = max(0, moisture[below] - used)
    return material, written, np.minimum(moisture, np.rint(chem.water_capacity[material] * 255))


def test_emits_follow_every_rule(chem: Chemistry) -> None:
    rng = np.random.default_rng(0)
    total = 0
    for seed in range(6):
        probe = _random_tables(chem, rng)
        probe_np = jax.tree.map(np.asarray, probe)
        cells = initial_cells(Config(8, 8, 8), chem)
        shape = cells.material.shape
        ids = [chem.names.index(name) for name in KINDS]
        cells = cells.replace(
            material=jnp.asarray(rng.choice(ids, shape, p=[0.5, 0.1, 0.1, 0.1, 0.1, 0.1]), jnp.uint8),
            temp=jnp.asarray(rng.choice([10.0, 20.0, 20.0, 30.0], shape), jnp.bfloat16),
            moisture=jnp.asarray(rng.choice([0, 40, 130, 255], shape), jnp.uint8),
            age=jnp.asarray(rng.integers(0, 256, shape), jnp.uint8),
            burn=jnp.asarray(rng.integers(0, 256, shape), jnp.uint8),
        )
        key = jax.random.PRNGKey(seed)
        out = life_pass(cells, probe, key, 0)
        material, written, moisture = _expected(cells, probe_np, key)
        np.testing.assert_array_equal(out.material, material)
        np.testing.assert_array_equal(out.moisture, moisture)
        np.testing.assert_array_equal(out.light.astype(jnp.float32), _light(np.asarray(cells.material), probe_np))
        np.testing.assert_array_equal(out.age, np.where(written, 0, np.minimum(np.asarray(cells.age) + 1.0, 255)))
        np.testing.assert_array_equal(out.burn, np.where(written, 0, cells.burn))
        total += written.sum()
    assert total > 200
