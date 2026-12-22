"""Shared builders and assertions for the headless sandbox core test modules."""

import dataclasses
import io
import json

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.agents.bodies import BodyConfig
from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.sandbox import Scene, empty_bodies

SIZE = 8
CELLS_FIELDS = ("material", "temp", "charge", "burn", "age", "light", "odor", "sound")
BODIES_FIELDS = (
    "pos",
    "facing",
    "energy",
    "health",
    "body_temp",
    "grounded",
    "inv_mat",
    "inv_temp",
    "inv_age",
    "inv_burn",
    "inv_moisture",
    "inv_has",
    "alive",
)


PASS_NAMES = ("move", "support", "react", "heat", "fire", "charge", "life", "fields")


def _step_scene_canonical(scene, canonical_pass_jits, n_ticks: int):
    """Step `scene` via canonical pass jits, replicating `step_scene_ticks` filtering and `run_tick` rules."""
    key = scene.rng_key if scene.rng_key is not None else jax.random.PRNGKey(int(scene.seed))
    rates = [int(r) for r in scene.pass_rates] + [1] * len(PASS_NAMES)
    on = scene.pass_enabled
    enabled = [(n, rates[i]) for i, n in enumerate(PASS_NAMES) if i >= len(on) or on[i]]
    cells, start = scene.cells, int(scene.tick)
    for tick in range(start, start + n_ticks):
        for idx, (name, rate) in enumerate(enabled):
            if tick % rate == 0:
                key_i = jax.random.fold_in(key, jnp.asarray(tick * 16 + idx, jnp.int32))
                cells = canonical_pass_jits[name](cells, key_i, jnp.asarray((tick // rate) % 8, jnp.int32))
    return dataclasses.replace(scene, cells=cells, tick=start + n_ticks)


def _id(chem: Chemistry, name: str) -> int:
    """Return the material id for a name in a compiled catalog."""
    return chem.names.index(name)


def _empty_id(chem: Chemistry) -> int:
    """Return the first material id tagged empty in the catalog."""
    return int(np.argmax(np.array(chem.empty)))


def _bf16(value: float) -> float:
    """Return a float rounded through bfloat16, as cells store it."""
    return float(np.array(jnp.asarray(value, jnp.bfloat16), dtype=np.float32))


def _modified(
    chem: Chemistry,
    size: int = SIZE,
    materials: dict | None = None,
    temps: dict | None = None,
    charges: dict | None = None,
    burns: dict | None = None,
    ages: dict | None = None,
    lights: dict | None = None,
) -> object:
    """Return initial cells with named materials and fields placed."""
    cells = initial_cells(Config(size, size, size), chem)
    material = np.array(cells.material)
    for coord, name in (materials or {}).items():
        material[coord] = _id(chem, name)
    temp = np.array(cells.temp, dtype=np.float32)
    for coord, value in (temps or {}).items():
        temp[coord] = value
    charge = np.zeros(material.shape, dtype=np.int8)
    for coord, value in (charges or {}).items():
        charge[coord] = value
    burn = np.zeros(material.shape, dtype=np.uint8)
    for coord, value in (burns or {}).items():
        burn[coord] = value
    age = np.zeros(material.shape, dtype=np.uint8)
    for coord, value in (ages or {}).items():
        age[coord] = value
    light = np.zeros(material.shape, dtype=np.float32)
    for coord, value in (lights or {}).items():
        light[coord] = value
    return cells.replace(
        material=jnp.asarray(material, dtype=jnp.uint8),
        temp=jnp.asarray(temp, dtype=jnp.bfloat16),
        charge=jnp.asarray(charge, dtype=jnp.int8),
        burn=jnp.asarray(burn, dtype=jnp.uint8),
        age=jnp.asarray(age, dtype=jnp.uint8),
        light=jnp.asarray(light, dtype=jnp.bfloat16),
    )


def _snap(cells) -> dict:
    """Return numpy copies of every Cells field, for purity checks."""
    return {field: np.array(getattr(cells, field)) for field in CELLS_FIELDS}


def _assert_cells_bit_equal(left, right) -> None:
    """Assert every Cells field matches bit for bit, bfloat16 included."""
    for field in CELLS_FIELDS:
        a, b = getattr(left, field), getattr(right, field)
        assert a.shape == b.shape, field
        assert a.dtype == b.dtype, field
        if str(a.dtype) == "bfloat16":
            np.testing.assert_array_equal(np.asarray(a).view(np.uint16), np.asarray(b).view(np.uint16))
        else:
            np.testing.assert_array_equal(np.array(a), np.array(b))


def _assert_cells_unchanged(cells, snap: dict) -> None:
    """Assert cells still equals a snapshot taken before an edit."""
    for field in CELLS_FIELDS:
        np.testing.assert_array_equal(np.array(getattr(cells, field)), snap[field])


def _assert_bodies_bit_equal(left, right) -> None:
    """Assert every Bodies field matches bit for bit, bfloat16 included."""
    for field in BODIES_FIELDS:
        a, b = getattr(left, field), getattr(right, field)
        assert a.shape == b.shape, field
        assert a.dtype == b.dtype, field
        if str(a.dtype) == "bfloat16":
            np.testing.assert_array_equal(np.asarray(a).view(np.uint16), np.asarray(b).view(np.uint16))
        else:
            np.testing.assert_array_equal(np.array(a), np.array(b))


def _brush_cells(center: tuple, radius: int, shape_name: str, size: int, include_shell: bool) -> set:
    """Return the cell set a cube or sphere brush touches under the shell guard."""
    found = set()
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            for dz in range(-radius, radius + 1):
                if shape_name == "sphere" and dx * dx + dy * dy + dz * dz > radius * radius:
                    continue
                cell = (center[0] + dx, center[1] + dy, center[2] + dz)
                if not all(0 <= c < size for c in cell):
                    continue
                if not include_shell and not all(1 <= c <= size - 2 for c in cell):
                    continue
                found.add(cell)
    return found


def _ray_grid(chem: Chemistry, size: int = SIZE, placements: dict | None = None):
    """Return a synthetic (material, empty_mask) pair for ray_pick_voxel."""
    material = np.full((size, size, size), _empty_id(chem), dtype=np.uint8)
    for coord, name in (placements or {}).items():
        material[coord] = _id(chem, name)
    return material, np.array(chem.empty)


def _assert_hit(hit, coord: tuple, normal: tuple, adjacent, kind: str) -> None:
    """Assert an exact ray hit: cell, face normal, adjacent cell, and kind."""
    assert hit is not None
    assert (hit["x"], hit["y"], hit["z"]) == coord
    assert tuple(hit["normal"]) == normal
    assert (None if hit["adjacent"] is None else tuple(hit["adjacent"])) == adjacent
    assert hit["kind"] == kind


def _mixed_scene(chem: Chemistry) -> Scene:
    """Return a small mixed-field scene built on the empty_bodies helper."""
    cells = _modified(
        chem,
        size=6,
        materials={(2, 2, 2): "rock", (3, 3, 3): "water", (4, 4, 4): "fire", (5, 5, 5): "clay"},
        temps={(3, 3, 3): 90.0, (4, 4, 4): 800.0, (5, 5, 5): 33.5},
        charges={(2, 2, 2): -7, (5, 5, 5): 19},
        burns={(4, 4, 4): 5, (5, 5, 5): 3},
        ages={(2, 2, 2): 11, (5, 5, 5): 4},
        lights={(3, 3, 3): 1.5},
    )
    odor = np.zeros(cells.odor.shape, dtype=np.float32)
    odor[1, 2, 1] = 0.75
    sound = np.zeros(cells.sound.shape, dtype=np.float32)
    sound[2, 1, 2] = 2.25
    cells = cells.replace(
        odor=jnp.asarray(odor, dtype=jnp.bfloat16),
        sound=jnp.asarray(sound, dtype=jnp.bfloat16),
    )
    cfg = BodyConfig()
    bodies = empty_bodies(2, cfg)
    assert bodies.pos.shape == (2, 3) and bodies.alive.shape == (2,)
    assert not bool(np.any(np.array(bodies.alive)))
    bodies = bodies.replace(
        pos=jnp.asarray([[3, 4, 3], [5, 5, 5]], dtype=jnp.int32),
        facing=jnp.asarray([1, 2], dtype=jnp.int32),
        energy=jnp.asarray([88.5, 42.25], dtype=jnp.float32),
        health=jnp.asarray([77.5, 3.25], dtype=jnp.float32),
        body_temp=jnp.asarray([21.5, -3.25], dtype=jnp.float32),
        grounded=jnp.asarray([True, False]),
        inv_mat=jnp.asarray([[_id(chem, "water")], [_id(chem, "rock")]], dtype=jnp.uint8),
        inv_temp=jnp.asarray([[33.5], [-10.5]], dtype=jnp.bfloat16),
        inv_age=jnp.asarray([[4], [9]], dtype=jnp.uint8),
        inv_burn=jnp.asarray([[2], [1]], dtype=jnp.uint8),
        inv_moisture=jnp.asarray([[7], [0]], dtype=jnp.uint8),
        inv_has=jnp.asarray([[True], [False]]),
        alive=jnp.asarray([True, False]),
    )
    return Scene(
        cells=cells,
        bodies=bodies,
        seed=42,
        tick=7,
        step=3,
        pass_enabled=(True, True, False, True, True, True, False, True),
        pass_rates=(1, 8, 2, 2, 2, 2, 8, 2),
        agent_kinds=("random", "fixed"),
        physics_ticks=4,
        rng_key=jax.random.PRNGKey(12345),
        preset="contract_test",
    )


def _assert_scene_equal(left, right) -> None:
    """Assert two scenes match on every stored field, bit for bit."""
    _assert_cells_bit_equal(left.cells, right.cells)
    _assert_bodies_bit_equal(left.bodies, right.bodies)
    assert int(left.seed) == int(right.seed)
    assert int(left.tick) == int(right.tick)
    assert int(left.step) == int(right.step)
    assert int(left.physics_ticks) == int(right.physics_ticks)
    assert [bool(v) for v in left.pass_enabled] == [bool(v) for v in right.pass_enabled]
    assert [int(v) for v in left.pass_rates] == [int(v) for v in right.pass_rates]
    assert tuple(left.agent_kinds) == tuple(right.agent_kinds)
    assert left.preset == right.preset
    if left.rng_key is None or right.rng_key is None:
        assert left.rng_key is None and right.rng_key is None
    else:
        np.testing.assert_array_equal(np.array(left.rng_key), np.array(right.rng_key))


def _npz_dict(payload: bytes) -> dict:
    """Return a plain dict of arrays from npz bytes (no pickle)."""
    with np.load(io.BytesIO(payload), allow_pickle=False) as zipped:
        return {name: np.array(zipped[name]) for name in zipped.files}


def _meta_of(arrays: dict) -> dict:
    """Return the decoded meta_json object from stored scene arrays."""
    return json.loads(bytes(np.asarray(arrays["meta_json"], dtype=np.uint8)).decode("utf-8"))
