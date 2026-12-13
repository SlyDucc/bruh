"""Shared builders for the rigid-body and action test modules."""

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.agents.actions import N_ACTIONS, apply_actions
from evolutionary_neural_networks.matter.agents.bodies import Bodies, BodyConfig, apply_body_effects
from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry

NONE, EAT, PICK_UP, PLACE, DIG, PUSH = 0, 1, 2, 3, 4, 5
_LOGIT_INDEX = {
    "turn": 0,
    "move_forward": 1,
    "move_side": 2,
    "jump_climb": 3,
    "aim_pitch": 4,
    "aim_yaw": 5,
    "signal": 6,
}


def _mid(chem: Chemistry, name: str) -> int:
    """Return the material id for a name in a compiled catalog."""
    return chem.names.index(name)


def _cells(chem, placements=None, temps=None, burns=None, ages=None, size=8) -> Cells:
    """Return initial cells with named materials and fields placed."""
    cells = initial_cells(Config(size, size, size), chem)
    material = np.array(cells.material)
    temp = np.array(cells.temp)
    burn = np.array(cells.burn)
    age = np.array(cells.age)
    for coord, name in (placements or {}).items():
        material[coord] = _mid(chem, name)
    for coord, value in (temps or {}).items():
        temp[coord] = value
    for coord, value in (burns or {}).items():
        burn[coord] = value
    for coord, value in (ages or {}).items():
        age[coord] = value
    return cells.replace(
        material=jnp.asarray(material, dtype=jnp.uint8),
        temp=jnp.asarray(temp),
        burn=jnp.asarray(burn, dtype=jnp.uint8),
        age=jnp.asarray(age, dtype=jnp.uint8),
    )


def _bodies(positions, facing=None, energy=None, health=None, temps=None, alive=None, inv=None) -> Bodies:
    """Build bodies at fixed positions, with optional per-body fields."""
    count = len(positions)
    bodies = Bodies(
        pos=jnp.asarray(positions, dtype=jnp.int32),
        facing=jnp.asarray(facing or [0] * count, dtype=jnp.int32),
        energy=jnp.asarray(energy or [100.0] * count, dtype=jnp.float32),
        health=jnp.asarray(health or [100.0] * count, dtype=jnp.float32),
        body_temp=jnp.asarray(temps or [20.0] * count, dtype=jnp.float32),
        grounded=jnp.zeros((count,), dtype=jnp.bool_),
        inv_mat=jnp.zeros((count, 1), dtype=jnp.uint8),
        inv_temp=jnp.zeros((count, 1), dtype=jnp.bfloat16),
        inv_age=jnp.zeros((count, 1), dtype=jnp.uint8),
        inv_burn=jnp.zeros((count, 1), dtype=jnp.uint8),
        inv_has=jnp.zeros((count, 1), dtype=jnp.bool_),
        alive=jnp.asarray(alive or [True] * count, dtype=jnp.bool_),
    )
    for i, entry in enumerate(inv or [None] * count):
        if entry is None:
            continue
        mat, temp, age, burn, has = entry
        bodies = bodies.replace(
            inv_mat=bodies.inv_mat.at[i, 0].set(jnp.uint8(mat)),
            inv_temp=bodies.inv_temp.at[i, 0].set(jnp.bfloat16(temp)),
            inv_age=bodies.inv_age.at[i, 0].set(jnp.uint8(age)),
            inv_burn=bodies.inv_burn.at[i, 0].set(jnp.uint8(burn)),
            inv_has=bodies.inv_has.at[i, 0].set(jnp.bool_(has)),
        )
    return bodies


def _logits(specs, choices=None):
    """Build a `(A, 13)` logit array from per-agent spec dicts."""
    arr = np.zeros((len(specs), N_ACTIONS), dtype=np.float32)
    for i, spec in enumerate(specs):
        for name, value in spec.items():
            arr[i, _LOGIT_INDEX[name]] = value
        if choices is not None:
            arr[i, 7:13] = -1.0
            arr[i, 7 + choices[i]] = 1.0
    return jnp.asarray(arr)


_JIT_CACHE: dict = {}


def _run(cells, bodies, logits, chem, seed=0, runner=None):
    """Run one action step through `runner`, or a cached jitted wrapper when none is given.

    Callers pass the session canonical apply-actions jit for default-config
    scenes; the cache compiles once per body count and grid shape otherwise.
    """
    if runner is not None:
        return runner(cells, bodies, logits, jax.random.PRNGKey(seed))
    key = (id(chem), int(bodies.pos.shape[0]), cells.material.shape)
    wrapper = _JIT_CACHE.get(key)
    if wrapper is None:
        cfg = BodyConfig()
        wrapper = jax.jit(lambda c, b, lg, k: apply_actions(c, b, lg, chem, cfg, k))
        _JIT_CACHE[key] = wrapper
    return wrapper(cells, bodies, logits, jax.random.PRNGKey(seed))


def _pos(bodies: Bodies, i: int) -> tuple[int, int, int]:
    """Return body `i` position as a plain tuple."""
    return tuple(int(v) for v in np.array(bodies.pos[i]))


def _mat(cells: Cells, chem: Chemistry, coord) -> str:
    """Return the material name at one cell."""
    return chem.names[int(cells.material[coord])]


def _count(cells: Cells, chem: Chemistry, name: str) -> int:
    """Return how many cells hold a named material."""
    return int(np.sum(np.array(cells.material) == _mid(chem, name)))


def _effects(bodies, cells, chem, energy_before, health_before, expected, cfg=None):
    """Run body effects with zero extra damage by default."""
    zeros = jnp.zeros_like(jnp.asarray(health_before, dtype=jnp.float32))
    return apply_body_effects(
        bodies,
        cells,
        chem,
        cfg or BodyConfig(),
        jnp.asarray(energy_before, jnp.float32),
        jnp.asarray(health_before, jnp.float32),
        jnp.asarray(expected, jnp.float32),
        zeros,
    )


def _with_charge(cells: Cells, charges) -> Cells:
    """Return cells with charge values set at the given coordinates."""
    charge = np.array(cells.charge)
    for coord, value in charges.items():
        charge[coord] = value
    return cells.replace(charge=jnp.asarray(charge, dtype=cells.charge.dtype))


def _race_bodies() -> Bodies:
    """Two bodies facing one shared target cell at `(3, 2, 3)`."""
    return _bodies([(2, 2, 3), (4, 2, 3)], facing=[0, 2])


def _race_cells(chem: Chemistry, target_name: str, target_y: int = 2) -> Cells:
    """Ground cells plus one shared target both racers aim at."""
    placements = {(2, 1, 3): "rock", (3, 1, 3): "rock", (4, 1, 3): "rock"}
    placements[(3, target_y, 3)] = target_name
    if target_y == 3:
        placements.update({(2, 2, 3): "rock", (4, 2, 3): "rock"})
    return _cells(chem, placements)


def _assert_cells_equal(a: Cells, b: Cells) -> None:
    """Assert two cell states are bit-identical field by field."""
    for name in ("material", "temp", "charge", "burn", "age", "light", "odor", "sound"):
        assert np.array_equal(np.asarray(getattr(a, name)), np.asarray(getattr(b, name))), name


def _assert_bodies_equal(a: Bodies, b: Bodies) -> None:
    """Assert two body states are bit-identical field by field."""
    names = ("pos", "facing", "energy", "health", "body_temp", "grounded")
    names += ("inv_mat", "inv_temp", "inv_age", "inv_burn", "inv_has", "alive")
    for name in names:
        assert np.array_equal(np.asarray(getattr(a, name)), np.asarray(getattr(b, name))), name


def _bodies_c3(positions) -> Bodies:
    """Build bodies with three inventory slots, all empty."""
    count = len(positions)
    return Bodies(
        pos=jnp.asarray(positions, dtype=jnp.int32),
        facing=jnp.zeros((count,), dtype=jnp.int32),
        energy=jnp.full((count,), 100.0, dtype=jnp.float32),
        health=jnp.full((count,), 100.0, dtype=jnp.float32),
        body_temp=jnp.full((count,), 20.0, dtype=jnp.float32),
        grounded=jnp.zeros((count,), dtype=jnp.bool_),
        inv_mat=jnp.zeros((count, 3), dtype=jnp.uint8),
        inv_temp=jnp.zeros((count, 3), dtype=jnp.bfloat16),
        inv_age=jnp.zeros((count, 3), dtype=jnp.uint8),
        inv_burn=jnp.zeros((count, 3), dtype=jnp.uint8),
        inv_has=jnp.zeros((count, 3), dtype=jnp.bool_),
        alive=jnp.ones((count,), dtype=jnp.bool_),
    )


_CFG_CACHE: dict = {}


def _run_cfg(cells, bodies, logits, chem, cfg):
    """Run one action step with an explicit BodyConfig through a cached jit."""
    key = (id(chem), repr(cfg), int(bodies.pos.shape[0]), cells.material.shape)
    fn = _CFG_CACHE.get(key)
    if fn is None:
        fn = jax.jit(lambda c, b, lg, k: apply_actions(c, b, lg, chem, cfg, k))
        _CFG_CACHE[key] = fn
    return fn(cells, bodies, logits, jax.random.PRNGKey(0))
