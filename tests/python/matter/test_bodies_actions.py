"""Tests for rigid bodies and conflict-free actions (ADR 0012, slice 7).

Grids are 8 by 8 by 8, so interior coordinates run from 1 to 6.
Logit vectors are built by name from a spec dict. The interact
choice sets logits 7..12 to -1 with 1 at the chosen index. Leaving
the choice out keeps all six at zero, which ties to none.
"""

import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.actions import N_ACTIONS, apply_actions
from evolutionary_neural_networks.matter.bodies import (
    Bodies,
    BodyConfig,
    apply_body_effects,
    compute_grounded,
    is_passable,
    occupancy_mask,
    resolve_burial,
)
from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog

CATALOG_DIR = Path(__file__).resolve().parents[3] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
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


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog(CATALOG_DIR)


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


def _run(cells, bodies, logits, chem, seed=0):
    """Run one action step through a cached jitted wrapper.

    Eager loop dispatch recompiles the loop body on every call, so
    repeated steps go through `jax.jit`, which compiles once per
    body count and grid shape. One eager call in the equality test
    covers the eager path.
    """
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


def test_config_defaults() -> None:
    """BodyConfig defaults match the slice 7 constants."""
    cfg = BodyConfig()
    assert cfg.dig_strength == 60.0 and cfg.eat_max_hardness == 15.0 and cfg.push_strength == 30.0
    assert cfg.life_cost == 0.25 and cfg.move_cost == 0.35 and cfg.action_cost == 0.5
    assert cfg.signal_cost == 0.1 and cfg.signal_amp == 2.0
    assert cfg.crush_damage == 15.0 and cfg.fire_damage == 8.0 and cfg.starve_damage == 4.0
    assert N_ACTIONS == 13


def test_passable_and_occupancy(chem: Chemistry) -> None:
    """Liquid and gas pass; living bodies mark the occupancy mask only."""
    mats = jnp.asarray([_mid(chem, n) for n in ("water", "rock", "air", "sand")], dtype=jnp.uint8)
    assert [bool(v) for v in np.array(is_passable(mats, chem))] == [True, False, True, False]
    bodies = _bodies([(2, 2, 2), (4, 4, 4), (0, 0, 0)], alive=[True, False, False])
    mask = np.array(occupancy_mask(bodies, (8, 8, 8)))
    assert mask[2, 2, 2] and not mask[4, 4, 4] and not mask[0, 0, 0]


def test_gravity_fall_land_and_blocked_move(chem: Chemistry) -> None:
    """A body falls onto rock, grounds, and cannot enter rock."""
    cells = _cells(chem, {(3, 1, 3): "rock"})
    bodies = _bodies([(3, 5, 3)])
    logits = _logits([{}], choices=[NONE])
    for want_y in (4, 3, 2):
        cells, bodies, _ = _run(cells, bodies, logits, chem)
        assert _pos(bodies, 0) == (3, want_y, 3)
    assert bool(bodies.grounded[0])
    assert bool(compute_grounded(bodies, cells, chem)[0])
    cells = _cells(chem, {(2, 1, 3): "rock", (3, 2, 3): "rock"})
    bodies = _bodies([(2, 2, 3)])
    _, bodies, expected = _run(cells, bodies, _logits([{"move_forward": 1.0}], [NONE]), chem)
    assert _pos(bodies, 0) == (2, 2, 3)
    assert float(expected[0]) == pytest.approx(BodyConfig().life_cost)


@pytest.mark.slow
def test_climb_ledge_and_jump_in_place(chem: Chemistry) -> None:
    """Jump plus forward climbs a ledge; jump alone rises one cell."""
    cells = _cells(chem, {(2, 1, 3): "rock", (3, 2, 3): "rock", (5, 1, 5): "rock"})
    bodies = _bodies([(2, 2, 3), (5, 2, 5)])
    logits = _logits([{"move_forward": 1.0, "jump_climb": 1.0}, {"jump_climb": 1.0}], [NONE, NONE])
    _, bodies, _ = _run(cells, bodies, logits, chem)
    assert _pos(bodies, 0) == (3, 3, 3)
    assert _pos(bodies, 1) == (5, 3, 5)


def test_wade_in_liquid(chem: Chemistry) -> None:
    """A body in water is grounded and moves through water cells."""
    cells = _cells(chem, {(3, 1, 3): "water", (3, 2, 3): "water", (4, 2, 3): "water"})
    bodies = _bodies([(3, 2, 3)])
    assert bool(compute_grounded(bodies, cells, chem)[0])
    _, bodies, _ = _run(cells, bodies, _logits([{"move_forward": 1.0}], [NONE]), chem)
    assert _pos(bodies, 0) == (4, 2, 3)
    assert bool(bodies.grounded[0])


@pytest.mark.slow
def test_turn_and_side_move(chem: Chemistry) -> None:
    """Turn applies before moving; side intent follows the right basis."""
    cells = _cells(chem, {(2, 1, 2): "rock", (4, 1, 4): "rock"})
    bodies = _bodies([(2, 2, 2), (4, 2, 4)], facing=[0, 1])
    logits = _logits([{"turn": 1.0, "move_forward": 1.0}, {"move_side": 1.0}], [NONE, NONE])
    _, bodies, _ = _run(cells, bodies, logits, chem)
    assert int(bodies.facing[0]) == 1 and _pos(bodies, 0) == (2, 2, 3)
    assert _pos(bodies, 1) == (3, 2, 4)


def test_burial_nudge_and_crush(chem: Chemistry) -> None:
    """Free space above nudges a buried body; trapped bodies crush."""
    cells = _cells(
        chem,
        {(2, 1, 2): "rock", (2, 2, 2): "sand", (5, 1, 5): "rock", (5, 2, 5): "sand", (5, 3, 5): "sand"},
    )
    bodies = _bodies([(2, 2, 2), (5, 2, 5)])
    bodies, crush = resolve_burial(bodies, cells, chem, BodyConfig())
    assert _pos(bodies, 0) == (2, 3, 2) and float(crush[0]) == 0.0
    assert _pos(bodies, 1) == (5, 2, 5) and float(crush[1]) == 15.0
    assert bool(bodies.grounded[0])


def test_contact_burn_thermal_starve_damage(chem: Chemistry) -> None:
    """Neighbor damage, burning, heat, and starvation each harm by formula."""
    cells = _cells(
        chem,
        {
            (2, 1, 2): "rock",
            (3, 2, 2): "fire",
            (2, 1, 5): "rock",
            (2, 2, 5): "rock",
            (5, 1, 2): "rock",
            (5, 2, 2): "rock",
            (5, 1, 5): "rock",
        },
        temps={(5, 2, 2): 300.0},
        burns={(2, 2, 5): 3},
    )
    bodies = _bodies([(2, 2, 2), (2, 2, 5), (5, 2, 2), (5, 2, 5)], energy=[100.0, 100.0, 100.0, 0.0])
    bodies, reward = _effects(bodies, cells, chem, [100.0, 100.0, 100.0, 0.0], [100.0] * 4, [0.0] * 4)
    assert [float(v) for v in bodies.health] == pytest.approx([95.0, 92.0, 96.6, 96.0])
    assert float(bodies.body_temp[2]) == pytest.approx(62.0)
    assert [float(v) for v in reward] == pytest.approx([-5.0, -8.0, -3.4, -4.0], abs=1e-3)


def test_reward_walk_zero_and_eat_positive(chem: Chemistry) -> None:
    """Walking gives a zero signal; eating fruit gives a positive one."""
    cfg = BodyConfig()
    cells = _cells(chem, {(2, 1, 3): "rock", (3, 1, 3): "rock"})
    bodies = _bodies([(2, 2, 3)], health=[100.0])
    cells, bodies, expected = _run(cells, bodies, _logits([{"move_forward": 1.0}], [NONE]), chem)
    assert float(cells.sound[1, 1, 1]) == pytest.approx(cfg.passive_move_sound, abs=0.01)
    bodies, reward = _effects(bodies, cells, chem, [100.0], [100.0], expected, cfg)
    assert float(reward[0]) == pytest.approx(0.0, abs=1e-4)
    assert float(bodies.energy[0]) == pytest.approx(100.0 - cfg.life_cost - cfg.move_cost)
    cells = _cells(chem, {(2, 1, 3): "rock", (3, 2, 3): "fruit"})
    bodies = _bodies([(2, 2, 3)], energy=[50.0])
    cells, bodies, expected = _run(cells, bodies, _logits([{}], [EAT]), chem)
    bodies, reward = _effects(bodies, cells, chem, [50.0], [100.0], expected, cfg)
    assert float(reward[0]) == pytest.approx(60.0, abs=1e-3)


@pytest.mark.slow
def test_eat_variants(chem: Chemistry) -> None:
    """Eat fruit and rot from cells, then food carried in inventory."""
    cells = _cells(
        chem,
        {(2, 1, 2): "rock", (3, 2, 2): "fruit", (2, 1, 5): "rock", (3, 2, 5): "rot"},
    )
    bodies = _bodies([(2, 2, 2), (2, 2, 5)], energy=[50.0, 50.0])
    cells, bodies, _ = _run(cells, bodies, _logits([{}] * 2, [EAT] * 2), chem)
    assert _mat(cells, chem, (3, 2, 2)) == "air" and _mat(cells, chem, (3, 2, 5)) == "air"
    assert [float(v) for v in bodies.energy] == pytest.approx([109.75, 54.75])
    assert [float(v) for v in bodies.health] == pytest.approx([100.0, 95.0])
    cells = _cells(chem, {(5, 1, 2): "rock", (5, 1, 5): "rock", (6, 2, 5): "rock"})
    fruit = _mid(chem, "fruit")
    inv = [(fruit, 20.0, 0, 0, True)] * 2
    bodies = _bodies([(5, 2, 2), (5, 2, 5)], energy=[50.0, 50.0], inv=inv)
    cells, bodies, _ = _run(cells, bodies, _logits([{}] * 2, [EAT] * 2), chem)
    assert [float(v) for v in bodies.energy] == pytest.approx([109.75, 49.75])
    assert not bool(bodies.inv_has[0, 0]) and bool(bodies.inv_has[1, 0])
    assert _mat(cells, chem, (6, 2, 5)) == "rock"


def test_pickup_and_place_conservation(chem: Chemistry) -> None:
    """Pick up copies the payload; place writes it back exactly once."""
    cells = _cells(
        chem,
        {(2, 1, 3): "rock", (3, 2, 3): "sand"},
        temps={(3, 2, 3): 25.0},
        burns={(3, 2, 3): 2},
        ages={(3, 2, 3): 3},
    )
    bodies = _bodies([(2, 2, 3)])
    assert _count(cells, chem, "sand") == 1
    cells, bodies, _ = _run(cells, bodies, _logits([{}], [PICK_UP]), chem)
    assert bool(bodies.inv_has[0, 0]) and int(bodies.inv_mat[0, 0]) == _mid(chem, "sand")
    assert float(bodies.inv_temp[0, 0]) == 25.0
    assert int(bodies.inv_age[0, 0]) == 3 and int(bodies.inv_burn[0, 0]) == 2
    assert _mat(cells, chem, (3, 2, 3)) == "air" and _count(cells, chem, "sand") == 0
    cells, bodies, _ = _run(cells, bodies, _logits([{}], [PLACE]), chem)
    assert _mat(cells, chem, (3, 2, 3)) == "sand" and _count(cells, chem, "sand") == 1
    assert float(cells.temp[3, 2, 3]) == 25.0 and int(cells.age[3, 2, 3]) == 3
    assert int(cells.burn[3, 2, 3]) == 2 and not bool(bodies.inv_has[0, 0])


def test_dig_success_and_blocked(chem: Chemistry) -> None:
    """Dig breaks wood, soil, and brick; hardness blocks rock."""
    cfg = BodyConfig()
    cells = _cells(chem, {(2, 1, 3): "rock", (3, 2, 3): "wood", (2, 1, 5): "rock", (3, 2, 5): "rock"})
    bodies = _bodies([(2, 2, 3), (2, 2, 5)])
    cells, bodies, expected = _run(cells, bodies, _logits([{}] * 2, [DIG] * 2), chem)
    # Wood now breaks into ash (catalog break_into, brief 175).
    assert _mat(cells, chem, (3, 2, 3)) == "ash" and _mat(cells, chem, (3, 2, 5)) == "rock"
    assert [float(v) for v in expected] == pytest.approx([cfg.life_cost + cfg.action_cost, cfg.life_cost])
    assert float(cells.sound[1, 1, 1]) == pytest.approx(cfg.passive_dig_sound, abs=0.01)
    cells = _cells(chem, {(5, 1, 2): "rock", (6, 2, 2): "soil", (5, 1, 5): "rock", (6, 2, 5): "brick"})
    bodies = _bodies([(5, 2, 2), (5, 2, 5)])
    cells, bodies, expected = _run(cells, bodies, _logits([{}] * 2, [DIG] * 2), chem)
    # Brick now breaks into clay (catalog break_into, brief 175).
    assert _mat(cells, chem, (6, 2, 2)) == "air" and _mat(cells, chem, (6, 2, 5)) == "clay"
    assert [float(v) for v in expected] == pytest.approx([cfg.life_cost + cfg.action_cost] * 2)


def test_push_success_and_blocked(chem: Chemistry) -> None:
    """Push moves light payloads; mass blocks rock and metal."""
    cfg = BodyConfig()
    cells = _cells(
        chem,
        {
            (3, 2, 3): "sand",
            (2, 1, 3): "rock",
            (3, 1, 3): "rock",
            (4, 1, 3): "rock",
            (3, 2, 5): "rock",
            (2, 1, 5): "rock",
            (4, 1, 5): "rock",
        },
    )
    bodies = _bodies([(2, 2, 3), (2, 2, 5)])
    cells, bodies, expected = _run(cells, bodies, _logits([{}] * 2, [PUSH] * 2), chem)
    assert _mat(cells, chem, (4, 2, 3)) == "sand" and _mat(cells, chem, (3, 2, 3)) == "air"
    assert _mat(cells, chem, (3, 2, 5)) == "rock" and _count(cells, chem, "sand") == 1
    assert float(expected[0]) == pytest.approx(cfg.life_cost + cfg.action_cost)
    assert float(expected[1]) == pytest.approx(cfg.life_cost)
    cells = _cells(
        chem,
        {
            (6, 2, 2): "metal",
            (5, 1, 2): "rock",
            (6, 1, 2): "rock",
            (5, 2, 5): "wood",
            (4, 1, 5): "rock",
            (6, 1, 5): "rock",
        },
    )
    bodies = _bodies([(5, 2, 2), (4, 2, 5)])
    cells, bodies, expected = _run(cells, bodies, _logits([{}] * 2, [PUSH] * 2), chem)
    assert _mat(cells, chem, (6, 2, 5)) == "wood" and _mat(cells, chem, (5, 2, 5)) == "air"
    assert _mat(cells, chem, (6, 2, 2)) == "metal" and _count(cells, chem, "wood") == 1
    assert float(expected[0]) == pytest.approx(cfg.life_cost)
    assert float(expected[1]) == pytest.approx(cfg.life_cost + cfg.action_cost)


def _with_charge(cells: Cells, charges) -> Cells:
    """Return cells with charge values set at the given coordinates."""
    charge = np.array(cells.charge)
    for coord, value in charges.items():
        charge[coord] = value
    return cells.replace(charge=jnp.asarray(charge, dtype=cells.charge.dtype))


def test_interact_blocked_when_target_occupied_by_other(chem: Chemistry) -> None:
    """Eat, dig, pickup, push, and place refuse a cell held by another body."""
    cfg = BodyConfig()
    # Eat: fruit under body B stays, and A gains no food energy.
    cells = _cells(chem, {(2, 1, 3): "rock", (3, 1, 3): "rock", (3, 2, 3): "fruit"})
    bodies = _bodies([(2, 2, 3), (3, 2, 3)], energy=[50.0, 100.0])
    cells, bodies, expected = _run(cells, bodies, _logits([{}, {}], [EAT, NONE]), chem)
    assert _mat(cells, chem, (3, 2, 3)) == "fruit"
    assert float(bodies.energy[0]) == pytest.approx(50.0 - cfg.life_cost)
    assert float(expected[0]) == pytest.approx(cfg.life_cost)
    assert _pos(bodies, 1) == (3, 2, 3) and float(bodies.health[1]) == pytest.approx(100.0)
    assert not bool(np.asarray(bodies.inv_has).any())
    # Dig: wood under body B does not break.
    cells = _cells(chem, {(2, 1, 3): "rock", (3, 1, 3): "rock", (3, 2, 3): "wood"})
    bodies = _bodies([(2, 2, 3), (3, 2, 3)])
    cells, bodies, expected = _run(cells, bodies, _logits([{}, {}], [DIG, NONE]), chem)
    assert _mat(cells, chem, (3, 2, 3)) == "wood"
    assert float(expected[0]) == pytest.approx(cfg.life_cost)
    assert _pos(bodies, 1) == (3, 2, 3) and float(bodies.health[1]) == pytest.approx(100.0)
    assert not bool(np.asarray(bodies.inv_has).any())
    # Pick up: sand and its payload under body B stay in the cell.
    cells = _cells(
        chem,
        {(2, 1, 3): "rock", (3, 1, 3): "rock", (3, 2, 3): "sand"},
        temps={(3, 2, 3): 25.0},
        burns={(3, 2, 3): 2},
        ages={(3, 2, 3): 3},
    )
    bodies = _bodies([(2, 2, 3), (3, 2, 3)])
    cells, bodies, _ = _run(cells, bodies, _logits([{}, {}], [PICK_UP, NONE]), chem)
    assert _mat(cells, chem, (3, 2, 3)) == "sand"
    assert float(cells.temp[3, 2, 3]) == 25.0 and int(cells.age[3, 2, 3]) == 3 and int(cells.burn[3, 2, 3]) == 2
    assert _pos(bodies, 1) == (3, 2, 3)
    assert not bool(np.asarray(bodies.inv_has).any())
    # Push: sand under body B is not pushed into the empty cell beyond.
    cells = _cells(chem, {(2, 1, 3): "rock", (3, 1, 3): "rock", (3, 2, 3): "sand", (4, 1, 3): "rock"})
    bodies = _bodies([(2, 2, 3), (3, 2, 3)])
    cells, bodies, expected = _run(cells, bodies, _logits([{}, {}], [PUSH, NONE]), chem)
    assert _mat(cells, chem, (3, 2, 3)) == "sand" and _mat(cells, chem, (4, 2, 3)) == "air"
    assert float(expected[0]) == pytest.approx(cfg.life_cost)
    assert _pos(bodies, 1) == (3, 2, 3) and float(bodies.health[1]) == pytest.approx(100.0)
    # Place: sand is not placed into the air cell held by body B.
    cells = _cells(chem, {(2, 1, 3): "rock", (3, 1, 3): "rock"})
    bodies = _bodies([(2, 2, 3), (3, 2, 3)], inv=[(_mid(chem, "sand"), 20.0, 0, 0, True), None])
    cells, bodies, _ = _run(cells, bodies, _logits([{}, {}], [PLACE, NONE]), chem)
    assert _mat(cells, chem, (3, 2, 3)) == "air"
    assert bool(bodies.inv_has[0, 0]) and int(bodies.inv_mat[0, 0]) == _mid(chem, "sand")
    assert _pos(bodies, 1) == (3, 2, 3) and not bool(bodies.inv_has[1, 0])


def test_charge_cleared_on_place_eat_dig_pickup_and_moved_on_push(chem: Chemistry) -> None:
    """Place, eat, dig, and pickup clear charge; push moves it without doubling."""
    # Place onto a charged empty cell yields a placed cell with no charge.
    cells = _with_charge(_cells(chem, {(2, 1, 3): "rock"}), {(3, 2, 3): 5})
    bodies = _bodies([(2, 2, 3)], inv=[(_mid(chem, "sand"), 20.0, 0, 0, True)])
    cells, bodies, _ = _run(cells, bodies, _logits([{}], [PLACE]), chem)
    assert _mat(cells, chem, (3, 2, 3)) == "sand" and int(cells.charge[3, 2, 3]) == 0
    # Eat clears the charge of the eaten cell.
    cells = _with_charge(_cells(chem, {(2, 1, 3): "rock", (3, 2, 3): "fruit"}), {(3, 2, 3): 5})
    bodies = _bodies([(2, 2, 3)], energy=[50.0])
    cells, bodies, _ = _run(cells, bodies, _logits([{}], [EAT]), chem)
    assert _mat(cells, chem, (3, 2, 3)) == "air" and int(cells.charge[3, 2, 3]) == 0
    # Dig clears the charge of the dug cell.
    cells = _with_charge(_cells(chem, {(2, 1, 3): "rock", (3, 2, 3): "wood"}), {(3, 2, 3): 5})
    bodies = _bodies([(2, 2, 3)])
    cells, bodies, _ = _run(cells, bodies, _logits([{}], [DIG]), chem)
    assert _mat(cells, chem, (3, 2, 3)) == "ash" and int(cells.charge[3, 2, 3]) == 0
    # Pick up clears the charge of the emptied cell.
    cells = _with_charge(_cells(chem, {(2, 1, 3): "rock", (3, 2, 3): "sand"}), {(3, 2, 3): 5})
    bodies = _bodies([(2, 2, 3)])
    cells, bodies, _ = _run(cells, bodies, _logits([{}], [PICK_UP]), chem)
    assert _mat(cells, chem, (3, 2, 3)) == "air" and int(cells.charge[3, 2, 3]) == 0
    assert bool(bodies.inv_has[0, 0])
    # Push moves charge to the destination, zeroes the source, and conserves the sum.
    cells = _with_charge(
        _cells(chem, {(2, 1, 3): "rock", (3, 2, 3): "sand", (4, 1, 3): "rock"}),
        {(3, 2, 3): 5, (4, 2, 3): 0},
    )
    bodies = _bodies([(2, 2, 3)])
    charge_before = int(np.asarray(cells.charge, dtype=np.int64).sum())
    cells, bodies, _ = _run(cells, bodies, _logits([{}], [PUSH]), chem)
    assert _mat(cells, chem, (4, 2, 3)) == "sand" and _mat(cells, chem, (3, 2, 3)) == "air"
    assert int(cells.charge[4, 2, 3]) == 5 and int(cells.charge[3, 2, 3]) == 0
    assert int(np.asarray(cells.charge, dtype=np.int64).sum()) == charge_before


def test_signal_and_threshold(chem: Chemistry) -> None:
    """A strong signal sounds and costs; a weak signal does neither."""
    cfg = BodyConfig()
    cells = _cells(chem, {(2, 1, 3): "rock", (5, 1, 5): "rock"})
    bodies = _bodies([(2, 2, 3), (5, 2, 5)])
    logits = _logits([{"signal": 1.0}, {"signal": 0.1}], [NONE, NONE])
    cells, bodies, expected = _run(cells, bodies, logits, chem)
    assert float(cells.sound[1, 1, 1]) == pytest.approx(cfg.signal_amp, abs=0.01)
    assert float(cells.sound[2, 1, 2]) == 0.0
    assert float(expected[0]) == pytest.approx(cfg.life_cost + cfg.signal_cost)
    assert float(expected[1]) == pytest.approx(cfg.life_cost)


def test_none_choice_on_tie_and_dead_skip(chem: Chemistry) -> None:
    """Zero choice logits mean none; dead bodies never act or pay."""
    cells = _cells(chem, {(2, 1, 3): "rock", (3, 2, 3): "fruit", (5, 1, 5): "rock"})
    bodies = _bodies([(2, 2, 3), (5, 2, 5)], energy=[50.0, 50.0], alive=[False, True])
    logits = _logits([{"move_forward": 1.0}, {"move_forward": 1.0}])
    cells, bodies, expected = _run(cells, bodies, logits, chem)
    assert _pos(bodies, 0) == (2, 2, 3) and float(bodies.energy[0]) == 50.0
    assert float(expected[0]) == 0.0 and _mat(cells, chem, (3, 2, 3)) == "fruit"
    assert _pos(bodies, 1) == (6, 2, 5)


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


def test_race_same_move_target(chem: Chemistry) -> None:
    """Two bodies moving into one cell: exactly one enters, fairly."""
    winners = set()
    for seed in range(10):
        cells = _race_cells(chem, "air")
        bodies = _race_bodies()
        logits = _logits([{"move_forward": 1.0}] * 2, [NONE, NONE])
        _, bodies, _ = _run(cells, bodies, logits, chem, seed=seed)
        spots = [_pos(bodies, 0), _pos(bodies, 1)]
        assert spots[0] != spots[1]
        assert sum(spot == (3, 2, 3) for spot in spots) == 1
        winners.add(0 if spots[0] == (3, 2, 3) else 1)
    assert winners == {0, 1}


def test_race_same_fruit_pickup_and_eat(chem: Chemistry) -> None:
    """Two bodies taking one fruit: exactly one wins, nothing duplicates."""
    for seed in range(10):
        cells = _race_cells(chem, "fruit", target_y=3)
        bodies = _bodies([(2, 3, 3), (4, 3, 3)], facing=[0, 2])
        cells, bodies, _ = _run(cells, bodies, _logits([{}] * 2, [PICK_UP] * 2), chem, seed=seed)
        held = sum(bool(bodies.inv_has[i, 0]) for i in range(2))
        assert held == 1 and _count(cells, chem, "fruit") == 0
        cells = _race_cells(chem, "fruit", target_y=3)
        bodies = _bodies([(2, 3, 3), (4, 3, 3)], facing=[0, 2])
        cells, bodies, _ = _run(cells, bodies, _logits([{}] * 2, [EAT] * 2), chem, seed=seed)
        fed = sum(float(bodies.energy[i]) > 150.0 for i in range(2))
        assert fed == 1 and _count(cells, chem, "fruit") == 0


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


@pytest.mark.slow
def test_jit_matches_eager(chem: Chemistry) -> None:
    """Jitted actions plus effects match one eager pass bit for bit."""
    cfg = BodyConfig()
    cells = _cells(
        chem,
        {(2, 1, 2): "rock", (3, 2, 2): "fruit", (5, 1, 2): "rock", (6, 2, 2): "wood"},
    )
    bodies = _bodies([(2, 2, 2), (5, 2, 2)], energy=[50.0, 100.0])
    logits = _logits([{}, {"signal": 0.5}], [EAT, DIG])
    key = jax.random.PRNGKey(7)
    energy_before, health_before = bodies.energy, bodies.health
    cells_e, bodies_e, expected_e = apply_actions(cells, bodies, logits, chem, cfg, key)
    bodies_e, reward_e = _effects(bodies_e, cells_e, chem, energy_before, health_before, expected_e, cfg)
    cells_j, bodies_j, expected_j = _run(cells, bodies, logits, chem, seed=7)
    bodies_j, reward_j = _effects(bodies_j, cells_j, chem, energy_before, health_before, expected_j, cfg)
    cells_j2, bodies_j2, _ = _run(cells, bodies, logits, chem, seed=7)
    _assert_cells_equal(cells_e, cells_j)
    _assert_cells_equal(cells_j, cells_j2)
    _assert_bodies_equal(bodies_e, bodies_j)
    assert np.array_equal(np.asarray(expected_e), np.asarray(expected_j))
    assert np.array_equal(np.asarray(reward_e), np.asarray(reward_j))


@pytest.mark.slow
def test_actions_compile_time(chem: Chemistry) -> None:
    """Lowering stays under 3 seconds and compile ignores body count.

    Timing splits trace plus HLO lowering from backend compile, as
    in the move compile test. Lowering the 2 body graph on an 8 cube
    must stay under 3 seconds. The ratio pair uses a 4 cube, which
    no other test compiles, so both compiles are fresh: the 16 body
    compile must stay within 1.5 times the 2 body compile, because
    the loop body compiles once.
    """
    cfg = BodyConfig()
    cells8 = initial_cells(Config(8, 8, 8), chem)
    cells4 = initial_cells(Config(4, 4, 4), chem)

    def timings(count: int, cells) -> tuple[float, float]:
        """Return lowering seconds and total compile seconds for one count."""
        bodies = _bodies([(2, 2, 2)] * count)
        logits = _logits([{}] * count, [NONE] * count)
        started = time.perf_counter()
        lowered = jax.jit(lambda c, b, lg, k: apply_actions(c, b, lg, chem, cfg, k)).lower(
            cells, bodies, logits, jax.random.PRNGKey(0)
        )
        lowered_at = time.perf_counter()
        lowered.compile()
        return lowered_at - started, time.perf_counter() - started

    lower_two, _ = timings(2, cells8)
    _, total_two = timings(2, cells4)
    _, total_sixteen = timings(16, cells4)
    assert lower_two < 3.0
    assert total_sixteen <= 1.5 * total_two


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


def _run_cfg(cells, bodies, logits, chem, cfg):
    """Run one action step with an explicit BodyConfig through jit."""
    fn = jax.jit(lambda c, b, lg, k: apply_actions(c, b, lg, chem, cfg, k))
    return fn(cells, bodies, logits, jax.random.PRNGKey(0))


def test_inventory_lifo_pickup_place_eat(chem: Chemistry) -> None:
    """Three slots: pickup fills lowest empty; place and eat take the top filled."""
    cfg = BodyConfig(inventory_size=3)
    cells = _cells(chem, {(2, 1, 3): "rock", (3, 2, 3): "sand", (2, 2, 4): "seed"})
    bodies = _bodies_c3([(2, 2, 3)])
    cells, bodies, _ = _run_cfg(cells, bodies, _logits([{}], [PICK_UP]), chem, cfg)
    assert np.asarray(bodies.inv_has[0]).tolist() == [True, False, False]
    assert int(bodies.inv_mat[0, 0]) == _mid(chem, "sand")
    cells, bodies, _ = _run_cfg(cells, bodies, _logits([{"aim_yaw": 0.9}], [PICK_UP]), chem, cfg)
    assert np.asarray(bodies.inv_has[0]).tolist() == [True, True, False]
    assert int(bodies.inv_mat[0, 1]) == _mid(chem, "seed")
    cells, bodies, _ = _run_cfg(cells, bodies, _logits([{"aim_yaw": 0.9}], [PLACE]), chem, cfg)
    assert _mat(cells, chem, (2, 2, 4)) == "seed"
    assert np.asarray(bodies.inv_has[0]).tolist() == [True, False, False]
    cells, bodies, _ = _run_cfg(cells, bodies, _logits([{}], [EAT]), chem, cfg)
    assert not bool(np.asarray(bodies.inv_has[0]).any())
    # Four steps each charge life_cost inside apply_actions; sand energy is 0.
    assert float(bodies.energy[0]) == pytest.approx(100.0 + float(chem.energy[_mid(chem, "sand")]) - 4 * cfg.life_cost)


def test_allow_place_false_blocks_placement(chem: Chemistry) -> None:
    """With allow_place off, place is a no-op and the item stays carried."""
    cfg = BodyConfig(allow_place=False)
    cells = _cells(chem, {(2, 1, 3): "rock"})
    bodies = _bodies_c3([(2, 2, 3)]).replace(
        inv_mat=jnp.zeros((1, 3), dtype=jnp.uint8).at[0, 0].set(jnp.uint8(_mid(chem, "sand"))),
        inv_has=jnp.zeros((1, 3), dtype=jnp.bool_).at[0, 0].set(True),
    )
    cells, bodies, _ = _run_cfg(cells, bodies, _logits([{}], [PLACE]), chem, cfg)
    assert _mat(cells, chem, (3, 2, 3)) == "air"
    assert bool(bodies.inv_has[0, 0])


def test_apply_actions_matches_perf3_golden_and_conflict_order(chem: Chemistry) -> None:
    """Collapsed scatters match the git-pinned snapshot, conflict winner included.

    Four agents aim a pickup at the same brick. Exactly one (the
    first in the drawn order for the step key) must end up
    carrying it, identical to the pre-change resolution.
    """
    cfg = BodyConfig(inventory_size=4)
    cells = initial_cells(Config(16, 10, 16), chem)
    names = chem.names
    mat = np.array(cells.material)
    mat[1:-1, 1:3, 1:-1] = names.index("soil")
    mat[8, 3, 8] = names.index("brick")
    mat[8, 3, 7] = names.index("fruit")
    mat[9, 3, 8] = names.index("soil")
    mat[11, 3, 11] = names.index("seed")
    cells = cells.replace(material=jnp.asarray(mat, jnp.uint8))
    pos = [(7, 3, 8), (7, 3, 8), (7, 3, 8), (7, 3, 8), (8, 3, 6), (8, 3, 10), (10, 3, 8), (11, 3, 12), (3, 3, 3)]
    facing = [0, 0, 0, 0, 1, 2, 2, 3, 0]
    count = len(pos)
    inv_mat = np.zeros((count, 4), np.uint8)
    inv_has = np.zeros((count, 4), bool)
    inv_mat[5, 3] = names.index("brick")
    inv_has[5, 3] = True
    bodies = Bodies(
        pos=jnp.asarray(pos, jnp.int32),
        facing=jnp.asarray(facing, jnp.int32),
        energy=jnp.full((count,), 100.0, jnp.float32),
        health=jnp.full((count,), 100.0, jnp.float32),
        body_temp=jnp.full((count,), 20.0, jnp.float32),
        grounded=jnp.ones((count,), jnp.bool_),
        inv_mat=jnp.asarray(inv_mat),
        inv_temp=jnp.zeros((count, 4), jnp.bfloat16),
        inv_age=jnp.zeros((count, 4), jnp.uint8),
        inv_burn=jnp.zeros((count, 4), jnp.uint8),
        inv_has=jnp.asarray(inv_has),
        alive=jnp.ones((count,), jnp.bool_),
    )
    logits = np.zeros((count, 13), np.float32)
    logits[0:4, 9] = 0.9
    logits[4, 8] = 0.9
    logits[5, 10] = 0.9
    logits[6, 11] = 0.9
    logits[7, 12] = 0.9
    logits[8, 1] = 0.9
    logits[8, 6] = 0.9
    apply = jax.jit(lambda c, b, k: apply_actions(c, b, jnp.asarray(logits), chem, cfg, k))
    golden = np.load(Path(__file__).parent / "golden_perf3_actions.npz")
    keys = jax.random.split(jax.random.PRNGKey(777), 3)
    for t in range(3):
        cells, bodies, expected = apply(cells, bodies, keys[t])
        jax.block_until_ready(cells.material)
        got_map = {f"cells_{f}": getattr(cells, f) for f in ("material", "temp", "charge", "burn", "age", "sound")}
        got_map.update(
            {
                f"bodies_{f}": getattr(bodies, f)
                for f in (
                    "pos",
                    "facing",
                    "energy",
                    "health",
                    "inv_mat",
                    "inv_temp",
                    "inv_age",
                    "inv_burn",
                    "inv_has",
                    "alive",
                    "grounded",
                )
            }
        )
        got_map["expected"] = expected
        for name, got in got_map.items():
            want = golden[name][t]
            got_arr = np.asarray(got)
            if want.dtype.kind == "V":
                got_arr, want = got_arr.view(np.uint16), want.view(np.uint16)
            np.testing.assert_array_equal(got_arr, want)
        if t == 0:
            assert int(np.asarray(bodies.inv_has)[0:4].sum()) == 1
