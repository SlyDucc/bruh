"""Conflict-free body actions from 13 logits (ADR 0012, slice 7).

This module is layer 5. It imports layers 1 to 4 and `bodies`, and it
never names a material. Cells cleared by an action take the first
material id with the `empty` tag in the compiled chemistry.

Logit layout: 0 turn, 1 move_forward, 2 move_side, 3 jump_climb,
4 aim_pitch, 5 aim_yaw, 6 signal, and 7..12 an interact choice over
[none, eat, pick_up, place, dig, push]. The interact sub-action is
the argmax of logits 7..12; ties go to the lowest index, so none
wins ties. Actions resolve one body at a time in a drawn order, so
two bodies cannot enter one cell, take one cell payload, or overlap.
"""

import jax
import jax.numpy as jnp

from .bodies import Bodies, BodyConfig, is_passable
from .cells import Cells
from .chemistry import Chemistry
from .schema import LIQUID

N_ACTIONS = 13
FWD = jnp.asarray(((1, 0), (0, 1), (-1, 0), (0, -1)), dtype=jnp.int32)
RIGHT = jnp.asarray(((0, 1), (-1, 0), (0, -1), (1, 0)), dtype=jnp.int32)
_CHOICE_EAT = 1
_CHOICE_PICK_UP = 2
_CHOICE_PLACE = 3
_CHOICE_DIG = 4
_CHOICE_PUSH = 5


class _ChemView:
    """Attribute view over the chemistry arrays the actions read."""

    def __init__(self, arrays) -> None:
        (self.state, self.empty, self.hardness, self.energy) = arrays[:4]
        (self.toxicity, self.carryable, self.break_into, self.mass) = arrays[4:]


def _chem_view(arrays) -> _ChemView:
    """Wrap carried chemistry arrays for attribute access in helpers."""
    return _ChemView(arrays)


def _inside(x: jax.Array, y: jax.Array, z: jax.Array, shape: tuple[int, int, int]) -> jax.Array:
    """Return where a cell is strictly inside the outer shell."""
    return (x >= 1) & (x <= shape[0] - 2) & (y >= 1) & (y <= shape[1] - 2) & (z >= 1) & (z <= shape[2] - 2)


def _clip3(cells: Cells, x: jax.Array, y: jax.Array, z: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Clip cell coordinates into the grid for safe gathers and writes."""
    shape = cells.material.shape
    return jnp.clip(x, 0, shape[0] - 1), jnp.clip(y, 0, shape[1] - 1), jnp.clip(z, 0, shape[2] - 1)


def _mat_at(cells: Cells, x: jax.Array, y: jax.Array, z: jax.Array) -> jax.Array:
    """Gather the material id at clipped cell coordinates."""
    cx, cy, cz = _clip3(cells, x, y, z)
    return cells.material[cx, cy, cz]


def _occupied_by_other(bodies: Bodies, tx: jax.Array, ty: jax.Array, tz: jax.Array, self_i: jax.Array) -> jax.Array:
    """Return where a living body other than `self_i` is at the target."""
    same = jnp.all(bodies.pos == jnp.stack([tx, ty, tz]), axis=1)
    idx = jnp.arange(int(bodies.pos.shape[0]))
    return jnp.any(bodies.alive & same & (idx != self_i))


def _grounded_at(
    bodies: Bodies, cells: Cells, chem: Chemistry, x: jax.Array, y: jax.Array, z: jax.Array, self_i: jax.Array
) -> jax.Array:
    """Return where a body at the cell rests on matter, a body, or liquid."""
    below_y = jnp.maximum(y - 1, 0)
    below_blocked = ~is_passable(_mat_at(cells, x, below_y, z), chem)
    in_liquid = chem.state[_mat_at(cells, x, y, z)] == LIQUID
    return (y <= 1) | below_blocked | _occupied_by_other(bodies, x, below_y, z, self_i) | in_liquid


def _free_at(
    bodies: Bodies, cells: Cells, chem: Chemistry, x: jax.Array, y: jax.Array, z: jax.Array, self_i: jax.Array
) -> jax.Array:
    """Return where a cell is interior, passable, and free of other bodies."""
    return (
        _inside(x, y, z, cells.material.shape)
        & is_passable(_mat_at(cells, x, y, z), chem)
        & ~_occupied_by_other(bodies, x, y, z, self_i)
    )


def _add_sound(cells: Cells, x: jax.Array, y: jax.Array, z: jax.Array, amount: jax.Array, cond: jax.Array) -> Cells:
    """Add a coarse sound value at a cell when `cond` holds."""
    cx = jnp.clip(x // 2, 0, cells.sound.shape[0] - 1)
    cy = jnp.clip(y // 2, 0, cells.sound.shape[1] - 1)
    cz = jnp.clip(z // 2, 0, cells.sound.shape[2] - 1)
    add = jnp.where(cond, jnp.asarray(amount, jnp.bfloat16), jnp.zeros((), jnp.bfloat16))
    return cells.replace(sound=cells.sound.at[cx, cy, cz].add(add))


def _move_intent(logits_i: jax.Array, facing_new: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return the dominant horizontal intent `(dx, dz, has_intent)`."""
    forward = logits_i[1]
    side = logits_i[2]
    use_forward = jnp.abs(forward) >= jnp.abs(side)
    has_intent = jnp.maximum(jnp.abs(forward), jnp.abs(side)) > 0.33
    basis_f = FWD[facing_new]
    basis_r = RIGHT[facing_new]
    basis_x = jnp.where(use_forward, basis_f[0], basis_r[0])
    basis_z = jnp.where(use_forward, basis_f[1], basis_r[1])
    value = jnp.where(use_forward, forward, side)
    sign = jnp.where(value >= 0.0, jnp.int32(1), jnp.int32(-1))
    dx = jnp.where(has_intent, basis_x * sign, jnp.int32(0))
    dz = jnp.where(has_intent, basis_z * sign, jnp.int32(0))
    return dx.astype(jnp.int32), dz.astype(jnp.int32), has_intent


def _candidate(
    cells: Cells,
    bodies: Bodies,
    chem: Chemistry,
    self_i: jax.Array,
    x: jax.Array,
    y: jax.Array,
    z: jax.Array,
    dx: jax.Array,
    dz: jax.Array,
    has_intent: jax.Array,
    jump: jax.Array,
    grounded_start: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Pick the climb, jump, gravity, or horizontal destination cell."""
    hx, hz = x + dx, z + dz
    shape = cells.material.shape
    blocked_by_matter = _inside(hx, y, hz, shape) & ~is_passable(_mat_at(cells, hx, y, hz), chem)
    climb = (jump > 0.33) & grounded_start & has_intent & blocked_by_matter
    climb = climb & _free_at(bodies, cells, chem, x, y + 1, z, self_i)
    climb = climb & _free_at(bodies, cells, chem, hx, y + 1, hz, self_i)
    jump_up = (jump > 0.33) & grounded_start & _free_at(bodies, cells, chem, x, y + 1, z, self_i)
    gravity = ~grounded_start & _free_at(bodies, cells, chem, x, y - 1, z, self_i)
    horizontal = grounded_start & has_intent & _free_at(bodies, cells, chem, hx, y, hz, self_i)
    nx = jnp.where(climb, hx, jnp.where(jump_up, x, jnp.where(gravity, x, jnp.where(horizontal, hx, x))))
    ny = jnp.where(climb | jump_up, y + 1, jnp.where(gravity, y - 1, jnp.where(horizontal, y, y)))
    nz = jnp.where(climb, hz, jnp.where(jump_up, z, jnp.where(gravity, z, jnp.where(horizontal, hz, z))))
    return nx, ny, nz


def _apply_move(cells: Cells, bodies: Bodies, chem: Chemistry, cfg: BodyConfig, i: jax.Array, logits_i: jax.Array):
    """Turn, then move, climb, jump, or fall for one body."""
    pos_i = bodies.pos[i]
    x, y, z = pos_i[0], pos_i[1], pos_i[2]
    turn_step = jnp.where(logits_i[0] > 0.33, 1, jnp.where(logits_i[0] < -0.33, -1, 0))
    facing_new = (bodies.facing[i] + turn_step) % 4
    grounded_start = _grounded_at(bodies, cells, chem, x, y, z, i)
    dx, dz, has_intent = _move_intent(logits_i, facing_new)
    nx, ny, nz = _candidate(cells, bodies, chem, i, x, y, z, dx, dz, has_intent, logits_i[3], grounded_start)
    alive_i = bodies.alive[i]
    moved = ((nx != x) | (ny != y) | (nz != z)) & alive_i
    eff_x = jnp.where(alive_i, nx, x)
    eff_y = jnp.where(alive_i, ny, y)
    eff_z = jnp.where(alive_i, nz, z)
    new_pos = jnp.stack([eff_x, eff_y, eff_z])
    bodies = bodies.replace(
        pos=bodies.pos.at[i].set(new_pos),
        facing=bodies.facing.at[i].set(jnp.where(alive_i, facing_new, bodies.facing[i])),
    )
    cells = _add_sound(cells, eff_x, eff_y, eff_z, jnp.float32(cfg.passive_move_sound), moved)
    move_cost = jnp.where(moved, jnp.float32(cfg.move_cost), jnp.float32(0.0))
    return cells, bodies, facing_new, eff_x, eff_y, eff_z, move_cost


def _aim_dir(logits_i: jax.Array, facing_new: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return the aim direction `(ax, ay, az)` from pitch and yaw logits."""
    ay = jnp.where(logits_i[4] > 0.33, 1, jnp.where(logits_i[4] < -0.33, -1, 0)).astype(jnp.int32)
    yaw = logits_i[5]
    forward = FWD[facing_new]
    right = RIGHT[facing_new]
    straight = (ay != 0) & (jnp.abs(yaw) < 0.25)
    to_right = yaw > 0.33
    to_left = yaw < -0.33
    ax = jnp.where(straight, 0, jnp.where(to_right, right[0], jnp.where(to_left, -right[0], forward[0])))
    az = jnp.where(straight, 0, jnp.where(to_right, right[1], jnp.where(to_left, -right[1], forward[1])))
    return ax.astype(jnp.int32), ay, az.astype(jnp.int32)


def _clear_at(cells: Cells, tx: jax.Array, ty: jax.Array, tz: jax.Array, empty_u8: jax.Array, cond: jax.Array) -> Cells:
    """Clear a cell to the empty material, also zeroing burn and age."""
    cx, cy, cz = _clip3(cells, tx, ty, tz)
    return cells.replace(
        material=cells.material.at[cx, cy, cz].set(jnp.where(cond, empty_u8, cells.material[cx, cy, cz])),
        burn=cells.burn.at[cx, cy, cz].set(jnp.where(cond, jnp.uint8(0), cells.burn[cx, cy, cz])),
        age=cells.age.at[cx, cy, cz].set(jnp.where(cond, jnp.uint8(0), cells.age[cx, cy, cz])),
    )


def _first_empty(has_row) -> tuple[jax.Array, jax.Array]:
    """Return `(has_space, first empty slot)` for one inventory row."""
    return jnp.any(~has_row), jnp.argmax(~has_row)


def _last_filled(has_row) -> tuple[jax.Array, jax.Array]:
    """Return `(has_any, top filled slot)` for one inventory row."""
    return jnp.any(has_row), (has_row.shape[0] - 1) - jnp.argmax(has_row[::-1])


def _do_eat(cells, bodies, chem, cfg, i, choice, tx, ty, tz, valid, alive_i, empty_u8):
    """Eat a soft target cell, or a carried item when the target is empty."""
    tmat = _mat_at(cells, tx, ty, tz)
    is_empty = chem.empty[tmat]
    can_cell = alive_i & valid & ~is_empty & (chem.hardness[tmat] <= cfg.eat_max_hardness)
    has_any, slot = _last_filled(bodies.inv_has[i])
    can_inv = alive_i & ~can_cell & ((~valid) | is_empty) & has_any
    eat_inv = alive_i & can_inv
    gain = jnp.where(
        can_cell, chem.energy[tmat], jnp.where(eat_inv, chem.energy[bodies.inv_mat[i, slot]], jnp.float32(0.0))
    )
    tox = jnp.where(
        can_cell, chem.toxicity[tmat], jnp.where(eat_inv, chem.toxicity[bodies.inv_mat[i, slot]], jnp.float32(0.0))
    )
    cells = _clear_at(cells, tx, ty, tz, empty_u8, can_cell & (jnp.asarray(choice) == _CHOICE_EAT))
    active = (jnp.asarray(choice) == _CHOICE_EAT) & (can_cell | eat_inv)
    bodies = bodies.replace(
        energy=bodies.energy.at[i].add(jnp.where(active, gain, jnp.float32(0.0))),
        health=bodies.health.at[i].add(jnp.where(active, -tox, jnp.float32(0.0))),
        inv_has=bodies.inv_has.at[i, slot].set(jnp.where(active & eat_inv, jnp.bool_(False), bodies.inv_has[i, slot])),
    )
    return cells, bodies


def _do_pick_up(cells, bodies, chem, i, choice, tx, ty, tz, valid, alive_i, empty_u8):
    """Copy a carryable target cell payload into the first empty inventory slot."""
    tmat = _mat_at(cells, tx, ty, tz)
    cx, cy, cz = _clip3(cells, tx, ty, tz)
    has_space, slot = _first_empty(bodies.inv_has[i])
    cond = (
        alive_i
        & valid
        & (jnp.asarray(choice) == _CHOICE_PICK_UP)
        & has_space
        & ~chem.empty[tmat]
        & chem.carryable[tmat]
    )
    bodies = bodies.replace(
        inv_mat=bodies.inv_mat.at[i, slot].set(jnp.where(cond, tmat, bodies.inv_mat[i, slot])),
        inv_temp=bodies.inv_temp.at[i, slot].set(jnp.where(cond, cells.temp[cx, cy, cz], bodies.inv_temp[i, slot])),
        inv_age=bodies.inv_age.at[i, slot].set(jnp.where(cond, cells.age[cx, cy, cz], bodies.inv_age[i, slot])),
        inv_burn=bodies.inv_burn.at[i, slot].set(jnp.where(cond, cells.burn[cx, cy, cz], bodies.inv_burn[i, slot])),
        inv_has=bodies.inv_has.at[i, slot].set(jnp.where(cond, jnp.bool_(True), bodies.inv_has[i, slot])),
    )
    return _clear_at(cells, tx, ty, tz, empty_u8, cond), bodies


def _do_place(cells, bodies, chem, cfg, i, choice, tx, ty, tz, valid, alive_i):
    """Write the top filled inventory slot into a valid empty target cell."""
    tmat = _mat_at(cells, tx, ty, tz)
    cx, cy, cz = _clip3(cells, tx, ty, tz)
    occupied = _occupied_by_other(bodies, tx, ty, tz, i)
    has_any, slot = _last_filled(bodies.inv_has[i])
    cond = (
        alive_i
        & valid
        & (jnp.asarray(choice) == _CHOICE_PLACE)
        & has_any
        & jnp.bool_(cfg.allow_place)
        & chem.empty[tmat]
        & ~occupied
    )
    cells = cells.replace(
        material=cells.material.at[cx, cy, cz].set(jnp.where(cond, bodies.inv_mat[i, slot], tmat)),
        temp=cells.temp.at[cx, cy, cz].set(jnp.where(cond, bodies.inv_temp[i, slot], cells.temp[cx, cy, cz])),
        age=cells.age.at[cx, cy, cz].set(jnp.where(cond, bodies.inv_age[i, slot], cells.age[cx, cy, cz])),
        burn=cells.burn.at[cx, cy, cz].set(jnp.where(cond, bodies.inv_burn[i, slot], cells.burn[cx, cy, cz])),
    )
    bodies = bodies.replace(
        inv_has=bodies.inv_has.at[i, slot].set(jnp.where(cond, jnp.bool_(False), bodies.inv_has[i, slot]))
    )
    return cells, bodies


def _do_dig(cells, chem, cfg, choice, tx, ty, tz, valid, alive_i, empty_id):
    """Break a soft enough target cell; returns the charged action cost."""
    tmat = _mat_at(cells, tx, ty, tz)
    cx, cy, cz = _clip3(cells, tx, ty, tz)
    cond = (
        alive_i
        & valid
        & (jnp.asarray(choice) == _CHOICE_DIG)
        & ~chem.empty[tmat]
        & (chem.hardness[tmat] <= cfg.dig_strength)
    )
    broken = jnp.where(chem.break_into[tmat] >= 0, chem.break_into[tmat], empty_id)
    cells = cells.replace(
        material=cells.material.at[cx, cy, cz].set(jnp.where(cond, broken.astype(jnp.uint8), tmat)),
        burn=cells.burn.at[cx, cy, cz].set(jnp.where(cond, jnp.uint8(0), cells.burn[cx, cy, cz])),
        age=cells.age.at[cx, cy, cz].set(jnp.where(cond, jnp.uint8(0), cells.age[cx, cy, cz])),
    )
    cells = _add_sound(cells, tx, ty, tz, jnp.float32(cfg.passive_dig_sound), cond)
    return cells, jnp.where(cond, jnp.float32(cfg.action_cost), jnp.float32(0.0))


def _do_push(cells, bodies, chem, cfg, i, choice, tx, ty, tz, ax, ay, az, valid, alive_i, empty_u8):
    """Move a light enough target payload one cell further along the aim."""
    tmat = _mat_at(cells, tx, ty, tz)
    bx, by, bz = tx + ax, ty + ay, tz + az
    bmat = _mat_at(cells, bx, by, bz)
    tcx, tcy, tcz = _clip3(cells, tx, ty, tz)
    bcx, bcy, bcz = _clip3(cells, bx, by, bz)
    cond = (
        alive_i
        & valid
        & (jnp.asarray(choice) == _CHOICE_PUSH)
        & _inside(bx, by, bz, cells.material.shape)
        & ~chem.empty[tmat]
        & chem.empty[bmat]
        & ~_occupied_by_other(bodies, bx, by, bz, i)
        & (chem.mass[tmat] <= cfg.push_strength)
    )
    cells = cells.replace(
        material=cells.material.at[bcx, bcy, bcz].set(jnp.where(cond, tmat, bmat)),
        temp=cells.temp.at[bcx, bcy, bcz].set(jnp.where(cond, cells.temp[tcx, tcy, tcz], cells.temp[bcx, bcy, bcz])),
        charge=cells.charge.at[bcx, bcy, bcz].set(
            jnp.where(cond, cells.charge[tcx, tcy, tcz], cells.charge[bcx, bcy, bcz])
        ),
        burn=cells.burn.at[bcx, bcy, bcz].set(jnp.where(cond, cells.burn[tcx, tcy, tcz], cells.burn[bcx, bcy, bcz])),
        age=cells.age.at[bcx, bcy, bcz].set(jnp.where(cond, cells.age[tcx, tcy, tcz], cells.age[bcx, bcy, bcz])),
    )
    cells = _clear_at(cells, tx, ty, tz, empty_u8, cond)
    return cells, jnp.where(cond, jnp.float32(cfg.action_cost), jnp.float32(0.0))


def _apply_interact(cells, bodies, chem, cfg, i, choice, tx, ty, tz, ax, ay, az, valid, alive_i, empty_id, empty_u8):
    """Run the chosen interact sub-action and return its charged cost."""
    cells, bodies = _do_eat(cells, bodies, chem, cfg, i, choice, tx, ty, tz, valid, alive_i, empty_u8)
    cells, bodies = _do_pick_up(cells, bodies, chem, i, choice, tx, ty, tz, valid, alive_i, empty_u8)
    cells, bodies = _do_place(cells, bodies, chem, cfg, i, choice, tx, ty, tz, valid, alive_i)
    cells, dig_cost = _do_dig(cells, chem, cfg, choice, tx, ty, tz, valid, alive_i, empty_id)
    cells, push_cost = _do_push(cells, bodies, chem, cfg, i, choice, tx, ty, tz, ax, ay, az, valid, alive_i, empty_u8)
    return cells, bodies, dig_cost + push_cost


def _apply_signal(cells, cfg, x, y, z, signal, alive_i):
    """Add signal sound at the body cell; return the charged cost."""
    cond = alive_i & (jnp.abs(signal) > 0.2)
    cells = _add_sound(cells, x, y, z, jnp.abs(signal) * jnp.float32(cfg.signal_amp), cond)
    cost = jnp.where(cond, jnp.float32(cfg.signal_cost) * jnp.abs(signal), jnp.float32(0.0))
    return cells, cost


def _step_one(idx, carry, cfg):
    """Resolve one body in the drawn order, then charge its step costs."""
    cells, bodies, expected, logits, order, empty_id, chem_arrays = carry
    chem = _chem_view(chem_arrays)
    i = order[idx]
    logits_i = logits[i]
    alive_i = bodies.alive[i]
    cells, bodies, facing_new, nx, ny, nz, move_cost = _apply_move(cells, bodies, chem, cfg, i, logits_i)
    ax, ay, az = _aim_dir(logits_i, facing_new)
    tx, ty, tz = nx + ax, ny + ay, nz + az
    valid = _inside(tx, ty, tz, cells.material.shape)
    choice = jnp.argmax(logits_i[7:13])
    empty_u8 = empty_id.astype(jnp.uint8)
    cells, bodies, action_cost = _apply_interact(
        cells, bodies, chem, cfg, i, choice, tx, ty, tz, ax, ay, az, valid, alive_i, empty_id, empty_u8
    )
    cells, signal_cost = _apply_signal(cells, cfg, nx, ny, nz, logits_i[6], alive_i)
    step_cost = jnp.where(alive_i, jnp.float32(cfg.life_cost) + move_cost + action_cost + signal_cost, jnp.float32(0.0))
    energy_now = jnp.where(alive_i, bodies.energy[i] - step_cost, bodies.energy[i])
    grounded_now = jnp.where(alive_i, _grounded_at(bodies, cells, chem, nx, ny, nz, i), bodies.grounded[i])
    bodies = bodies.replace(
        energy=bodies.energy.at[i].set(energy_now),
        grounded=bodies.grounded.at[i].set(grounded_now),
    )
    return cells, bodies, expected.at[i].set(step_cost), logits, order, empty_id, chem_arrays


def apply_actions(cells: Cells, bodies: Bodies, logits: jax.Array, chem: Chemistry, cfg: BodyConfig, key: jax.Array):
    """Resolve all body actions in a drawn order without conflicts.

    Returns `(new_cells, new_bodies, expected_step_cost)`. The loop
    runs once per body in an order drawn from `key`, so the first
    body to take a target cell wins and later bodies see it taken.
    """
    count = int(bodies.pos.shape[0])
    order = jax.random.permutation(key, count)
    empty_id = jnp.argmax(chem.empty).astype(jnp.int32)
    chem_arrays = (
        chem.state,
        chem.empty,
        chem.hardness,
        chem.energy,
        chem.toxicity,
        chem.carryable,
        chem.break_into,
        chem.mass,
    )
    init = (cells, bodies, jnp.zeros((count,), dtype=jnp.float32), logits, order, empty_id, chem_arrays)
    body_fn = lambda idx, carry: _step_one(idx, carry, cfg)  # noqa: E731
    cells, bodies, expected, _, _, _, _ = jax.lax.fori_loop(0, count, body_fn, init)
    return cells, bodies, expected
