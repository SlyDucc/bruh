"""Conflict-free body actions from 13 logits (ADR 0012, slice 7); layer 5, never names a material.
Logits: 0 turn, 1 forward, 2 side, 3 jump, 4 pitch, 5 yaw, 6 signal, 7..12 interact [none, eat, pick_up, place,
dig, push] (argmax, ties to none). Bodies resolve one at a time in drawn order, so targets never contend.
"""

from functools import cache

import jax
import jax.numpy as jnp

from ..cells import Cells
from ..chemistry import Chemistry
from ..schema.base import LIQUID
from .bodies import Bodies, BodyConfig, is_passable, signal_array

N_ACTIONS = 13


def n_actions_for(cfg: BodyConfig) -> int:
    """Return the logit width for one body config (13 legacy; +1 per extra vocal channel)."""
    return N_ACTIONS + max(0, int(cfg.signal_channels) - 1)


@cache
def _basis_jax(name: str) -> jax.Array:
    """Return cached JAX basis table named `name`, built under compile-time eval (no tracer cached)."""
    table = ((1, 0), (0, 1), (-1, 0), (0, -1)) if name == "FWD" else ((0, 1), (-1, 0), (0, -1), (1, 0))
    with jax.ensure_compile_time_eval():
        return jnp.asarray(table, dtype=jnp.int32)


def __getattr__(name: str) -> jax.Array:
    """Return `FWD` or `RIGHT` as a JAX array, built on first access so import does no JAX work."""
    if name not in {"FWD", "RIGHT"}:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return _basis_jax(name)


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
        & (~_occupied_by_other(bodies, x, y, z, self_i))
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
    basis_f = _basis_jax("FWD")[facing_new]
    basis_r = _basis_jax("RIGHT")[facing_new]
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
    new_pos = jnp.where(alive_i, jnp.stack([nx, ny, nz]), pos_i)
    eff_x, eff_y, eff_z = new_pos[0], new_pos[1], new_pos[2]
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
    forward = _basis_jax("FWD")[facing_new]
    right = _basis_jax("RIGHT")[facing_new]
    straight = (ay != 0) & (jnp.abs(yaw) < 0.25)
    to_right = yaw > 0.33
    to_left = yaw < -0.33
    ax = jnp.where(straight, 0, jnp.where(to_right, right[0], jnp.where(to_left, -right[0], forward[0])))
    az = jnp.where(straight, 0, jnp.where(to_right, right[1], jnp.where(to_left, -right[1], forward[1])))
    return ax.astype(jnp.int32), ay, az.astype(jnp.int32)


def _first_empty(has_row) -> tuple[jax.Array, jax.Array]:
    """Return `(has_space, first empty slot)` for one inventory row."""
    return jnp.any(~has_row), jnp.argmax(~has_row)


def _last_filled(has_row) -> tuple[jax.Array, jax.Array]:
    """Return `(has_any, top filled slot)` for one inventory row."""
    return jnp.any(has_row), (has_row.shape[0] - 1) - jnp.argmax(has_row[::-1])


def _interact_eat(alive_i, valid, is_empty, chem, cfg, bodies, i, choice, tmat, target_free, has_any, slot_last):
    """Return `(eat_active, gain, tox, eat_clear, eat_inv)` for the eat choice."""
    can_cell = alive_i & valid & ~is_empty & (chem.hardness[tmat] <= cfg.eat_max_hardness) & target_free
    eat_inv = alive_i & ~can_cell & ((~valid) | is_empty) & has_any
    eat_active = (choice == _CHOICE_EAT) & (can_cell | eat_inv)
    inv_mat = bodies.inv_mat[i, slot_last]
    gain = jnp.where(can_cell, chem.energy[tmat], jnp.where(eat_inv, chem.energy[inv_mat], jnp.float32(0.0)))
    tox = jnp.where(can_cell, chem.toxicity[tmat], jnp.where(eat_inv, chem.toxicity[inv_mat], jnp.float32(0.0)))
    return eat_active, gain, tox, can_cell & (choice == _CHOICE_EAT), eat_inv


def _interact_pick_up(alive_i, valid, choice, has_space, is_empty, chem, tmat, target_free):
    return alive_i & valid & (choice == _CHOICE_PICK_UP) & has_space & ~is_empty & chem.carryable[tmat] & target_free


def _interact_place(alive_i, valid, choice, has_any, cfg, is_empty, target_free):
    """Return where the place choice writes the top inventory item into the target."""
    return alive_i & valid & (choice == _CHOICE_PLACE) & has_any & jnp.bool_(cfg.allow_place) & is_empty & target_free


def _interact_dig(alive_i, valid, choice, is_empty, chem, cfg, tmat, target_free, empty_id):
    """Return `(dig_cond, broken)` for the dig choice."""
    dig_cond = alive_i & valid & (choice == _CHOICE_DIG) & ~is_empty & (chem.hardness[tmat] <= cfg.dig_strength)
    dig_cond = dig_cond & target_free
    broken = jnp.where(chem.break_into[tmat] >= 0, chem.break_into[tmat], empty_id)
    return dig_cond, broken


def _interact_push(alive_i, valid, choice, cells, chem, cfg, bodies, i, bx, by, bz, bmat, is_empty, tmat, target_free):
    """Return where the push choice moves the target material one step beyond."""
    return (
        alive_i
        & valid
        & (choice == _CHOICE_PUSH)
        & _inside(bx, by, bz, cells.material.shape)
        & ~is_empty
        & chem.empty[bmat]
        & target_free
        & ~_occupied_by_other(bodies, bx, by, bz, i)
        & (chem.mass[tmat] <= cfg.push_strength)
    )


def _interact_scatter(cells, cfg, tx, ty, tz, dig_cond, tvals, bvals):
    """Scatter target and beyond-cell fields, then add the dig sound."""
    tcx, tcy, tcz, new_tmat, new_ttemp, new_tburn, new_tage, new_tcharge = tvals
    bcx, bcy, bcz, new_bmat, new_btemp, new_bburn, new_bage, new_bcharge = bvals
    cells = cells.replace(
        material=cells.material.at[tcx, tcy, tcz].set(new_tmat),
        temp=cells.temp.at[tcx, tcy, tcz].set(new_ttemp),
        burn=cells.burn.at[tcx, tcy, tcz].set(new_tburn),
        age=cells.age.at[tcx, tcy, tcz].set(new_tage),
        charge=cells.charge.at[tcx, tcy, tcz].set(new_tcharge),
    )
    cells = cells.replace(
        material=cells.material.at[bcx, bcy, bcz].set(new_bmat),
        temp=cells.temp.at[bcx, bcy, bcz].set(new_btemp),
        burn=cells.burn.at[bcx, bcy, bcz].set(new_bburn),
        age=cells.age.at[bcx, bcy, bcz].set(new_bage),
        charge=cells.charge.at[bcx, bcy, bcz].set(new_bcharge),
    )
    return _add_sound(cells, tx, ty, tz, jnp.float32(cfg.passive_dig_sound), dig_cond)


def _interact_finish(bodies, cfg, i, conds, gain, tox, tmat, ttemp, tage, tburn, slot_first, slot_last):
    """Apply energy, health, and inventory outcomes; return `(bodies, action_cost)`."""
    pickup_cond, place_cond, dig_cond, push_cond, eat_active, eat_inv = conds
    slot_chosen = jnp.where(pickup_cond, slot_first, slot_last)
    new_has = jnp.where(
        pickup_cond,
        jnp.bool_(True),
        jnp.where((eat_active & eat_inv) | place_cond, jnp.bool_(False), bodies.inv_has[i, slot_chosen]),
    )
    bodies = bodies.replace(
        energy=bodies.energy.at[i].add(jnp.where(eat_active, gain, jnp.float32(0.0))),
        health=bodies.health.at[i].add(jnp.where(eat_active, -tox, jnp.float32(0.0))),
        inv_mat=bodies.inv_mat.at[i, slot_first].set(jnp.where(pickup_cond, tmat, bodies.inv_mat[i, slot_first])),
        inv_temp=bodies.inv_temp.at[i, slot_first].set(jnp.where(pickup_cond, ttemp, bodies.inv_temp[i, slot_first])),
        inv_age=bodies.inv_age.at[i, slot_first].set(jnp.where(pickup_cond, tage, bodies.inv_age[i, slot_first])),
        inv_burn=bodies.inv_burn.at[i, slot_first].set(jnp.where(pickup_cond, tburn, bodies.inv_burn[i, slot_first])),
        inv_has=bodies.inv_has.at[i, slot_chosen].set(new_has),
    )
    dig_cost = jnp.where(dig_cond, jnp.float32(cfg.action_cost), jnp.float32(0.0))
    push_cost = jnp.where(push_cond, jnp.float32(cfg.action_cost), jnp.float32(0.0))
    return bodies, dig_cost + push_cost


def _apply_interact(cells, bodies, chem, cfg, i, choice, tx, ty, tz, ax, ay, az, valid, alive_i, empty_id, empty_u8):
    """Run the chosen interact sub-action with one scatter set per field (legacy where order kept)."""
    tcx, tcy, tcz = _clip3(cells, tx, ty, tz)
    bx, by, bz = tx + ax, ty + ay, tz + az
    bcx, bcy, bcz = _clip3(cells, bx, by, bz)
    tmat, ttemp, tage, tburn = (
        cells.material[tcx, tcy, tcz],
        cells.temp[tcx, tcy, tcz],
        cells.age[tcx, tcy, tcz],
        cells.burn[tcx, tcy, tcz],
    )
    bmat = cells.material[bcx, bcy, bcz]
    is_empty = chem.empty[tmat]
    choice = jnp.asarray(choice)
    has_any, slot_last = _last_filled(bodies.inv_has[i])
    has_space, slot_first = _first_empty(bodies.inv_has[i])
    target_free = ~_occupied_by_other(bodies, tx, ty, tz, i)
    tcharge = cells.charge[tcx, tcy, tcz]
    bcharge = cells.charge[bcx, bcy, bcz]
    eat_active, gain, tox, eat_clear, eat_inv = _interact_eat(
        alive_i, valid, is_empty, chem, cfg, bodies, i, choice, tmat, target_free, has_any, slot_last
    )
    pickup_cond = _interact_pick_up(alive_i, valid, choice, has_space, is_empty, chem, tmat, target_free)
    place_cond = _interact_place(alive_i, valid, choice, has_any, cfg, is_empty, target_free)
    dig_cond, broken = _interact_dig(alive_i, valid, choice, is_empty, chem, cfg, tmat, target_free, empty_id)
    push_cond = _interact_push(
        alive_i, valid, choice, cells, chem, cfg, bodies, i, bx, by, bz, bmat, is_empty, tmat, target_free
    )
    zeroed = dig_cond | eat_clear | pickup_cond | push_cond
    new_tmat = jnp.where(eat_clear, empty_u8, tmat)
    new_tmat = jnp.where(pickup_cond, empty_u8, new_tmat)
    new_tmat = jnp.where(place_cond, bodies.inv_mat[i, slot_last], new_tmat)
    new_tmat = jnp.where(dig_cond, broken.astype(jnp.uint8), new_tmat)
    new_tmat = jnp.where(push_cond, empty_u8, new_tmat)
    new_tage = jnp.where(place_cond, bodies.inv_age[i, slot_last], jnp.where(zeroed, jnp.uint8(0), tage))
    new_tburn = jnp.where(place_cond, bodies.inv_burn[i, slot_last], jnp.where(zeroed, jnp.uint8(0), tburn))
    new_ttemp = jnp.where(place_cond, bodies.inv_temp[i, slot_last], ttemp)
    new_bmat = jnp.where(push_cond, tmat, bmat)
    new_btemp = jnp.where(push_cond, ttemp, cells.temp[bcx, bcy, bcz])
    new_tcharge = jnp.where(zeroed | place_cond, jnp.zeros((), dtype=cells.charge.dtype), tcharge)
    new_bcharge = jnp.where(push_cond, tcharge, bcharge)
    new_bburn = jnp.where(push_cond, tburn, cells.burn[bcx, bcy, bcz])
    new_bage = jnp.where(push_cond, tage, cells.age[bcx, bcy, bcz])
    tvals = (tcx, tcy, tcz, new_tmat, new_ttemp, new_tburn, new_tage, new_tcharge)
    bvals = (bcx, bcy, bcz, new_bmat, new_btemp, new_bburn, new_bage, new_bcharge)
    cells = _interact_scatter(cells, cfg, tx, ty, tz, dig_cond, tvals, bvals)
    conds = (pickup_cond, place_cond, dig_cond, push_cond, eat_active, eat_inv)
    bodies, cost = _interact_finish(bodies, cfg, i, conds, gain, tox, tmat, ttemp, tage, tburn, slot_first, slot_last)
    return cells, bodies, cost


def _apply_signal(cells, bodies, cfg, i, x, y, z, logits_i, alive_i):
    """Emit one vocal signal for body `i` (logit 6 legacy path, or vocal channels past the 0.2 deadband)."""
    channels = int(cfg.signal_channels)
    if channels >= 1:
        vocal = jnp.concatenate([logits_i[6:7], logits_i[13 : 13 + channels - 1]]).astype(jnp.float32)
        live = alive_i & jnp.bool_(cfg.allow_signal) & (jnp.abs(vocal) > 0.2)
        stored = jnp.where(live, vocal, jnp.zeros_like(vocal))
        bodies = bodies.replace(signal=bodies.signal.at[i].set(stored))
        cost = jnp.float32(cfg.signal_cost) * jnp.abs(stored).sum()
        return cells, bodies, cost.astype(jnp.float32)
    signal = logits_i[6]
    cond = alive_i & jnp.bool_(cfg.allow_signal) & (jnp.abs(signal) > 0.2)
    cells = _add_sound(cells, x, y, z, jnp.abs(signal) * jnp.float32(cfg.signal_amp), cond)
    cost = jnp.where(cond, jnp.float32(cfg.signal_cost) * jnp.abs(signal), jnp.float32(0.0))
    bodies = bodies.replace(signal=bodies.signal.at[i].set(jnp.zeros((1,), dtype=jnp.float32)))
    return cells, bodies, cost


def _step_one(idx, carry, cfg):
    """Resolve one body in the drawn order, then charge its step costs."""
    cells, bodies, expected, logits, order, empty_id, chem_arrays = carry
    chem = _ChemView(chem_arrays)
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
    cells, bodies, signal_cost = _apply_signal(cells, bodies, cfg, i, nx, ny, nz, logits_i, alive_i)
    step_cost = jnp.where(alive_i, jnp.float32(cfg.life_cost) + move_cost + action_cost + signal_cost, jnp.float32(0.0))
    energy_now = jnp.where(alive_i, bodies.energy[i] - step_cost, bodies.energy[i])
    grounded_now = jnp.where(alive_i, _grounded_at(bodies, cells, chem, nx, ny, nz, i), bodies.grounded[i])
    bodies = bodies.replace(
        energy=bodies.energy.at[i].set(energy_now),
        grounded=bodies.grounded.at[i].set(grounded_now),
    )
    return cells, bodies, expected.at[i].set(step_cost), logits, order, empty_id, chem_arrays


def apply_actions(cells: Cells, bodies: Bodies, logits: jax.Array, chem: Chemistry, cfg: BodyConfig, key: jax.Array):
    """Resolve all body actions in a drawn order without conflicts; first body to a target wins."""
    count = int(bodies.pos.shape[0])
    bodies = bodies.replace(signal=signal_array(bodies, cfg))
    order = jax.random.permutation(key, count)
    empty_id = jnp.argmax(chem.empty).astype(jnp.int32)
    chem_arrays = tuple(
        getattr(chem, k)
        for k in ("state", "empty", "hardness", "energy", "toxicity", "carryable", "break_into", "mass")
    )
    init = (cells, bodies, jnp.zeros((count,), dtype=jnp.float32), logits, order, empty_id, chem_arrays)
    if count == 1:
        cells, bodies, expected, _, _, _, _ = _step_one(0, init, cfg)
    else:
        body_fn = lambda idx, carry: _step_one(idx, carry, cfg)  # noqa: E731
        cells, bodies, expected, _, _, _, _ = jax.lax.fori_loop(0, count, body_fn, init)
    return cells, bodies, expected
