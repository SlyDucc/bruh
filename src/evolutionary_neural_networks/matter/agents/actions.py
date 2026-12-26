"""Conflict-free body actions from 13 logits (ADR 0012, slice 7); layer 5, never names a material.
Logits: 0 turn, 1 forward, 2 side, 3 jump, 4 pitch, 5 yaw, 6 signal, 7..12 interact [none, eat, pick_up, place,
dig, push] (argmax, ties to none). Conflicting bodies resolve in drawn order.
"""

from collections import namedtuple
from functools import cache

import jax
import jax.numpy as jnp

from sim.cells import Cells, FluidCells, effective_density
from sim.chemistry import Chemistry
from sim.schema.base import LIQUID

from ..flow import refresh_flow
from .bodies import Bodies, BodyConfig, is_passable, signal_array
from .grid import _inside, _mat_at, _occupied_by_other
from .interact import _apply_interact
from .signals import _add_sound, _apply_signal

N_ACTIONS = 13
# ADR 0025 allows a move, aim and push per body plus one cell for sound bins.
# See test_opposing_pushes_preserve_sand in test_action_rounds.py.
_CONFLICT_DISTANCE = 7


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


_ChemView = namedtuple(
    "_ChemView", "state empty hardness energy toxicity carryable break_into mass edible dig_steps dig_cost"
)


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


def _move_intent(logits_i: jax.Array, facing_new: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return the dominant horizontal intent `(dx, dz, has_intent)`."""
    forward = logits_i[..., 1]
    side = logits_i[..., 2]
    use_forward = jnp.abs(forward) >= jnp.abs(side)
    has_intent = jnp.maximum(jnp.abs(forward), jnp.abs(side)) > 0.33
    basis_f = _basis_jax("FWD")[facing_new]
    basis_r = _basis_jax("RIGHT")[facing_new]
    basis_x = jnp.where(use_forward, basis_f[..., 0], basis_r[..., 0])
    basis_z = jnp.where(use_forward, basis_f[..., 1], basis_r[..., 1])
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


def _apply_move(
    cells: Cells,
    bodies: Bodies,
    chem: Chemistry,
    cfg: BodyConfig,
    i: jax.Array,
    logits_i: jax.Array,
    alive_i,
    *,
    active=None,
):
    pos_i = bodies.pos[i]
    x, y, z = pos_i[..., 0], pos_i[..., 1], pos_i[..., 2]
    turn_step = jnp.where(logits_i[..., 0] > 0.33, 1, jnp.where(logits_i[..., 0] < -0.33, -1, 0))
    facing_new = (bodies.facing[i] + turn_step) % 4
    grounded_start = _grounded_at(bodies, cells, chem, x, y, z, i)
    dx, dz, has_intent = _move_intent(logits_i, facing_new)
    nx, ny, nz = _candidate(cells, bodies, chem, i, x, y, z, dx, dz, has_intent, logits_i[..., 3], grounded_start)
    turned = (turn_step != 0) & alive_i
    moved = ((nx != x) | (ny != y) | (nz != z)) & alive_i
    new_pos = jnp.where(alive_i[..., None], jnp.stack([nx, ny, nz], axis=-1), pos_i)
    eff_x, eff_y, eff_z = new_pos[..., 0], new_pos[..., 1], new_pos[..., 2]
    bodies = bodies.replace(
        pos=bodies.pos.at[i].set(new_pos),
        facing=bodies.facing.at[i].set(jnp.where(alive_i, facing_new, bodies.facing[i])),
    )
    cells = _add_sound(cells, eff_x, eff_y, eff_z, jnp.float32(cfg.passive_move_sound), moved, active=active)
    move_cost = jnp.where(moved, jnp.float32(cfg.move_cost), jnp.float32(0.0)) + jnp.where(
        turned, jnp.float32(cfg.turn_cost), jnp.float32(0.0)
    )
    return cells, bodies, facing_new, eff_x, eff_y, eff_z, move_cost


def _aim_dir(logits_i: jax.Array, facing_new: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return the aim direction `(ax, ay, az)` from pitch and yaw logits."""
    ay = jnp.where(logits_i[..., 4] > 0.33, 1, jnp.where(logits_i[..., 4] < -0.33, -1, 0)).astype(jnp.int32)
    yaw = logits_i[..., 5]
    forward = _basis_jax("FWD")[facing_new]
    right = _basis_jax("RIGHT")[facing_new]
    straight = (ay != 0) & (jnp.abs(yaw) < 0.25)
    to_right = yaw > 0.33
    to_left = yaw < -0.33
    ax = jnp.where(straight, 0, jnp.where(to_right, right[..., 0], jnp.where(to_left, -right[..., 0], forward[..., 0])))
    az = jnp.where(straight, 0, jnp.where(to_right, right[..., 1], jnp.where(to_left, -right[..., 1], forward[..., 1])))
    return ax.astype(jnp.int32), ay, az.astype(jnp.int32)


def _resolve(i, carry, cfg, *, active=None):
    """Resolve one body when active is None, or use the mask to select bodies for this round."""
    cells, bodies, costs_and_meals, logits, order, empty_id, chem, events = carry
    logits_i = logits[i]
    alive_i = bodies.alive[i]
    if active is not None:
        alive_i = alive_i & active
    cells, bodies, facing_new, nx, ny, nz, move_cost = _apply_move(
        cells, bodies, chem, cfg, i, logits_i, alive_i, active=active
    )
    ax, ay, az = _aim_dir(logits_i, facing_new)
    tx, ty, tz = nx + ax, ny + ay, nz + az
    valid = _inside(tx, ty, tz, cells.material.shape)
    choice = jnp.argmax(logits_i[..., 7:13], axis=-1)
    cells, bodies, action_cost, meal, result = _apply_interact(
        cells, bodies, chem, cfg, i, choice, tx, ty, tz, ax, ay, az, valid, alive_i, empty_id, active=active
    )
    prior_cost = jnp.float32(cfg.life_cost) + move_cost + action_cost
    cells, bodies, step_cost = _apply_signal(
        cells, bodies, cfg, i, nx, ny, nz, logits_i, alive_i, prior_cost=prior_cost, active=active
    )
    step_cost = jnp.where(alive_i, step_cost, jnp.float32(0.0))
    energy_now = jnp.where(alive_i, bodies.energy[i] - step_cost, bodies.energy[i])
    grounded_now = jnp.where(alive_i, _grounded_at(bodies, cells, chem, nx, ny, nz, i), bodies.grounded[i])
    bodies = bodies.replace(
        energy=bodies.energy.at[i].set(energy_now),
        grounded=bodies.grounded.at[i].set(grounded_now),
    )
    if active is not None:
        i = jnp.where(active, i, costs_and_meals.shape[0])
    if events is not None:
        events = tuple(a.at[i].set(v, mode="drop") for a, v in zip(events, result, strict=True))
    costs_and_meals = costs_and_meals.at[i].set(jnp.stack((step_cost, meal), axis=-1), mode="drop")
    return cells, bodies, costs_and_meals, logits, order, empty_id, chem, events


def _earlier_conflicts(positions, order):
    """Mark earlier neighbors in the drawn order using the starting floor positions."""
    pos = positions[:, ::2]
    indices = jnp.arange(order.size)
    rank = jnp.empty_like(order).at[order].set(indices)
    close = jnp.all(jnp.abs(pos[:, None] - pos[None, :]) <= _CONFLICT_DISTANCE, axis=-1)
    return close & (rank[:, None] > rank[None, :])


def _rounds(init, cfg):
    """Wait for all earlier conflicts, including chains through other bodies (ADR 0025)."""
    order = init[4]
    indices = jnp.arange(order.size)
    earlier = _earlier_conflicts(init[1].pos, order)

    def advance(state):
        pending, carry = state
        ready = pending & ~jnp.any(earlier & pending[None, :], axis=1)
        return pending & ~ready, _resolve(indices, carry, cfg, active=ready)

    pending = jnp.ones_like(order, dtype=jnp.bool_)
    return jax.lax.while_loop(lambda state: jnp.any(state[0]), advance, (pending, init))[1]


def apply_actions(
    cells: Cells,
    bodies: Bodies,
    logits: jax.Array,
    chem: Chemistry,
    cfg: BodyConfig,
    key: jax.Array,
    *,
    record_events=False,
):
    """Resolve actions sequentially or in parallel rounds, preserving drawn order for conflicting bodies."""
    resolved, _ = apply_actions_with_food(cells, bodies, logits, chem, cfg, key, record_events=record_events)
    return resolved


def apply_actions_with_food(cells, bodies, logits, chem, cfg, key, *, record_events=False):
    """Return the action results and gross safe meal energy before costs or clipping."""
    count = int(bodies.pos.shape[0])
    expected_shape = (count, n_actions_for(cfg))
    if logits.shape != expected_shape or logits.dtype != jnp.float32:
        raise ValueError(f"expected logits {expected_shape} float32, got {logits.shape} {logits.dtype}")
    bodies = bodies.replace(signal=signal_array(bodies, cfg))
    order = jax.random.permutation(key, count)
    empty_id = jnp.argmax(chem.empty).astype(jnp.int32)
    chem_arrays = _ChemView(*(getattr(chem, name) for name in _ChemView._fields))
    if cells.dig_progress is None:
        cells = cells.replace(dig_progress=jnp.zeros_like(cells.material))
    events = None
    if record_events:
        types = (jnp.bool_, jnp.bool_, jnp.int32, jnp.int32, jnp.int32, cells.material.dtype, cells.material.dtype)
        events = tuple(jnp.zeros(count, dtype) for dtype in types)
    init = (cells, bodies, jnp.zeros((count, 2), dtype=jnp.float32), logits, order, empty_id, chem_arrays, events)
    if count == 1:
        result = _resolve(order[0], init, cfg)
    elif cfg.parallel_actions:
        result = _rounds(init, cfg)
    else:
        body_fn = lambda idx, carry: _resolve(order[idx], carry, cfg)  # noqa: E731
        result = jax.lax.fori_loop(0, count, body_fn, init)
    cells, bodies, costs_and_meals, _, _, _, _, events = result
    if isinstance(cells, FluidCells):
        previous = init[0]
        changed = cells.material != previous.material
        # Consecutive pushes can replace air with warmer air without closing any faces.
        before = effective_density(chem, previous.material, previous.temp)
        after = effective_density(chem, cells.material, cells.temp)
        reload = changed | (before.view(jnp.uint32) != after.view(jnp.uint32))
        cells = refresh_flow(cells, chem, changed, reload=reload)
    resolved = (cells, bodies, costs_and_meals[:, 0])
    if record_events:
        resolved = (*resolved, events)
    return resolved, costs_and_meals[:, 1]
