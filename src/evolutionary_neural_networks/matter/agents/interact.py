"""Interact sub-actions for one body: eat, pick up, place, dig, and push on the aimed cell (ADR 0012, slice 7).

The choice index is the argmax over logits 7..12 [none, eat, pick_up, place, dig, push]. This module never
names a material.
"""

import jax
import jax.numpy as jnp

from .grid import _clip3, _inside, _occupied_by_other
from .signals import _add_sound

_CHOICE_EAT = 1
_CHOICE_PICK_UP = 2
_CHOICE_PLACE = 3
_CHOICE_DIG = 4
_CHOICE_PUSH = 5


def _first_empty(has_row) -> tuple[jax.Array, jax.Array]:
    """Return `(has_space, first empty slot)` for one inventory row."""
    return jnp.any(~has_row, axis=-1), jnp.argmax(~has_row, axis=-1)


def _last_filled(has_row) -> tuple[jax.Array, jax.Array]:
    """Return `(has_any, top filled slot)` for one inventory row."""
    return jnp.any(has_row, axis=-1), (has_row.shape[-1] - 1) - jnp.argmax(has_row[..., ::-1], axis=-1)


def _interact_eat(alive_i, valid, is_empty, chem, cfg, bodies, i, choice, tmat, target_free, has_any, slot_last):
    """Return `(eat_active, gain, tox, eat_clear, eat_inv)` for the eat choice."""
    inv_mat = bodies.inv_mat[i, slot_last]
    edible = chem.edible[tmat] & (chem.hardness[tmat] <= cfg.eat_max_hardness)
    can_cell = alive_i & valid & ~is_empty & edible & target_free
    eat_inv = alive_i & ~can_cell & ((~valid) | is_empty) & has_any & chem.edible[inv_mat]
    eat_active = (choice == _CHOICE_EAT) & (can_cell | eat_inv)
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


def _interact_scatter(cells, cfg, tx, ty, tz, dig_cond, tvals, bvals, *, active=None):
    """Scatter target and beyond-cell fields, then add the dig sound.

    Each field takes one scatter for both cells, because two chained scatters make the compiler copy the
    full grid for each body. When clipping maps both cells to one site, both updates carry the beyond value,
    which is the value the later of two scatters left (`tests/python/matter/agents/test_interact_scatter.py`).
    """
    tcx, tcy, tcz = tvals[:3]
    bcx, bcy, bcz = bvals[:3]
    same = (tcx == bcx) & (tcy == bcy) & (tcz == bcz)
    if active is not None:
        tcx = jnp.where(active & ~same, tcx, cells.material.shape[0])
        bcx = jnp.where(active, bcx, cells.material.shape[0])
    site = jnp.stack([tcx, bcx]), jnp.stack([tcy, bcy]), jnp.stack([tcz, bcz])
    names = ("material", "temp", "burn", "age", "charge", "moisture")
    pairs = {
        name: jnp.stack([jnp.where(same, beyond, target), beyond])
        for name, target, beyond in zip(names, tvals[3:], bvals[3:], strict=True)
        if getattr(cells, name) is not None
    }
    cells = cells.replace(
        **{name: getattr(cells, name).at[site].set(pair, mode="drop") for name, pair in pairs.items()}
    )
    return _add_sound(cells, tx, ty, tz, jnp.float32(cfg.passive_dig_sound), dig_cond, active=active)


def _interact_finish(bodies, cfg, i, conds, gain, tox, tmat, ttemp, tage, tburn, tmoist, slot_first, slot_last):
    """Apply energy, health, and inventory outcomes; return `(bodies, action_cost)`."""
    pickup_cond, place_cond, dig_cost, eat_cost, push_cond, eat_active, eat_inv = conds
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
    if bodies.inv_moisture is not None:
        kept = jnp.where(pickup_cond, tmoist, bodies.inv_moisture[i, slot_first])
        bodies = bodies.replace(inv_moisture=bodies.inv_moisture.at[i, slot_first].set(kept))
    push_cost = jnp.where(push_cond, jnp.float32(cfg.action_cost), jnp.float32(0.0))
    return bodies, dig_cost + eat_cost + push_cost


def _apply_interact(
    cells, bodies, chem, cfg, i, choice, tx, ty, tz, ax, ay, az, valid, alive_i, empty_id, *, active=None
):
    """Resolve one body or a round with one scatter per field."""
    empty_u8 = empty_id.astype(jnp.uint8)
    tcx, tcy, tcz = _clip3(cells, tx, ty, tz)
    bx, by, bz = tx + ax, ty + ay, tz + az
    bcx, bcy, bcz = _clip3(cells, bx, by, bz)
    # One gather for both cells: separate gathers also make a single world copy the grid for each body.
    both = jnp.stack([tcx, bcx]), jnp.stack([tcy, bcy]), jnp.stack([tcz, bcz])
    (tmat, bmat), (ttemp, btemp), (tage, bage), (tburn, bburn), (tcharge, bcharge) = (
        getattr(cells, name)[both] for name in ("material", "temp", "age", "burn", "charge")
    )
    # Worlds built by hand can leave moisture out.
    tmoist, bmoist = jnp.zeros((2,), jnp.uint8) if cells.moisture is None else cells.moisture[both]
    is_empty = chem.empty[tmat]
    choice = jnp.asarray(choice)
    has_any, slot_last = _last_filled(bodies.inv_has[i])
    has_space, slot_first = _first_empty(bodies.inv_has[i])
    target_free = ~_occupied_by_other(bodies, tx, ty, tz, i)
    eat_active, gain, tox, eat_clear, eat_inv = _interact_eat(
        alive_i, valid, is_empty, chem, cfg, bodies, i, choice, tmat, target_free, has_any, slot_last
    )
    pickup_cond = _interact_pick_up(alive_i, valid, choice, has_space, is_empty, chem, tmat, target_free)
    place_cond = _interact_place(alive_i, valid, choice, has_any, cfg, is_empty, target_free)
    digging, broken = _interact_dig(alive_i, valid, choice, is_empty, chem, cfg, tmat, target_free, empty_id)
    push_cond = _interact_push(
        alive_i, valid, choice, cells, chem, cfg, bodies, i, bx, by, bz, bmat, is_empty, tmat, target_free
    )
    site = tcx, tcy, tcz
    work = cells.dig_progress[site] + digging.astype(jnp.uint8)
    dig_cond = digging & (work >= chem.dig_steps[tmat])
    dig_cost = jnp.where(digging, chem.dig_cost[tmat], 0.0)
    eat_cost = jnp.where(alive_i & (choice == _CHOICE_EAT), jnp.float32(cfg.eat_cost), jnp.float32(0.0))
    zeroed = dig_cond | eat_clear | pickup_cond | push_cond
    work = jnp.where(zeroed | place_cond, jnp.uint8(0), work)
    if active is not None:
        site = jnp.where(active, tcx, cells.material.shape[0]), tcy, tcz
    cells = cells.replace(dig_progress=cells.dig_progress.at[site].set(work, mode="drop"))
    new_tmat = jnp.where(eat_clear | pickup_cond | push_cond, empty_u8, tmat)
    new_tmat = jnp.where(place_cond, bodies.inv_mat[i, slot_last], new_tmat)
    new_tmat = jnp.where(dig_cond, broken.astype(jnp.uint8), new_tmat)
    new_tage = jnp.where(place_cond, bodies.inv_age[i, slot_last], jnp.where(zeroed, jnp.uint8(0), tage))
    new_tburn = jnp.where(place_cond, bodies.inv_burn[i, slot_last], jnp.where(zeroed, jnp.uint8(0), tburn))
    new_ttemp = jnp.where(place_cond, bodies.inv_temp[i, slot_last], ttemp)
    new_bmat = jnp.where(push_cond, tmat, bmat)
    new_btemp = jnp.where(push_cond, ttemp, btemp)
    new_tcharge = jnp.where(zeroed | place_cond, jnp.zeros((), dtype=cells.charge.dtype), tcharge)
    new_bcharge = jnp.where(push_cond, tcharge, bcharge)
    # Bodies built by hand can leave the carried moisture out.
    carried_moist = jnp.uint8(0) if bodies.inv_moisture is None else bodies.inv_moisture[i, slot_last]
    new_tmoist = jnp.where(place_cond, carried_moist, jnp.where(zeroed, jnp.uint8(0), tmoist))
    new_bmoist = jnp.where(push_cond, tmoist, bmoist)
    new_bburn = jnp.where(push_cond, tburn, bburn)
    new_bage = jnp.where(push_cond, tage, bage)
    tvals = (tcx, tcy, tcz, new_tmat, new_ttemp, new_tburn, new_tage, new_tcharge, new_tmoist)
    bvals = (bcx, bcy, bcz, new_bmat, new_btemp, new_bburn, new_bage, new_bcharge, new_bmoist)
    cells = _interact_scatter(cells, cfg, tx, ty, tz, digging, tvals, bvals, active=active)
    conds = (pickup_cond, place_cond, dig_cost, eat_cost, push_cond, eat_active, eat_inv)
    bodies, cost = _interact_finish(
        bodies, cfg, i, conds, gain, tox, tmat, ttemp, tage, tburn, tmoist, slot_first, slot_last
    )
    # Preserve actual success and material at resolution time, before the physics passes.
    return cells, bodies, cost, (dig_cond, place_cond, tcx, tcy, tcz, tmat, new_tmat)
