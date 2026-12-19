"""Life pass: light, age, and emit rules (ADR 0012, sections 2, 3, and 5).

This module is layer 3. It imports layers 1 and 2 only, and never
another pass. It never names a material. Every rule reads only the
chemistry tables (`transparency`, `empty`, `max_age`, `age_into`, and
the `emit_*` tables) and the cell fields. Empty target cells are
those whose material the compiler marks in `chem.empty`.

One call runs three stages in a fixed order:

1. Light is recomputed from the input materials. Sky light enters
   at the top interior row, which has light 1.0. For each row below
   it, `light[y]` is `light[y + 1]` times the catalog
   `transparency` of the material at row `y + 1`. The top shell row
   also stores 1.0, and its own transparency never enters the
   product, so a solid shell does not darken the row below it. A
   clear air column therefore has light 1.0 in every interior row,
   a solid layer gives 0.0 below it, and each water layer
   multiplies the light below it by 0.8.
2. Age advances by one for every cell, capped at 255. A cell whose
   material has `max_age > 0`, whose new age reaches `max_age`, and
   whose `age_into` is set becomes `age_into` with age 0.
3. Emit rules run on the post-age materials as a snapshot. A rule
   fires when the cell temp is inside the rule range, when a seeded
   draw is below the rule chance, when the rule needs no material or
   one of the 26 neighbors holds the needed material in the snapshot,
   and when `need_below` is unset or the cell directly below (`-y`)
   holds that material in the snapshot. Writes never feed the neighbor
   check within the same call.

Emit writes run slot by slot in slot order. Within a slot the
direction order is up, down, any, then self. The `any` direction
draws one neighbor per cell and applies the six face neighbors in
the order +x, -x, +y, -y, +z, -z. The first write to a cell wins.
Later writes skip cells that already hold a write from this call.
Up, down, and any write only into a cell that still holds an
empty material (`chem.empty`) in the evolving material array.
Self writes the source cell itself. Every cell changed by an emit
write gets age 0 and burn 0. Targets outside the grid are dropped,
never wrapped: the snapshot and the per-slot codes are padded once,
and each target pulls from its padded source slice. The block
phase does not apply, because no rule here works inside
2 by 2 by 2 blocks.

Slots, direction batches, and need scans that the emit tables of
the call rule out are skipped (`_emit_plan`). The skipped work
cannot write, and every slot keeps its own key, so the result is
the same as running every slot.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..cells import Cells
from ..chemistry import Chemistry
from ..schema.base import ANY, DOWN, E_MAX, SELF, UP

_AGE_CAP = 255
_OFFSETS_26 = tuple(
    (dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)
)
_FACE_OFFSETS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
# Batch priority within one slot: (source code, emit offset). Codes 0
# and 1 are the up and down batches. Codes 2 to 7 are the six any
# batches in face order. The self batch has no offset and runs last.
_PULL_SPECS = (
    (0, (0, 1, 0)),
    (1, (0, -1, 0)),
    (2, (1, 0, 0)),
    (3, (-1, 0, 0)),
    (4, (0, 1, 0)),
    (5, (0, -1, 0)),
    (6, (0, 0, 1)),
    (7, (0, 0, -1)),
)
_CODE_DIR = (UP, DOWN) + (ANY,) * len(_FACE_OFFSETS)
_ALL_DIRS = frozenset((UP, DOWN, ANY, SELF))


def _light(material: jax.Array, chem: Chemistry) -> jax.Array:
    """Return light per cell, with sky entering at the top interior row.

    The top shell row and the top interior row both have light 1.0.
    Each row below multiplies the light of the row above by the
    transparency of that row above. The product runs over interior
    rows only, as a reversed cumulative product with transparency
    shifted by one row, so the top shell transparency never applies.
    """
    transparency = chem.transparency[material].astype(jnp.float32)
    y_size = int(material.shape[1])
    ones = jnp.ones((int(material.shape[0]), 1, int(material.shape[2])), dtype=jnp.float32)
    if y_size <= 2:
        return jnp.broadcast_to(ones, material.shape).astype(jnp.bfloat16)
    interior = transparency[:, 1:-1, :]
    # cum[i] is the product of interior transparencies from row i to the top.
    cum = jnp.cumprod(interior[:, ::-1, :], axis=1)[:, ::-1, :]
    # Interior light shifts cum by one row: the top interior row gets 1.0.
    light_interior = jnp.concatenate([cum[:, 1:, :], ones], axis=1)
    # The bottom shell row multiplies the bottom interior row by its transparency.
    light_bottom = cum[:, :1, :]
    light = jnp.concatenate([light_bottom, light_interior, ones], axis=1)
    return light.astype(jnp.bfloat16)


def _age(material: jax.Array, age: jax.Array, chem: Chemistry) -> tuple[jax.Array, jax.Array]:
    """Advance age by one (cap 255) and apply `age_into` at `max_age`."""
    new_age = jnp.minimum(age.astype(jnp.int32) + 1, _AGE_CAP)
    max_age = chem.max_age[material]
    age_into = chem.age_into[material]
    transform = (max_age > 0) & (new_age >= max_age) & (age_into >= 0)
    new_material = jnp.where(transform, age_into, material.astype(jnp.int32)).astype(jnp.uint8)
    new_age_u8 = jnp.where(transform, 0, new_age).astype(jnp.uint8)
    return new_material, new_age_u8


def _need_ok(padded_snap: jax.Array, need: jax.Array, shape: tuple[int, int, int]) -> jax.Array:
    """Return where no need is set or a 26-neighbor holds the needed material.

    `padded_snap` is the snapshot padded by one cell of -1 on every
    side, so the neighbor at offset `(dx, dy, dz)` is one slice of
    the padded array. Out-of-grid neighbors read -1 and never match
    a needed material id.
    """
    sx, sy, sz = shape
    ok = need < 0
    for dx, dy, dz in _OFFSETS_26:
        neighbor = padded_snap[1 + dx : 1 + dx + sx, 1 + dy : 1 + dy + sy, 1 + dz : 1 + dz + sz]
        ok = ok | (neighbor == need)
    return ok


def life_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int) -> Cells:
    """Return new cells with fresh light, advanced age, and emit writes.

    The key splits into one key per emit slot, and each slot key
    splits into a chance draw and an any-direction choice draw.
    The phase is unused, because no life rule is block based.

    Each slot first encodes every source cell with one int8 code
    for the batch it belongs to (0 up, 1 down, 2 to 7 any in face
    order, 8 self, -1 ineligible). The codes and products are
    padded once per slot. Each target then pulls the source one
    step against the emit offset, so a source emitting to
    `p + offset` lands at `p + offset`. Batches run in code order
    and the first hit per cell wins, which matches applying one
    write batch at a time in the same order.
    """
    light = _light(cells.material, chem)
    snapshot, age = _age(cells.material, cells.age, chem)
    cur_material, cur_age, cur_burn = _apply_emits(cells, chem, key, snapshot, age)
    return cells.replace(material=cur_material.astype(jnp.uint8), age=cur_age, burn=cur_burn, light=light)


class _SlotPlan(NamedTuple):
    """The work one emit slot can need: index, directions, neighbor need, and below need."""

    slot: int
    dirs: frozenset[int]
    has_need: bool
    has_need_below: bool


def _full_plan() -> tuple[_SlotPlan, ...]:
    """Return the plan that runs every slot, every direction, and all need checks."""
    return tuple(_SlotPlan(slot, _ALL_DIRS, True, True) for slot in range(E_MAX))


def _emit_plan(chem: Chemistry) -> tuple[_SlotPlan, ...]:
    """Return one `_SlotPlan` for each slot that can write.

    A row can fire only when its product is set and its chance is
    above 0, because the chance draw lies in [0, 1) and the compare
    is strict. Directions and needs are read from those rows only.
    The plan is read from the tables of this call, so a `chem.replace`
    variant gets its own plan. Traced tables give the full plan.
    `tests/python/matter/passes/test_life_emit_plan.py` compares the
    two plans bit for bit.
    """
    tables = (chem.emit_product, chem.emit_dir, chem.emit_chance, chem.emit_need, chem.emit_need_below)
    if any(isinstance(table, jax.core.Tracer) for table in tables):
        return _full_plan()
    product, direction, chance, need, need_below = jax.device_get(tables)
    live = (product >= 0) & (chance > 0)
    return tuple(
        _SlotPlan(
            slot,
            frozenset(direction[live[:, slot], slot].tolist()),
            bool((need[live[:, slot], slot] >= 0).any()),
            bool((need_below[live[:, slot], slot] >= 0).any()),
        )
        for slot in range(E_MAX)
        if live[:, slot].any()
    )


def _slot_codes(
    chem: Chemistry,
    plan: _SlotPlan,
    slot_key: jax.Array,
    snapshot_i: jax.Array,
    padded_snap: jax.Array,
    temp_f: jax.Array,
):
    """Return `(product, code)` per source cell for one slot.

    The slot key always splits into the chance key and the choice
    key, so a skipped need scan or choice draw never moves a stream.
    """
    slot, dirs, has_need, has_need_below = plan
    chance_key, choice_key = jax.random.split(slot_key, 2)
    product = chem.emit_product[snapshot_i, slot]
    direction = chem.emit_dir[snapshot_i, slot]
    eligible = product >= 0
    if has_need:
        eligible = eligible & _need_ok(padded_snap, chem.emit_need[snapshot_i, slot], snapshot_i.shape)
    if has_need_below:
        below_need = chem.emit_need_below[snapshot_i, slot]
        sx, sy, sz = snapshot_i.shape
        below = padded_snap[1 : 1 + sx, 0:sy, 1 : 1 + sz]
        eligible = eligible & ((below_need < 0) | (below == below_need))
    eligible = (
        eligible
        & (temp_f >= chem.emit_temp_lo[snapshot_i, slot])
        & (temp_f <= chem.emit_temp_hi[snapshot_i, slot])
        & (jax.random.uniform(chance_key, snapshot_i.shape) < chem.emit_chance[snapshot_i, slot])
    )
    code = jnp.full(snapshot_i.shape, -1, dtype=jnp.int8)
    if UP in dirs:
        code = jnp.where(eligible & (direction == UP), jnp.int8(0), code)
    if DOWN in dirs:
        code = jnp.where(eligible & (direction == DOWN), jnp.int8(1), code)
    if ANY in dirs:
        choice = jax.random.randint(choice_key, snapshot_i.shape, 0, len(_FACE_OFFSETS))
        code = jnp.where(eligible & (direction == ANY), (choice + 2).astype(jnp.int8), code)
    if SELF in dirs:
        code = jnp.where(eligible & (direction == SELF), jnp.int8(8), code)
    return product, code


def _slot_writes(product, code, can_empty, unwritten, cur_material, dirs: frozenset[int]):
    """Return `(slot_prod, slot_taken)` after the pull batches and the self batch of one slot."""
    sx, sy, sz = code.shape
    slot_prod = cur_material
    slot_taken = jnp.zeros(code.shape, dtype=bool)
    specs = [spec for spec in _PULL_SPECS if _CODE_DIR[spec[0]] in dirs]
    if specs:
        pad_code = jnp.pad(code, 1, constant_values=jnp.int8(-1))
        pad_prod = jnp.pad(product, 1, constant_values=-1)
    for want_code, (ox, oy, oz) in specs:
        src_code = pad_code[1 - ox : 1 - ox + sx, 1 - oy : 1 - oy + sy, 1 - oz : 1 - oz + sz]
        src_prod = pad_prod[1 - ox : 1 - ox + sx, 1 - oy : 1 - oy + sy, 1 - oz : 1 - oz + sz]
        hit = (src_code == want_code) & can_empty & ~slot_taken
        slot_prod = jnp.where(hit, src_prod, slot_prod)
        slot_taken = slot_taken | hit
    if SELF in dirs:
        self_hit = (code == 8) & unwritten & ~slot_taken
        slot_prod = jnp.where(self_hit, product, slot_prod)
        slot_taken = slot_taken | self_hit
    return slot_prod, slot_taken


def _apply_emits(cells: Cells, chem: Chemistry, key: jax.Array, snapshot, age):
    """Run the emit slots that can write, in slot order; return `(material, age, burn)`.

    Slots, direction batches, and need scans that cannot write for
    the tables of this call are skipped (`_emit_plan`). Every slot
    keeps its own key from the one `E_MAX` split.
    """
    snapshot_i = snapshot.astype(jnp.int32)
    padded_snap = jnp.pad(snapshot_i, 1, constant_values=-1)
    temp_f = cells.temp.astype(jnp.float32)
    cur_material = snapshot_i
    cur_age = age
    cur_burn = cells.burn
    written = jnp.zeros(snapshot.shape, dtype=bool)
    slot_keys = jax.random.split(key, E_MAX)
    for plan in _emit_plan(chem):
        product, code = _slot_codes(chem, plan, slot_keys[plan.slot], snapshot_i, padded_snap, temp_f)
        can_empty = ~written & chem.empty[cur_material]
        slot_prod, slot_taken = _slot_writes(product, code, can_empty, ~written, cur_material, plan.dirs)
        cur_material = jnp.where(slot_taken, slot_prod, cur_material)
        cur_age = jnp.where(slot_taken, jnp.uint8(0), cur_age)
        cur_burn = jnp.where(slot_taken, jnp.uint8(0), cur_burn)
        written = written | slot_taken
    return cur_material, cur_age, cur_burn
