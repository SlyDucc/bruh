"""Emit rules: growth, seeds, and spread into empty neighbor cells (ADR 0012, section 3).

A rule with `need_below` also needs that material in the cell directly below (`-y`) in the snapshot. Writes run slot
by slot. Within a slot the direction order is up, down, any, then self. `any` draws one face neighbor per cell,
applied in the order +x, -x, +y, -y, +z, -z. A changed cell gets age 0 and burn 0. Targets outside the grid are
dropped, never wrapped. The block phase does not apply.
"""

import jax
import jax.numpy as jnp

from ...cells import Cells
from ...chemistry import Chemistry
from ...draws import randint, uniform
from ...schema.base import ANY, DOWN, E_MAX, SELF, UP
from .plan import SlotPlan, emit_plan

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


def _below_moisture(moisture: jax.Array | None, material: jax.Array, chem: Chemistry) -> jax.Array:
    """Return normalized `[0, 1]` moisture (clamped to material capacity) of the `-y` cell directly below."""
    if moisture is None:
        return jnp.zeros(material.shape, dtype=jnp.float32)
    effective = jnp.minimum(
        moisture.astype(jnp.float32) * jnp.float32(1.0 / 255.0), chem.water_capacity[material].astype(jnp.float32)
    )
    padded = jnp.pad(effective, ((0, 0), (1, 0), (0, 0)), constant_values=0.0)
    return padded[:, :-1, :]


def _encode_slot_dirs(
    eligible: jax.Array, direction: jax.Array, dirs: frozenset[int], choice_key: jax.Array
) -> jax.Array:
    """Encode eligible source cells into per-batch int8 codes."""
    code = jnp.full(eligible.shape, -1, dtype=jnp.int8)
    if UP in dirs:
        code = jnp.where(eligible & (direction == UP), jnp.int8(0), code)
    if DOWN in dirs:
        code = jnp.where(eligible & (direction == DOWN), jnp.int8(1), code)
    if ANY in dirs:
        choice = randint(choice_key, eligible.shape, 0, len(_FACE_OFFSETS))
        code = jnp.where(eligible & (direction == ANY), (choice + 2).astype(jnp.int8), code)
    if SELF in dirs:
        code = jnp.where(eligible & (direction == SELF), jnp.int8(8), code)
    return code


def _slot_codes(
    chem: Chemistry,
    plan: SlotPlan,
    slot_key: jax.Array,
    snapshot_i: jax.Array,
    padded_snap: jax.Array,
    temp_f: jax.Array,
    light_f: jax.Array,
    below_moist_f: jax.Array,
):
    """Return `(product, code)` per source cell for one slot.

    The slot key always splits into the chance key and the choice
    key, so a skipped need scan or choice draw never moves a stream.
    """
    slot = plan.slot
    chance_key, choice_key = jax.random.split(slot_key, 2)
    product = chem.emit_product[snapshot_i, slot]
    direction = chem.emit_dir[snapshot_i, slot]
    eligible = product >= 0
    if plan.has_need:
        eligible = eligible & _need_ok(padded_snap, chem.emit_need[snapshot_i, slot], snapshot_i.shape)
    if plan.has_need_below:
        below_need = chem.emit_need_below[snapshot_i, slot]
        sx, sy, sz = snapshot_i.shape
        below = padded_snap[1 : 1 + sx, 0:sy, 1 : 1 + sz]
        eligible = eligible & ((below_need < 0) | (below == below_need))
    if plan.has_min_light:
        eligible = eligible & (light_f >= chem.emit_min_light[snapshot_i, slot])
    if plan.has_need_moisture_below:
        eligible = eligible & (below_moist_f >= chem.emit_need_moisture_below[snapshot_i, slot])
    eligible = (
        eligible
        & (temp_f >= chem.emit_temp_lo[snapshot_i, slot])
        & (temp_f <= chem.emit_temp_hi[snapshot_i, slot])
        & (uniform(chance_key, snapshot_i.shape) < chem.emit_chance[snapshot_i, slot])
    )
    return product, _encode_slot_dirs(eligible, direction, plan.dirs, choice_key)


def _slot_writes(product, code, can_empty, unwritten, cur_material, dirs: frozenset[int], track_source: bool = False):
    """Return `(slot_prod, slot_taken, source_fired)` after the pull and self batches of one slot."""
    sx, sy, sz = code.shape
    slot_prod = cur_material
    slot_taken = jnp.zeros(code.shape, dtype=bool)
    source_fired = jnp.zeros(code.shape, dtype=bool)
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
        if track_source:
            pad_hit = jnp.pad(hit, 1, constant_values=False)
            source_fired = source_fired | pad_hit[1 + ox : 1 + ox + sx, 1 + oy : 1 + oy + sy, 1 + oz : 1 + oz + sz]
    if SELF in dirs:
        self_hit = (code == 8) & unwritten & ~slot_taken
        slot_prod = jnp.where(self_hit, product, slot_prod)
        slot_taken = slot_taken | self_hit
        if track_source:
            source_fired = source_fired | self_hit
    return slot_prod, slot_taken, source_fired


def _consume_below_moisture(
    moisture: jax.Array | None, source_fired: jax.Array, consume_frac: jax.Array
) -> jax.Array | None:
    """Subtract `consume_frac` from the `-y` cell directly below each emitting source cell."""
    if moisture is None:
        return None
    drain_src = jnp.where(source_fired, jnp.rint(consume_frac * 255.0).astype(jnp.int32), jnp.int32(0))
    # Source at (x, y, z) drains moisture from target at (x, y - 1, z).
    drain_below = jnp.pad(drain_src[:, 1:, :], ((0, 0), (0, 1), (0, 0)), constant_values=0)
    return jnp.maximum(moisture.astype(jnp.int32) - drain_below, 0).astype(jnp.uint8)


def apply_emits(cells: Cells, chem: Chemistry, key: jax.Array, snapshot, age, light):
    """Run the emit slots that can write, in slot order; return `(material, age, burn, moisture)`.

    Slots, direction batches, and need scans that cannot write for
    the tables of this call are skipped (`emit_plan`). Every slot
    keeps its own key from the one `E_MAX` split.
    """
    snapshot_i = snapshot.astype(jnp.int32)
    padded_snap = jnp.pad(snapshot_i, 1, constant_values=-1)
    temp_f = cells.temp.astype(jnp.float32)
    light_f = light.astype(jnp.float32)
    below_moist_f = _below_moisture(cells.moisture, snapshot_i, chem)
    cur_material = snapshot_i
    cur_age = age
    cur_burn = cells.burn
    cur_moisture = cells.moisture
    written = jnp.zeros(snapshot.shape, dtype=bool)
    slot_keys = jax.random.split(key, E_MAX)
    for plan in emit_plan(chem):
        product, code = _slot_codes(
            chem, plan, slot_keys[plan.slot], snapshot_i, padded_snap, temp_f, light_f, below_moist_f
        )
        can_empty = ~written & chem.empty[cur_material]
        slot_prod, slot_taken, source_fired = _slot_writes(
            product,
            code,
            can_empty,
            ~written,
            cur_material,
            plan.dirs,
            track_source=plan.has_consume_moisture_below,
        )
        cur_material = jnp.where(slot_taken, slot_prod, cur_material)
        cur_age = jnp.where(slot_taken, jnp.uint8(0), cur_age)
        cur_burn = jnp.where(slot_taken, jnp.uint8(0), cur_burn)
        if plan.has_consume_moisture_below:
            cur_moisture = _consume_below_moisture(
                cur_moisture, source_fired, chem.emit_consume_moisture_below[snapshot_i, plan.slot]
            )
        written = written | slot_taken
    return cur_material, cur_age, cur_burn, cur_moisture
