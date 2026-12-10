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
   draw is below the rule chance, and when the rule needs no
   material or one of the 26 neighbors holds the needed material
   in the snapshot. Writes never feed the neighbor check within
   the same call.

Emit writes run slot by slot in slot order. Within a slot the
direction order is up, down, any, then self. The `any` direction
draws one neighbor per cell and applies the six face neighbors in
the order +x, -x, +y, -y, +z, -z. The first write to a cell wins.
Later writes skip cells that already hold a write from this call.
Up, down, and any write only into a cell that still holds an
empty material (`chem.empty`) in the evolving material array.
Self writes the source cell itself. Every cell changed by an emit
write gets age 0 and burn 0. Targets outside the grid are dropped,
never wrapped:
shifts use padding, not rolls. The block phase does not apply,
because no rule here works inside 2 by 2 by 2 blocks.
"""

import jax
import jax.numpy as jnp

from ..cells import Cells
from ..chemistry import Chemistry
from ..schema import ANY, DOWN, E_MAX, SELF, UP

_AGE_CAP = 255
_OFFSETS_26 = tuple(
    (dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)
)
_FACE_OFFSETS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


def _shift(arr: jax.Array, axis: int, step: int, fill: float) -> jax.Array:
    """Move content along one axis by `step` cells with `fill` at the edge.

    The result at index `i` is the input at index `i - step`, so
    positive steps move content toward higher indices. Vacated and
    out-of-grid positions take `fill`. Nothing wraps around.
    """
    if step == 0:
        return arr
    size = int(arr.shape[axis])
    pad_width = [(0, 0)] * arr.ndim
    slices: list[slice] = [slice(None)] * arr.ndim
    if step > 0:
        pad_width[axis] = (step, 0)
        slices[axis] = slice(0, size)
    else:
        pad_width[axis] = (0, -step)
        slices[axis] = slice(-step, -step + size)
    return jnp.pad(arr, pad_width, constant_values=fill)[tuple(slices)]


def _move(arr: jax.Array, offset: tuple[int, int, int], fill: float) -> jax.Array:
    """Move content by an `(x, y, z)` offset with padding, axis by axis."""
    out = arr
    for axis, step in enumerate(offset):
        out = _shift(out, axis, step, fill)
    return out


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


def _need_ok(snapshot_i: jax.Array, need: jax.Array) -> jax.Array:
    """Return where no need is set or a 26-neighbor holds the needed material."""
    ok = need < 0
    for offset in _OFFSETS_26:
        pull = (-offset[0], -offset[1], -offset[2])
        neighbor = _move(snapshot_i, pull, -1)
        ok = ok | (neighbor == need)
    return ok


def _apply_batch(
    cur_material: jax.Array,
    cur_age: jax.Array,
    cur_burn: jax.Array,
    written: jax.Array,
    eligible: jax.Array,
    product: jax.Array,
    offset: tuple[int, int, int] | None,
    chem: Chemistry,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Write one direction batch into the evolving arrays, first write wins.

    A `None` offset is the self batch. Other offsets push candidates
    into the target frame by padding shifts. Up, down, and any
    batches write only into cells that still hold an empty material
    and hold no earlier write from this call.
    """
    if offset is None:
        can_write = eligible & ~written
        new_product = product
    else:
        eligible_t = _move(eligible, offset, False)
        product_t = _move(jnp.where(eligible, product, -1), offset, -1)
        can_write = eligible_t & ~written & chem.empty[cur_material]
        new_product = product_t
    cur_material = jnp.where(can_write, new_product, cur_material)
    cur_age = jnp.where(can_write, jnp.uint8(0), cur_age)
    cur_burn = jnp.where(can_write, jnp.uint8(0), cur_burn)
    written = written | can_write
    return cur_material, cur_age, cur_burn, written


def life_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int) -> Cells:
    """Return new cells with fresh light, advanced age, and emit writes.

    The key splits into one key per emit slot, and each slot key
    splits into a chance draw and an any-direction choice draw.
    The phase is unused, because no life rule is block based.
    """
    light = _light(cells.material, chem)
    snapshot, age = _age(cells.material, cells.age, chem)
    snapshot_i = snapshot.astype(jnp.int32)
    temp_f = cells.temp.astype(jnp.float32)
    cur_material = snapshot_i
    cur_age = age
    cur_burn = cells.burn
    written = jnp.zeros(snapshot.shape, dtype=bool)
    slot_keys = jax.random.split(key, E_MAX)
    for slot in range(E_MAX):
        chance_key, choice_key = jax.random.split(slot_keys[slot], 2)
        mat_i = snapshot_i
        product = chem.emit_product[mat_i, slot]
        direction = chem.emit_dir[mat_i, slot]
        eligible = (
            (product >= 0)
            & _need_ok(snapshot_i, chem.emit_need[mat_i, slot])
            & (temp_f >= chem.emit_temp_lo[mat_i, slot])
            & (temp_f <= chem.emit_temp_hi[mat_i, slot])
            & (jax.random.uniform(chance_key, snapshot.shape) < chem.emit_chance[mat_i, slot])
        )
        batches: list[tuple[jax.Array, tuple[int, int, int] | None]] = [
            (eligible & (direction == UP), (0, 1, 0)),
            (eligible & (direction == DOWN), (0, -1, 0)),
        ]
        choice = jax.random.randint(choice_key, snapshot.shape, 0, len(_FACE_OFFSETS))
        for index, face in enumerate(_FACE_OFFSETS):
            batches.append((eligible & (direction == ANY) & (choice == index), face))
        batches.append((eligible & (direction == SELF), None))
        for batch_eligible, offset in batches:
            cur_material, cur_age, cur_burn, written = _apply_batch(
                cur_material, cur_age, cur_burn, written, batch_eligible, product, offset, chem
            )
    return cells.replace(material=cur_material.astype(jnp.uint8), age=cur_age, burn=cur_burn, light=light)
