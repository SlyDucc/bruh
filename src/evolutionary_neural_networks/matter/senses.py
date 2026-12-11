"""Compact facing patch encoder for bodies (ADR 0012, slice 7).

This module is layer 5. It imports layers 1 to 4 and `bodies` and
`actions` from its own layer, and it never names a material. One
normalized property grid is built per step. Each living body then
reads one forward-shifted 9 by 9 by 9 patch from a once-padded grid.
The patch rotates into the facing frame, so axis 0 is forward, axis
1 is up, and axis 2 is right. The body cell sits at patch index
(2, 4, 4), because the slice center shifts two cells forward. The
output holds 27 near cells at full detail and 27 far cells pooled
by 3 by 3 by 3 means, plus a 16-value scalar vector. Dead bodies
read all zeros. `world.py` wraps the arrays into a brain view.
"""

import jax
import jax.numpy as jnp

from .actions import FWD
from .bodies import Bodies, BodyConfig, occupancy_mask
from .cells import Cells
from .chemistry import Chemistry

SPATIAL_CELLS = 54
SPATIAL_CHANNELS = 10
SCALAR_INPUTS = 16
PATCH_SIZE = 9
HALO = 6
PAD_C = HALO // 2 + 1  # coarse pad; keeps every patch gather index in bounds


def build_property_grid(cells: Cells, bodies: Bodies, chem: Chemistry) -> jax.Array:
    """Build the normalized `(X, Y, Z, 10)` grid with one constant pad.

    Channels are color, state, log density, temperature, light,
    odor, sound, and body presence. The coarse odor and sound fields
    repeat each value into its 2 by 2 by 2 block. The pad adds
    `HALO` zero cells on every spatial face, so each interior patch
    slice stays in bounds with no clamp artifact.
    """
    mat = cells.material
    color = chem.color[mat].astype(jnp.float32) * jnp.float32(1.0 / 255.0)
    state = (chem.state[mat].astype(jnp.float32) * jnp.float32(1.0 / 3.0))[..., None]
    density = (jnp.log1p(jnp.maximum(chem.density[mat], 0.0)) * jnp.float32(0.1))[..., None]
    temp = jnp.tanh((cells.temp.astype(jnp.float32) - 20.0) * jnp.float32(0.01))[..., None]
    light = cells.light.astype(jnp.float32)[..., None]
    odor_up = jnp.repeat(jnp.repeat(jnp.repeat(cells.odor.astype(jnp.float32), 2, 0), 2, 1), 2, 2)
    sound_up = jnp.repeat(jnp.repeat(jnp.repeat(cells.sound.astype(jnp.float32), 2, 0), 2, 1), 2, 2)
    odor = jnp.tanh(odor_up)[..., None]
    sound = jnp.tanh(sound_up)[..., None]
    present = occupancy_mask(bodies, cells.material.shape).astype(jnp.float32)[..., None]
    grid = jnp.concatenate([color, state, density, temp, light, odor, sound, present], axis=-1)
    return jnp.pad(grid, ((HALO, HALO), (HALO, HALO), (HALO, HALO), (0, 0)), mode="constant", constant_values=0.0)


def _rotate_patch(patch: jax.Array, facing: jax.Array) -> jax.Array:
    """Rotate one world-axis patch into the facing frame.

    Facing 0 keeps the patch. Facing 1 transposes x and z, then
    reverses the new right axis. Facing 2 reverses forward and
    right. Facing 3 transposes x and z, then reverses the new
    forward axis. Nested `where` picks one orientation. The own
    body cell at (2, 4, 4) then clears its presence channel, so
    presence marks other bodies only.
    """
    rot1 = patch.transpose(2, 1, 0, 3)[:, :, ::-1, :]
    rot2 = patch[::-1, :, ::-1, :]
    rot3 = patch.transpose(2, 1, 0, 3)[::-1, :, :, :]
    rot = jnp.where(facing == 0, patch, jnp.where(facing == 1, rot1, jnp.where(facing == 2, rot2, rot3)))
    return rot.at[2, 4, 4, 9].set(jnp.float32(0.0))


def _scalar_vector(body, chem: Chemistry, cfg: BodyConfig) -> jax.Array:
    """Build the 16-value scalar vector for one body.

    `body` holds position, facing, energy, health, temperature,
    grounded flag, inventory material, inventory temperature,
    has-item flag, and alive flag for this one body. Carried
    properties read zero when the inventory slot is empty. The
    last value is a constant bias of 1.
    """
    _, facing, energy, health, body_temp, grounded, inv_mats, inv_temps, inv_has_row, _ = body
    has_any = jnp.any(inv_has_row)
    top = (inv_has_row.shape[0] - 1) - jnp.argmax(inv_has_row[::-1])
    slot = jnp.where(has_any, top, jnp.int32(0))
    inv_mat = inv_mats[slot]
    inv_temp = inv_temps[slot]
    inv_has = inv_has_row[slot]
    carried = jnp.concatenate(
        [
            chem.color[inv_mat].astype(jnp.float32) * jnp.float32(1.0 / 255.0),
            jnp.asarray([chem.state[inv_mat].astype(jnp.float32) * jnp.float32(1.0 / 3.0)]),
            jnp.asarray([jnp.log1p(jnp.maximum(chem.density[inv_mat], 0.0)) * jnp.float32(0.1)]),
            jnp.asarray([jnp.tanh((inv_temp.astype(jnp.float32) - 20.0) * jnp.float32(0.01))]),
        ]
    )
    carried = jnp.where(inv_has, carried, jnp.zeros((6,), dtype=jnp.float32))
    one_hot = (jnp.arange(4) == facing).astype(jnp.float32)
    head = jnp.asarray(
        [
            energy.astype(jnp.float32) * jnp.float32(1.0 / cfg.max_energy),
            health.astype(jnp.float32) * jnp.float32(1.0 / cfg.max_health),
            jnp.tanh((body_temp.astype(jnp.float32) - 20.0) * jnp.float32(0.02)),
            grounded.astype(jnp.float32),
        ]
    )
    fill_frac = inv_has_row.astype(jnp.float32).mean()
    tail = jnp.asarray([fill_frac, jnp.float32(1.0)])
    return jnp.concatenate([head, one_hot, tail[:1], carried, tail[1:]], dtype=jnp.float32)


def _mat_table(chem: Chemistry) -> jax.Array:
    """Return the per-material `(N, 5)` table: color, state/3, log density.

    Matches the first five channels of `build_property_grid` exactly.
    """
    color = chem.color.astype(jnp.float32) * jnp.float32(1.0 / 255.0)
    state = (chem.state.astype(jnp.float32) * jnp.float32(1.0 / 3.0))[:, None]
    density = (jnp.log1p(jnp.maximum(chem.density.astype(jnp.float32), 0.0)) * jnp.float32(0.1))[:, None]
    return jnp.concatenate([color, state, density], axis=-1)


def _coarse_patch(pad_coarse: jax.Array, sx, sy, sz) -> jax.Array:
    """Gather the `(9, 9, 9)` coarse patch for one full-res patch start.

    Padded full-res index `p` reads coarse `(p - HALO) // 2 + PAD_C`.
    Indices stay in bounds; the valid mask zeroes out-of-grid cells.
    """
    axis = jnp.arange(PATCH_SIZE)
    ix = (sx + axis - HALO) // 2 + PAD_C
    iy = (sy + axis - HALO) // 2 + PAD_C
    iz = (sz + axis - HALO) // 2 + PAD_C
    return pad_coarse[ix[:, None, None], iy[None, :, None], iz[None, None, :]]


def _sense_one(pads, table: jax.Array, body, chem: Chemistry, cfg: BodyConfig):
    """Sense one body from padded native fields; zeros when not alive."""
    pad_mat, pad_temp, pad_light, pad_pres, pad_valid, pad_odor, pad_sound = pads
    pos, facing = body[0], body[1]
    forward = FWD[facing]
    cx, cy, cz = pos[0] + 2 * forward[0], pos[1], pos[2] + 2 * forward[1]
    sx, sy, sz = cx + HALO - 4, cy + HALO - 4, cz + HALO - 4
    size = (PATCH_SIZE, PATCH_SIZE, PATCH_SIZE)
    start = (sx, sy, sz)
    feat = table[jax.lax.dynamic_slice(pad_mat, start, size)]
    temp = jnp.tanh((jax.lax.dynamic_slice(pad_temp, start, size).astype(jnp.float32) - 20.0) * jnp.float32(0.01))
    light = jax.lax.dynamic_slice(pad_light, start, size).astype(jnp.float32)
    odor = jnp.tanh(_coarse_patch(pad_odor, sx, sy, sz).astype(jnp.float32))
    sound = jnp.tanh(_coarse_patch(pad_sound, sx, sy, sz).astype(jnp.float32))
    present = jax.lax.dynamic_slice(pad_pres, start, size).astype(jnp.float32)
    valid = jax.lax.dynamic_slice(pad_valid, start, size).astype(jnp.float32)
    patch = jnp.concatenate(
        [feat, temp[..., None], light[..., None], odor[..., None], sound[..., None], present[..., None]], axis=-1
    )
    patch = patch * valid[..., None]
    rot = _rotate_patch(patch, facing)
    near = rot[1:4, 3:6, 3:6, :].reshape(27, SPATIAL_CHANNELS)
    far = rot.reshape(3, 3, 3, 3, 3, 3, SPATIAL_CHANNELS).mean(axis=(1, 3, 5)).reshape(27, SPATIAL_CHANNELS)
    spatial = jnp.concatenate([near, far], axis=0)
    scalar = _scalar_vector(body, chem, cfg)
    aim = rot[3, 4, 4, :]
    alive = body[9]
    spatial = jnp.where(alive, spatial, jnp.zeros_like(spatial))
    scalar = jnp.where(alive, scalar, jnp.zeros((SCALAR_INPUTS,), dtype=jnp.float32))
    aim = jnp.where(alive, aim, jnp.zeros((SPATIAL_CHANNELS,), dtype=jnp.float32))
    return spatial, scalar, aim


def sense_all(cells: Cells, bodies: Bodies, chem: Chemistry, cfg: BodyConfig) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return `(spatial, scalar, aim)` with shapes `(A,54,10)`, `(A,16)`, `(A,10)`.

    Native fields are padded once (compact dtypes; coarse fields at
    half resolution with no full-grid repeat). Each body slices its
    patch from the padded fields and builds only patch channels, so
    untouched voxels never pay float32 channel construction.
    """
    shape = cells.material.shape
    pads = (
        jnp.pad(cells.material, HALO, mode="constant", constant_values=0),
        jnp.pad(cells.temp, HALO, mode="constant", constant_values=jnp.bfloat16(20.0)),
        jnp.pad(cells.light, HALO, mode="constant", constant_values=jnp.bfloat16(0.0)),
        jnp.pad(occupancy_mask(bodies, shape), HALO, mode="constant", constant_values=False),
        jnp.pad(jnp.ones(shape, dtype=jnp.bool_), HALO, mode="constant", constant_values=False),
        jnp.pad(cells.odor, PAD_C, mode="constant", constant_values=jnp.bfloat16(0.0)),
        jnp.pad(cells.sound, PAD_C, mode="constant", constant_values=jnp.bfloat16(0.0)),
    )
    table = _mat_table(chem)
    agent = (
        bodies.pos,
        bodies.facing,
        bodies.energy,
        bodies.health,
        bodies.body_temp,
        bodies.grounded,
        bodies.inv_mat,
        bodies.inv_temp,
        bodies.inv_has,
        bodies.alive,
    )
    sense = lambda one: _sense_one(pads, table, one, chem, cfg)  # noqa: E731
    return jax.vmap(sense)(agent)
