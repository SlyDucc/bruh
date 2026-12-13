"""Compact facing patch encoder for bodies (ADR 0012, slice 7).

This module is layer 5. It imports layers 1 to 4 and `bodies` and `actions` from its own layer, and it never names
a material. Native fields pad once per step. Each living body then slices one forward-shifted 9 by 9 by 9 patch and
builds only that patch. The patch rotates into the facing frame (forward, up, right). The body cell sits at patch
index (2, 4, 4), because the slice center shifts two cells forward. The output holds 27 near cells at full detail
and 27 far cells pooled by 3 by 3 by 3 means, plus a 16-value scalar vector. Dead bodies read all zeros.
`build_property_grid` stays as reference.
"""

import math
from fractions import Fraction
from functools import cache
from itertools import permutations

import jax
import jax.numpy as jnp
import numpy as np

from .actions import _basis_jax
from .bodies import Bodies, BodyConfig, occupancy_mask, signal_array
from .cells import Cells
from .chemistry import Chemistry

SPATIAL_CELLS = 54
SPATIAL_CHANNELS = 10
SCALAR_INPUTS = 16


def scalar_inputs_for(cfg: BodyConfig) -> int:
    """Return the scalar width for one body config.

    Legacy configs read 16 scalars. Vocal configs append one heard
    value per channel plus two facing-frame direction values.
    """
    channels = int(cfg.signal_channels)
    if channels <= 0:
        return SCALAR_INPUTS
    return SCALAR_INPUTS + channels + 2


PATCH_SIZE = 9
HALO = 6
PAD_C = HALO // 2 + 1  # coarse pad; keeps every patch gather index in bounds
OPAQUE_THRESHOLD = 0.25  # a cell is see-through iff catalog transparency exceeds this
_EYE = (2, 4, 4)  # body cell in the facing frame; eye for line of sight
_EYE_FLAT = _EYE[0] * 81 + _EYE[1] * 9 + _EYE[2]


@cache
def _build_los_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return exact rational segment-plane LOS tables.

    For each patch cell, walk the center-to-center segment from the
    eye cell with Fraction plane-crossing times. Sub-interval
    midpoints give interior voxels; crossings of exactly two planes
    give edge gates; crossings of all three planes give vertex gates
    with six two-step paths. Unused slots pad with the eye flat index,
    which always reads see-through.
    """
    center = (Fraction(5, 2), Fraction(9, 2), Fraction(9, 2))
    interior = np.full((PATCH_SIZE**3, 12), _EYE_FLAT, dtype=np.int32)
    edge_gates = np.full((PATCH_SIZE**3, 4, 2), _EYE_FLAT, dtype=np.int32)
    vtx_gates = np.full((PATCH_SIZE**3, 4, 6, 2), _EYE_FLAT, dtype=np.int32)

    def flat(cell):
        return cell[0] * 81 + cell[1] * 9 + cell[2]

    for f in range(PATCH_SIZE):
        for u in range(PATCH_SIZE):
            for r in range(PATCH_SIZE):
                delta = (f - _EYE[0], u - _EYE[1], r - _EYE[2])
                if delta == (0, 0, 0):
                    continue
                crossings = {}
                for axis in range(3):
                    if delta[axis] == 0:
                        continue
                    lo = min(center[axis], center[axis] + delta[axis])
                    hi = max(center[axis], center[axis] + delta[axis])
                    plane = math.floor(lo) + 1
                    while plane < hi:
                        t = (Fraction(plane) - center[axis]) / delta[axis]
                        crossings.setdefault(t, set()).add(axis)
                        plane += 1
                events = sorted(crossings)
                bounds = [Fraction(0), *events, Fraction(1)]
                voxels = []
                for i in range(len(bounds) - 1):
                    mid = (bounds[i] + bounds[i + 1]) / 2
                    voxels.append(tuple(math.floor(center[c] + delta[c] * mid) for c in range(3)))
                idx = flat((f, u, r))
                mids = []
                for voxel in voxels[1:-1]:
                    if voxel not in mids:
                        mids.append(voxel)
                assert len(mids) <= 12
                for j, voxel in enumerate(mids):
                    interior[idx, j] = flat(voxel)
                edge_idx = 0
                vtx_idx = 0
                for i, t in enumerate(events):
                    pre, post = voxels[i], voxels[i + 1]
                    axes = sorted(crossings[t])
                    if len(axes) == 2:
                        flanks = []
                        for a_val in (pre[axes[0]], post[axes[0]]):
                            for b_val in (pre[axes[1]], post[axes[1]]):
                                cell = list(pre)
                                cell[axes[0]] = a_val
                                cell[axes[1]] = b_val
                                cell = tuple(cell)
                                if cell not in (pre, post):
                                    flanks.append(cell)
                        assert len(flanks) == 2 and edge_idx < 4
                        edge_gates[idx, edge_idx] = [flat(flanks[0]), flat(flanks[1])]
                        edge_idx += 1
                    elif len(axes) == 3:
                        assert vtx_idx < 4
                        for j, perm in enumerate(permutations(range(3))):
                            p1 = list(pre)
                            p1[perm[0]] = post[perm[0]]
                            p2 = list(p1)
                            p2[perm[1]] = post[perm[1]]
                            vtx_gates[idx, vtx_idx, j] = [flat(tuple(p1)), flat(tuple(p2))]
                        vtx_idx += 1
    return interior, edge_gates, vtx_gates


_LOS_NAMES = ("_LOS_INTERIOR", "_LOS_EDGE_GATES", "_LOS_VTX_GATES")
_FOV_MASK_NP = np.broadcast_to(np.arange(PATCH_SIZE)[:, None, None] >= 2, (9, 9, 9))
_TOUCH_MASK_NP = np.zeros((9, 9, 9), dtype=bool)
_TOUCH_MASK_NP[(2, 3, 1, 2, 2, 2, 2), (4, 4, 4, 5, 3, 4, 4), (4, 4, 4, 4, 4, 5, 3)] = True


@cache
def _lazy_jax(name: str) -> jax.Array:
    """Return cached JAX LOS table or mask named `name`, converted under compile-time eval (no tracer cached)."""
    source = _FOV_MASK_NP if name == "_FOV_MASK" else _TOUCH_MASK_NP
    if name not in {"_FOV_MASK", "_TOUCH_MASK"}:
        source = _build_los_tables()[_LOS_NAMES.index(name)]
    with jax.ensure_compile_time_eval():
        return jnp.asarray(source)


def __getattr__(name: str) -> jax.Array:
    """Return a LOS table or mask as a JAX array, built on first access so import does no JAX work."""
    if name not in (*_LOS_NAMES, "_FOV_MASK", "_TOUCH_MASK"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return _lazy_jax(name)


def los_visible(see_flat: jax.Array) -> jax.Array:
    """Return `(9, 9, 9)` visibility for one flattened patch.

    Input `see_flat` has shape `(729,)` with the eye cell set True. A target is visible when every interior voxel
    is see-through, every edge gate has a see-through flank, and every vertex gate has a fully see-through two-step
    path, all within the field of view.
    """
    vis_int = jnp.all(see_flat[_lazy_jax("_LOS_INTERIOR")], axis=-1)
    vis_edge = jnp.all(jnp.any(see_flat[_lazy_jax("_LOS_EDGE_GATES")], axis=-1), axis=-1)
    vis_vtx = jnp.all(jnp.any(jnp.all(see_flat[_lazy_jax("_LOS_VTX_GATES")], axis=-1), axis=-1), axis=-1)
    return (vis_int & vis_edge & vis_vtx).reshape(PATCH_SIZE, PATCH_SIZE, PATCH_SIZE) & _lazy_jax("_FOV_MASK")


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
    if patch.shape[-1] > 9:
        rot = rot.at[2, 4, 4, 9].set(jnp.float32(0.0))
    return rot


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
    forward = _basis_jax("FWD")[facing]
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
    rot_valid = _rotate_patch(valid[..., None], facing)[..., 0] > 0.5
    rot_mat = _rotate_patch(jax.lax.dynamic_slice(pad_mat, start, size)[..., None].astype(jnp.int32), facing)[..., 0]
    see_flat = (chem.transparency[rot_mat] > OPAQUE_THRESHOLD).reshape(PATCH_SIZE**3)
    see_flat = see_flat.at[_EYE_FLAT].set(True)
    vis = los_visible(see_flat)
    touch_or = vis | _lazy_jax("_TOUCH_MASK")
    ones = jnp.ones((9, 9, 9), dtype=jnp.bool_)
    ch_mask = jnp.stack([vis, vis, vis, vis, vis, touch_or, vis, ones, ones, touch_or], axis=-1)
    near = (rot * ch_mask)[1:4, 3:6, 3:6, :].reshape(27, SPATIAL_CHANNELS)
    eff = (ch_mask & rot_valid[..., None]).astype(jnp.float32)
    num = (rot * eff).reshape(3, 3, 3, 3, 3, 3, SPATIAL_CHANNELS).sum(axis=(1, 3, 5))
    den = eff.reshape(3, 3, 3, 3, 3, 3, SPATIAL_CHANNELS).sum(axis=(1, 3, 5))
    far = jnp.where(den > 0.0, num / jnp.maximum(den, 1.0), 0.0).reshape(27, SPATIAL_CHANNELS)
    spatial = jnp.concatenate([near, far], axis=0)
    scalar = _scalar_vector(body, chem, cfg)
    aim = rot[3, 4, 4, :]
    alive = body[9]
    spatial = jnp.where(alive, spatial, jnp.zeros_like(spatial))
    scalar = jnp.where(alive, scalar, jnp.zeros((SCALAR_INPUTS,), dtype=jnp.float32))
    aim = jnp.where(alive, aim, jnp.zeros((SPATIAL_CHANNELS,), dtype=jnp.float32))
    return spatial, scalar, aim


def _ear_scalars(bodies: Bodies, cfg: BodyConfig) -> jax.Array:
    """Return `(A, K + 2)` heard vocal values for every body.

    Each listener reads only other living bodies. A source at
    distance `d` contributes with weight `1 / (1 + d / R)` inside
    twice the hearing radius and no weight past it. Heard channels
    are the hyperbolic tangent of the weighted signal sum. Direction is the
    energy-weighted mean horizontal unit vector to sources, read
    in the listener facing frame. A deaf config zeroes every ear
    value after the heard sum, and a dead listener reads zero.
    Passive sound cells play no part here.
    """
    channels = int(cfg.signal_channels)
    signal = signal_array(bodies, cfg)[:, :channels]
    pos = bodies.pos.astype(jnp.float32)
    delta = pos[None, :, :] - pos[:, None, :]
    dist = jnp.sqrt(jnp.sum(delta * delta, axis=2))
    radius = jnp.maximum(jnp.float32(cfg.hearing_radius), jnp.float32(1e-6))
    count = int(pos.shape[0])
    not_self = jnp.arange(count)[:, None] != jnp.arange(count)[None, :]
    reaches = not_self & bodies.alive[None, :] & (dist <= 2.0 * radius)
    att = jnp.where(reaches, 1.0 / (1.0 + dist / radius), jnp.float32(0.0))
    heard = jnp.tanh(att @ signal)
    dx = delta[:, :, 0]
    dz = delta[:, :, 2]
    horiz = jnp.sqrt(dx * dx + dz * dz)
    safe_horiz = jnp.where(horiz > 0.0, horiz, jnp.float32(1.0))
    unit_x = jnp.where(horiz > 0.0, dx / safe_horiz, jnp.float32(0.0))
    unit_z = jnp.where(horiz > 0.0, dz / safe_horiz, jnp.float32(0.0))
    energy = jnp.sqrt(jnp.sum(signal * signal, axis=1))
    weight = att * energy[None, :]
    total = jnp.sum(weight, axis=1)
    mean_x = jnp.sum(weight * unit_x, axis=1)
    mean_z = jnp.sum(weight * unit_z, axis=1)
    fwd_basis = _basis_jax("FWD")[bodies.facing].astype(jnp.float32)
    right_basis = _basis_jax("RIGHT")[bodies.facing].astype(jnp.float32)
    safe_total = jnp.where(total > 0.0, total, jnp.float32(1.0))
    dir_fwd = jnp.where(total > 0.0, (mean_x * fwd_basis[:, 0] + mean_z * fwd_basis[:, 1]) / safe_total, 0.0)
    dir_right = jnp.where(total > 0.0, (mean_x * right_basis[:, 0] + mean_z * right_basis[:, 1]) / safe_total, 0.0)
    dir_fwd = jnp.clip(dir_fwd, jnp.float32(-1.0), jnp.float32(1.0))
    dir_right = jnp.clip(dir_right, jnp.float32(-1.0), jnp.float32(1.0))
    ears = jnp.concatenate([heard, dir_fwd[:, None], dir_right[:, None]], axis=1)
    ears = ears * jnp.float32(cfg.allow_hear)
    ears = jnp.where(bodies.alive[:, None], ears, jnp.float32(0.0))
    return ears.astype(jnp.float32)


def sense_all(cells: Cells, bodies: Bodies, chem: Chemistry, cfg: BodyConfig) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return `(spatial, scalar, aim)` with shapes `(A,54,10)`, `(A,S)`, `(A,10)`.

    `S` is 16 in legacy mode and `16 + K + 2` with vocal channels.

    Native fields are padded once (compact dtypes; coarse fields at half
    resolution). Each body slices its patch and builds only patch channels.
    Visual channels obey limited vision (forward field of view plus
    line-of-sight occlusion); odor, sound, and touch stay unmasked.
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
    spatial, scalar, aim = jax.vmap(sense)(agent)
    if int(cfg.signal_channels) >= 1:
        scalar = jnp.concatenate([scalar, _ear_scalars(bodies, cfg)], axis=1).astype(jnp.float32)
    return spatial, scalar, aim
