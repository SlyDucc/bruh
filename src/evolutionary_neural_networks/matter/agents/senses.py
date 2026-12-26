"""Compact facing patch encoder for bodies (ADR 0012, slice 7).

The native projection serves both running worlds and standalone readings. The JAX reference pads the fields
once per step. Each living body then slices one forward-shifted 9 by 9 by 9 patch and
builds only that patch. The patch rotates into the facing frame (forward, up, right). The body cell sits at patch
index (2, 4, 4), because the slice center shifts two cells forward. The output holds 27 near cells at full detail
and 27 far cells pooled by 3 by 3 by 3 means, plus a 16-value scalar vector. Dead bodies read all zeros.
`build_property_grid` stays as reference.
"""

import jax
import jax.numpy as jnp

from sim import environment
from sim.cells import Cells, FluidCells
from sim.chemistry import Chemistry

from .actions import _basis_jax
from .bodies import Bodies, BodyConfig, occupancy_mask, signal_array, signal_width
from .los import _EYE_FLAT, PATCH_SIZE, _lazy_jax, los_visible
from .rays import cast_rays_all

SPATIAL_CELLS = 54
SPATIAL_CHANNELS = 10
SCALAR_INPUTS = 16


def signal_channels_for(scalar_inputs: int) -> int:
    """Vocal observations append the channels and two direction values to the body senses."""
    return max(0, scalar_inputs - SCALAR_INPUTS - 2)


def scalar_inputs_for(cfg: BodyConfig) -> int:
    """Return the scalar width for one body config.

    16 without vocal channels. Vocal configs append one heard value per channel plus two facing-frame direction
    values.
    """
    channels = int(cfg.signal_channels)
    if channels <= 0:
        return SCALAR_INPUTS
    return SCALAR_INPUTS + channels + 2


HALO = 6
PAD_C = HALO // 2 + 1  # coarse pad; keeps every patch gather index in bounds
OPAQUE_THRESHOLD = 0.25  # a cell is see-through iff catalog transparency exceeds this


def build_property_grid(cells: Cells, bodies: Bodies, chem: Chemistry) -> jax.Array:
    """Build the normalized `(X, Y, Z, 10)` grid with one constant pad.

    Channels: color, state, log density, temperature, light, odor, sound, presence. Coarse odor/sound repeat
    into 2 by 2 by 2 blocks; the `HALO` pad keeps every interior patch slice in bounds.
    """
    mat = cells.material
    color = chem.color[mat].astype(jnp.float32) * jnp.float32(1.0 / 255.0)
    if cells.moisture is not None:
        moist = cells.moisture.astype(jnp.float32) * jnp.float32(1.0 / 255.0)
        color = color * (1.0 - jnp.float32(0.35) * moist[..., None])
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

    Facing 0 keeps the patch; 1 transposes x/z and reverses right; 2 reverses forward and right; 3 transposes
    x/z and reverses forward. The own body cell (2, 4, 4) clears its presence channel, so presence marks others.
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

    `body` holds position, facing, energy, health, temperature, grounded, inventory fields, has-item, alive, oxygen.
    Carried properties read zero when the slot is empty; the last value is the oxygen fraction.
    """
    _, facing, energy, health, body_temp, grounded, inv_mats, inv_temps, inv_has_row, _, oxygen = body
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
    tail = jnp.asarray([fill_frac, oxygen])
    return jnp.concatenate([head, one_hot, tail[:1], carried, tail[1:]], dtype=jnp.float32)


def _mat_table(chem: Chemistry) -> jax.Array:
    """Return the per-material `(N, 5)` table: color, state/3, log density."""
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
    pad_mat, pad_temp, pad_light, pad_pres, pad_valid, pad_odor, pad_sound, pad_moist = pads
    pos, facing = body[0], body[1]
    forward = _basis_jax("FWD")[facing]
    cx, cy, cz = pos[0] + 2 * forward[0], pos[1], pos[2] + 2 * forward[1]
    sx, sy, sz = cx + HALO - 4, cy + HALO - 4, cz + HALO - 4
    size = (PATCH_SIZE, PATCH_SIZE, PATCH_SIZE)
    start = (sx, sy, sz)
    feat = table[jax.lax.dynamic_slice(pad_mat, start, size)]
    if pad_moist is not None:
        moist = jax.lax.dynamic_slice(pad_moist, start, size).astype(jnp.float32) * jnp.float32(1.0 / 255.0)
        feat = feat.at[..., :3].set(feat[..., :3] * (1.0 - jnp.float32(0.35) * moist[..., None]))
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

    Each listener reads only other living bodies; a source at distance `d` adds weight `1 / (1 + d / R)` inside
    twice the hearing radius. Heard channels are tanh of the weighted sum; direction is the energy-weighted mean
    unit vector to sources in the listener facing frame. Deaf configs and dead listeners read zero.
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


def project(cells, bodies, chem, cfg, key, tick, step):
    """Read the three sensor arrays with Sim. The caller already has the previous reward."""
    count = bodies.pos.shape[0]
    fields, key_index = environment.frame_inputs(cells, bodies, key, tick, step)
    specs = (
        jax.ShapeDtypeStruct((count, SPATIAL_CELLS, SPATIAL_CHANNELS), jnp.float32),
        jax.ShapeDtypeStruct((count, scalar_inputs_for(cfg)), jnp.float32),
        jax.ShapeDtypeStruct((count, SPATIAL_CHANNELS), jnp.float32),
    )
    return environment.call(
        "sim_observe",
        cells.material.shape,
        chem,
        cfg,
        count,
        isinstance(cells, FluidCells),
        fields,
        specs,
        key_index=key_index,
    )


def sense_all(cells: Cells, bodies: Bodies, chem: Chemistry, cfg: BodyConfig) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return `(spatial, scalar, aim)` with shapes `(A,54,10)`, `(A,S)`, `(A,10)`.

    `S` is 16 without vocal channels and `16 + K + 2` with them. Visual channels obey limited vision (forward field of
    view plus line-of-sight occlusion); odor, sound, and touch stay unmasked.
    """
    # Standalone views have no clock or random stream. Observe neither consumes a key nor advances time.
    key = jax.random.key(0)
    if (
        environment.supported(cells, chem, key, bodies)
        and bodies.pos.shape[0] > 0
        and bodies.signal is not None
        and bodies.signal.shape[1] == signal_width(cfg)
        and bodies.inv_mat.shape[1] == cfg.inventory_size
    ):
        clock = jnp.zeros((), jnp.int32)
        return project(cells, bodies, chem, cfg, key, clock, clock)
    shape = cells.material.shape
    pads = (
        jnp.pad(cells.material, HALO, mode="constant", constant_values=0),
        jnp.pad(cells.temp, HALO, mode="constant", constant_values=jnp.bfloat16(20.0)),
        jnp.pad(cells.light, HALO, mode="constant", constant_values=jnp.bfloat16(0.0)),
        jnp.pad(occupancy_mask(bodies, shape), HALO, mode="constant", constant_values=False),
        jnp.pad(jnp.ones(shape, dtype=jnp.bool_), HALO, mode="constant", constant_values=False),
        jnp.pad(cells.odor, PAD_C, mode="constant", constant_values=jnp.bfloat16(0.0)),
        jnp.pad(cells.sound, PAD_C, mode="constant", constant_values=jnp.bfloat16(0.0)),
        None
        if cells.moisture is None
        else jnp.pad(cells.moisture, HALO, mode="constant", constant_values=jnp.uint8(0)),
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
        bodies.oxygen_fraction(),
    )
    sense = lambda one: _sense_one(pads, table, one, chem, cfg)  # noqa: E731
    spatial, scalar, aim = jax.vmap(sense)(agent)
    if cfg.vision_rays:
        rays = cast_rays_all(cells, bodies, chem, table, cfg.vision_range)
        spatial = jnp.concatenate([spatial[:, :27, :], rays], axis=1)
    if int(cfg.signal_channels) >= 1:
        scalar = jnp.concatenate([scalar, _ear_scalars(bodies, cfg)], axis=1).astype(jnp.float32)
    return spatial, scalar, aim
