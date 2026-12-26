"""Cell state and grid patterns for the material world (ADR 0012, sections 1, 5, and 9).

Axes are indexed `[x, y, z]`, and gravity acts toward `y = 0`. Full-resolution fields have shape `(X, Y, Z)`. The
coarse fields `odor` and `sound` have shape `(X//2, Y//2, Z//2)`.

`initial_cells` finds the shell material and the interior material by name in the chemistry. This boundary
construction is the one place in the physics layers that needs named materials.
"""

from dataclasses import dataclass
from functools import cache

import flax.struct
import jax
import jax.numpy as jnp
import numpy as np

from sim.chemistry import Chemistry
from sim.schema.base import GAS

# Shifted slices that read the 6 face neighbors of each `[x, y, z]` cell
# from the same grid padded by one cell on every side (`jnp.pad(values, 1)`).
# The pad mode decides what a neighbor outside the grid reads as.
FACE_NEIGHBOR_SLICES = (
    (slice(2, None), slice(1, -1), slice(1, -1)),
    (slice(None, -2), slice(1, -1), slice(1, -1)),
    (slice(1, -1), slice(2, None), slice(1, -1)),
    (slice(1, -1), slice(None, -2), slice(1, -1)),
    (slice(1, -1), slice(1, -1), slice(2, None)),
    (slice(1, -1), slice(1, -1), slice(None, -2)),
)


@dataclass(frozen=True)
class Config:
    """Frozen grid configuration for one material world.

    All three sizes must be even and at least 4, so that the grid
    splits into `2 x 2 x 2` blocks and keeps an interior. `cell_size_m`
    is the edge length of one cell in meters. `tick_s` is the length
    of one physics tick in seconds.
    """

    size_x: int
    size_y: int
    size_z: int
    cell_size_m: float = 0.25
    tick_s: float = 0.05

    def __post_init__(self) -> None:
        for name, size in (("size_x", self.size_x), ("size_y", self.size_y), ("size_z", self.size_z)):
            assert size >= 4, f"{name} must be at least 4, got {size}"
            assert size % 2 == 0, f"{name} must be even, got {size}"


class Cells(flax.struct.PyTreeNode):
    """All cell fields of one world (ADR 0012, section 5).

    `material` is a material id per cell. `temp` is temperature per
    cell in degrees. `charge` is electric charge per cell. `burn` is
    burn ticks left and `age` is age in ticks. `light` is light per
    cell. `dig_progress` counts unfinished dig actions at a site.
    `odor` and `sound` are coarse fields at half resolution.
    """

    material: jax.Array
    temp: jax.Array
    charge: jax.Array
    burn: jax.Array
    age: jax.Array
    light: jax.Array
    odor: jax.Array
    sound: jax.Array
    dig_progress: jax.Array | None = flax.struct.field(kw_only=True, default=None)
    moisture: jax.Array | None = flax.struct.field(kw_only=True, default=None)

    def clear_changed_sites(self, previous):
        """Keep excavation work only where the same material remains."""
        if self.dig_progress is None:
            return self
        return self.replace(dig_progress=jnp.where(self.material == previous, self.dig_progress, jnp.uint8(0)))


@cache
def interior_mask(shape: tuple[int, ...]) -> jax.Array:
    """Return where a cell lies strictly inside the outer shell. The shape alone decides it, so it is built once."""
    with jax.ensure_compile_time_eval():  # A cached tracer would leak into later traces.
        return jnp.pad(jnp.ones(tuple(size - 2 for size in shape), jnp.bool_), 1)


def clamp_moisture(moisture: jax.Array | None, material: jax.Array, chem: Chemistry) -> jax.Array | None:
    """Clamp uint8 moisture values to each cell's material `water_capacity`."""
    if moisture is None:
        return None
    cap_u8 = jnp.clip(jnp.rint(chem.water_capacity[material].astype(jnp.float32) * 255.0), 0.0, 255.0).astype(jnp.uint8)
    return jnp.minimum(moisture, cap_u8)


def block_offset(phase: int | jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return the `(ox, oy, oz)` block offset for a phase in 0..7.

    The low bit is the x offset, the next bit is the y offset, and
    the high bit is the z offset. The phase is taken modulo 8. The
    phase may be a Python int or a traced int32 scalar, so the
    result holds int32 scalars that `jnp.roll` accepts as shifts.
    """
    masked = jnp.asarray(phase, jnp.int32) % 8
    return (masked & 1, (masked >> 1) & 1, (masked >> 2) & 1)


def block_valid_axes(shape: tuple[int, ...], offset: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[jax.Array, ...]:
    """Return per-axis masks of blocks whose pairs stay off the wrap edge.

    Along axis `a` with `B = shape[a] // 2`, the mask has shape
    `(shape[0] // 2, 1, 1)`, `(1, shape[1] // 2, 1)`, or
    `(1, 1, shape[2] // 2)`, and holds
    `(jnp.arange(B) < B - 1) | (offset[a] == 0)`. The last block on
    an axis pairs across the toroidal wrap edge `N - 1 <-> 0` when
    that axis offset is set, so swaps and reactions there are
    gated off. Interior blocks and offset-free axes stay valid.
    """
    masks = []
    for axis in range(3):
        blocks = int(shape[axis]) // 2
        valid = (jnp.arange(blocks) < blocks - 1) | (jnp.asarray(offset[axis]) == 0)
        mask_shape = [1, 1, 1]
        mask_shape[axis] = blocks
        masks.append(valid.reshape(mask_shape))
    return tuple(masks)


def shift_bit(arr: jax.Array, bit: jax.Array, axis: int, sign: int) -> jax.Array:
    """Roll `arr` by `sign` along `axis` only where `bit` is set.

    `sign` must be a Python literal -1 or +1, never a traced value,
    so the roll is a static shift in the graph. `bit` is a traced
    offset bit; where it is 0 the array is unchanged.
    """
    assert sign in (-1, 1)
    return jnp.where(jnp.asarray(bit).astype(bool), jnp.roll(arr, sign, axis=axis), arr)


def to_corners(arr: jax.Array, offset: tuple) -> tuple[jax.Array, ...]:
    """Split a grid array into the 8 corner arrays of its 2x2x2 blocks.

    The array is rolled by the negative block offset on each axis,
    only where that offset bit is set. Corner `idx`, with
    `idx = (dx << 2) | (dy << 1) | dz`, is then the strided slice
    `rolled[dx::2, dy::2, dz::2]` of shape `(X//2, Y//2, Z//2)`.
    """
    rolled = arr
    for axis in (0, 1, 2):
        rolled = shift_bit(rolled, offset[axis], axis, -1)
    return tuple(rolled[dx::2, dy::2, dz::2] for dx in (0, 1) for dy in (0, 1) for dz in (0, 1))


def from_corners(corners: tuple[jax.Array, ...], offset: tuple) -> jax.Array:
    """Join 8 corner arrays back into one grid array and roll back.

    The corners are stacked, reshaped, and transposed into grid
    order, then rolled by the positive block offset on each axis,
    only where that offset bit is set. This is the inverse of
    `to_corners` and uses no scatters.
    """
    size_x, size_y, size_z = (int(size) for size in corners[0].shape)
    joined = jnp.stack(corners, axis=-1).reshape(size_x, size_y, size_z, 2, 2, 2)
    joined = joined.transpose(0, 3, 1, 4, 2, 5).reshape(size_x * 2, size_y * 2, size_z * 2)
    rolled = joined
    for axis in (0, 1, 2):
        rolled = shift_bit(rolled, offset[axis], axis, +1)
    return rolled


def initial_cells(config: Config, chem: Chemistry) -> Cells:
    """Build starting cells: air interior inside a bedrock shell.

    The outer shell on all six faces is the immovable shell material,
    found by name in `chem.names`. The interior is filled with the
    material found by the name looked up for that purpose, also in
    `chem.names`. Temperature starts at each material start
    temperature. Every other field starts at zero.
    """
    shell_id = chem.names.index("bedrock")
    air_id = chem.names.index("air")
    shape = (config.size_x, config.size_y, config.size_z)
    return _initial_cells(shape, shell_id, air_id, chem.start_temp)


@jax.jit(static_argnames=("shape", "shell_id", "air_id"))
def _initial_cells(shape: tuple[int, int, int], shell_id: int, air_id: int, start_temp: jax.Array) -> Cells:
    """Build the shell and allocate the fields in one dispatch for a given layout."""
    size_x, size_y, size_z = shape
    index_x = jnp.arange(size_x)[:, None, None]
    index_y = jnp.arange(size_y)[None, :, None]
    index_z = jnp.arange(size_z)[None, None, :]
    is_shell = (
        (index_x == 0)
        | (index_x == size_x - 1)
        | (index_y == 0)
        | (index_y == size_y - 1)
        | (index_z == 0)
        | (index_z == size_z - 1)
    )
    material = jnp.where(is_shell, shell_id, air_id).astype(jnp.uint8)
    temp = start_temp[material].astype(jnp.bfloat16)
    half_shape = (size_x // 2, size_y // 2, size_z // 2)
    return Cells(
        material=material,
        dig_progress=jnp.zeros_like(material),
        moisture=jnp.zeros_like(material),
        temp=temp,
        charge=jnp.zeros(shape, dtype=jnp.int8),
        burn=jnp.zeros(shape, dtype=jnp.uint8),
        age=jnp.zeros(shape, dtype=jnp.uint8),
        light=jnp.zeros(shape, dtype=jnp.bfloat16),
        odor=jnp.zeros(half_shape, dtype=jnp.bfloat16),
        sound=jnp.zeros(half_shape, dtype=jnp.bfloat16),
    )


@cache
def _bf16_gas_factor_bits() -> np.ndarray:
    """Round the division in float32 before XLA can approximate it and change a pressure refresh decision."""
    with np.errstate(invalid="ignore"):  # The full bfloat16 range includes signaling NaNs.
        temp = np.arange(1 << 16, dtype=np.uint16).view(jnp.bfloat16).astype(np.float32)
        factors = 293.15 / (np.maximum(temp, -200.0) + 273.15)
        return factors.view(np.uint32)


def effective_density(chem: Chemistry, material: jax.Array, temp: jax.Array) -> jax.Array:
    """Return the effective density of cells from material and temperature.

    Gas cells scale density by `293.15 / (temp + 273.15)` with temp
    clamped to at least -200 degrees. Other states use density.
    """
    if temp.dtype == jnp.bfloat16:
        # Keep unused NaNs out of JAX's debug checks until we select the factors.
        bits = jnp.asarray(_bf16_gas_factor_bits())[temp.view(jnp.uint16)]
        factor = bits.view(jnp.float32)
    else:
        factor = 293.15 / (jnp.maximum(temp.astype(jnp.float32), -200.0) + 273.15)
    return jnp.where(chem.state[material] == GAS, chem.density[material] * factor, chem.density[material])


@flax.struct.dataclass
class FluidCells(Cells):
    """Carry ADR 0020 motion with the grid through scans, snapshots and edits.

    Bulk faces point toward the positive neighbor on each axis. A vertical
    counterflow exchanges two unequal parcels with zero net volume flux.
    """

    pressure_pa: jax.Array
    velocity_m_s: jax.Array
    displacement: jax.Array
    exchange_m_s: jax.Array
    exchange_displacement: jax.Array
