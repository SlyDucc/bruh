"""The compiled `Chemistry` tables and the rate conversions that fill them (ADR 0012, section 2)."""

import math

import flax.struct
import jax

SPREAD_RATE_REF = 0.02
SPREAD_RATE_MAX_PER_S = 20.0
_VISCOSITY_EPS = 1e-6


def rate_to_chance(rate_per_s: float, tick_s: float) -> float:
    """Convert a rate per second to a chance per tick, clipped to [0, 1]."""
    chance = 1.0 - math.exp(-float(rate_per_s) * float(tick_s))
    return float(min(1.0, max(0.0, chance)))


def speed_to_cells_per_tick(speed_m_s: float, cell_size_m: float, tick_s: float) -> float:
    """Convert a speed in meters per second to cells per tick."""
    if cell_size_m <= 0:
        raise ValueError(f"cell_size_m must be positive, got {cell_size_m}")
    return float(speed_m_s) * float(tick_s) / float(cell_size_m)


def spread_chance(viscosity: float, tick_s: float) -> float:
    """Return the per-tick sideways spread chance for a viscosity value.

    The spread rate per second is `SPREAD_RATE_REF` divided by the
    viscosity (with a small floor), capped at `SPREAD_RATE_MAX_PER_S`.
    Water at viscosity 0.001 gives chance about 0.63 at a 0.05 second
    tick. Mud at viscosity 5.0 gives chance about 0.0002.
    """
    rate = min(SPREAD_RATE_MAX_PER_S, SPREAD_RATE_REF / max(float(viscosity), _VISCOSITY_EPS))
    return rate_to_chance(rate, tick_s)


class Chemistry(flax.struct.PyTreeNode):
    """Compiled catalog data as JAX arrays indexed by material id.

    `flammability` holds a per-tick chance converted from the catalog
    rate per second. Reaction fields are `prod_a`, `prod_b`, `chance`,
    `temp_lo`, `temp_hi`, `charged_req`, `burning_req`, and `one_way`.
    Requirement fields use -1 for any, 0 for must be false, and 1 for
    must be true. Emit fields use the `emit_` prefix. `diffusivity` is
    in m^2/s. `empty` marks materials tagged `empty` in the catalog.
    `burn_heat` is in degrees per second. The last five fields are 0-d
    scalars with the compile parameters.
    """

    names: tuple[str, ...]
    color: jax.Array
    state: jax.Array
    density: jax.Array
    mass: jax.Array
    viscosity: jax.Array
    hardness: jax.Array
    dig_steps: jax.Array
    dig_cost: jax.Array
    edible: jax.Array
    submerges: jax.Array
    span: jax.Array
    break_into: jax.Array
    unsupported: jax.Array
    start_temp: jax.Array
    conductivity: jax.Array
    heat_capacity: jax.Array
    transparency: jax.Array
    diffusivity: jax.Array
    temp_high: jax.Array
    high_into: jax.Array
    temp_low: jax.Array
    low_into: jax.Array
    flammability: jax.Array
    burn_ticks: jax.Array
    burn_into: jax.Array
    burn_heat: jax.Array
    conducts: jax.Array
    charged_into: jax.Array
    max_age: jax.Array
    age_into: jax.Array
    odor: jax.Array
    energy: jax.Array
    toxicity: jax.Array
    damage: jax.Array
    carryable: jax.Array
    water_capacity: jax.Array
    water_wicking: jax.Array
    water_source: jax.Array
    evap_rate: jax.Array
    moisture_pair_g: jax.Array
    empty: jax.Array
    spread_chance: jax.Array
    prod_a: jax.Array
    prod_b: jax.Array
    chance: jax.Array
    temp_lo: jax.Array
    temp_hi: jax.Array
    charged_req: jax.Array
    burning_req: jax.Array
    one_way: jax.Array
    mirror_ok: jax.Array
    emit_product: jax.Array
    emit_dir: jax.Array
    emit_chance: jax.Array
    emit_need: jax.Array
    emit_need_below: jax.Array
    emit_min_light: jax.Array
    emit_need_moisture_below: jax.Array
    emit_consume_moisture_below: jax.Array
    emit_temp_lo: jax.Array
    emit_temp_hi: jax.Array
    tick_s: jax.Array
    cell_size_m: jax.Array
    heat_speedup: jax.Array
    geo_temp: jax.Array
    sky_temp: jax.Array
