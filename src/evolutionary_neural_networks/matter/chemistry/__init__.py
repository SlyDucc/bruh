"""Chemistry compiler: catalog records to JAX arrays (ADR 0012, section 2).

The compiler reads a catalog with `load_catalog` and compiles it with
`compile_catalog` into a `Chemistry` object. Material ids follow file
order, with `air` as id 0. Arrays are indexed by material id and use
the same field names as the catalog. Missing `*_into` fields become
id -1, a missing `temp_high` becomes +inf, and a missing `temp_low`
becomes -inf.

Catalog rates are per second. The compiler converts each rate to a
per-tick chance with `rate_to_chance` for `flammability`, reaction
chances, and emit chances. Reaction tables have shape `(N, N, K_REACT)`.
An empty reaction slot has chance 0 and products -1, so a pass checks
`chance > 0` before it uses a slot. A two-way reaction also fills the
mirrored slot with the products swapped. A one-way reaction fills
only the listed `(a, b)` slot. `mirror_ok[b, a, slot]` is true only
when the slot mirrors a two-way slot at `(a, b)`. Emit tables have
shape `(N, E_MAX)`.
An empty emit slot has product -1, chance 0, and need -1 (any).

Thermal diffusivity in m^2/s is `conductivity / (density *
heat_capacity)` for each material, and 0 when density or heat capacity
is not positive. The heat pass multiplies diffusivity by
`heat_speedup` and `tick_s / cell_size_m^2`, and clamps the per-tick
share for stability. The default `heat_speedup` is 488000.0: water has
diffusivity about 1.4e-7 m^2/s, so at tick_s 0.05 and cell 0.25 m the
per-tick share is about 0.046, and heat moves visibly within about 20
ticks. The `empty` mask is true for materials tagged `empty` in the
catalog (air). The scalars `tick_s`, `cell_size_m`, `heat_speedup`,
`geo_temp` (default 30.0), and `sky_temp` (default 20.0) hold the
compile parameters as 0-d float32 arrays. `burn_heat` stays in degrees
per second; the fire pass multiplies it by `tick_s`.

Spread chance comes from viscosity with this formula: the spread rate
per second is `SPREAD_RATE_REF / max(viscosity, 1e-6)`, capped at
`SPREAD_RATE_MAX_PER_S`, and the chance is `rate_to_chance` of that
rate. The value is meaningful only for liquids. This package is layer
1, so it imports only the standard library, JAX, Flax, and `schema`.

The implementations live in the `tables` and `compile` submodules. This
module only re-exports their public surface, so imports from
`matter.chemistry` keep working.
"""

from .compile import DEFAULT_CATALOG_DIR, DEFAULT_HEAT_SPEEDUP, compile_catalog, default_catalog_dir, load_catalog
from .tables import (
    SPREAD_RATE_MAX_PER_S,
    SPREAD_RATE_REF,
    Chemistry,
    rate_to_chance,
    speed_to_cells_per_tick,
    spread_chance,
)

__all__ = [
    "DEFAULT_CATALOG_DIR",
    "DEFAULT_HEAT_SPEEDUP",
    "SPREAD_RATE_MAX_PER_S",
    "SPREAD_RATE_REF",
    "Chemistry",
    "compile_catalog",
    "default_catalog_dir",
    "load_catalog",
    "rate_to_chance",
    "speed_to_cells_per_tick",
    "spread_chance",
]
