"""Chemistry compiler: catalog records to JAX arrays (ADR 0012, section 2).

The compile step is in `docs/explanation/material-world-physics.md` ("How the catalog compiles"). This package also
fixes these details:

- Material ids follow file order, with `air` as id 0. Missing `*_into` fields become id -1, a missing `temp_high`
  becomes +inf, and a missing `temp_low` becomes -inf.
- `rate_to_chance` converts `flammability`, reaction chances, and emit chances. `burn_heat` stays in degrees per
  second; the fire pass multiplies it by `tick_s`.
- An empty reaction slot has chance 0 and products -1, so a pass checks `chance > 0` before it uses a slot.
  `mirror_ok[b, a, slot]` is true only when the slot mirrors a two-way slot at `(a, b)`. An empty emit slot has
  product -1, chance 0, and need -1 (any).
- Diffusivity is 0 when density or heat capacity is not positive. The default `heat_speedup` is 488000.0: water has
  diffusivity about 1.4e-7 m^2/s, so at tick_s 0.05 and cell 0.25 m the per-tick share is about 0.046, and heat
  moves visibly within about 20 ticks.
- `tick_s`, `cell_size_m`, `heat_speedup`, `geo_temp` (default 30.0), and `sky_temp` (default 20.0) hold the compile
  parameters as 0-d float32 arrays.
- Spread chance, meaningful only for liquids, is `rate_to_chance` of `SPREAD_RATE_REF / max(viscosity, 1e-6)` per
  second, capped at `SPREAD_RATE_MAX_PER_S`.

The implementations live in the `tables` and `compile` submodules. This module only re-exports their public
surface, so imports from `matter.chemistry` keep working.
"""

from sim.chemistry.compile import (
    DEFAULT_CATALOG_DIR,
    DEFAULT_HEAT_SPEEDUP,
    compile_catalog,
    default_catalog_dir,
    load_catalog,
)
from sim.chemistry.tables import (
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
