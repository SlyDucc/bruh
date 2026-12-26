"""Update odor and sound on the coarse grid."""

import jax

from sim import native
from sim.cells import Cells
from sim.chemistry import Chemistry

# Half-lives in seconds, chosen so the per-tick factor at a 0.05 second
# tick is 0.9: half_life = tick_s * log(0.5) / log(0.9).
ODOR_HALF_LIFE_S = 0.3289406739480292
SOUND_HALF_LIFE_S = 0.3289406739480292
DIFFUSE_RATE_PER_S = 3.0
# 6-neighbor explicit Laplacian convex-combination bound (test_fields_large_tick_stays_monotone).
MAX_DIFFUSE_COEFF = 1.0 / 6.0


def fields_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array) -> Cells:
    """Update odor and sound on the coarse grid."""
    if key is None:
        key = jax.random.key(0)
    if not native.enabled(cells, chem, key):
        return native.reference_function("signals.fields", "fields_pass")(cells, chem, key, phase)
    return native.direct(native.Operation.FIELDS, cells, chem, key, 0)
