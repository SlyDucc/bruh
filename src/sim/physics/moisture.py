"""Update moisture and seed water in porous ground."""

import jax

from sim import native
from sim.cells import Cells
from sim.chemistry import Chemistry


def moisture_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array) -> Cells:
    """Update moisture and seed water in porous ground."""
    if cells.moisture is None:
        return cells
    if not native.enabled(cells, chem, key):
        return native.reference_function("physics.moisture", "moisture_pass")(cells, chem, key, phase)
    return native.direct(native.Operation.MOISTURE, cells, chem, key, 0)


def hydrate_cells(
    cells: Cells, chem: Chemistry, *, steps: int = 12, ground_saturation: float = 0.0, seed: int = 0
) -> Cells:
    """Seed porous powder ground at `ground_saturation` and run `steps` capillary moisture passes."""
    if cells.moisture is None:
        return cells
    n_steps = int(steps)
    sat = float(ground_saturation)
    if n_steps <= 0 and sat <= 0.0:
        return cells
    key = jax.random.PRNGKey(int(seed))
    if not native.enabled(cells, chem, key):
        hydrate = native.reference_function("physics.moisture", "hydrate_cells")
        return hydrate(cells, chem, steps=steps, ground_saturation=ground_saturation, seed=seed)
    # The native descriptor needs static material names. Keep the numeric tables as runtime inputs.
    water = _hydrate(cells, chem.replace(names=()), chem.names, key, max(0, n_steps), sat)
    return cells.replace(moisture=water)


@jax.jit(static_argnames=("names", "steps"))
def _hydrate(cells: Cells, tables: Chemistry, names: tuple[str, ...], key: jax.Array, steps: int, saturation: float):
    chem = tables.replace(names=names)
    state = native.direct(native.Operation.HYDRATE, cells, chem, key, 0, iterations=steps, saturation=saturation)
    return state.moisture
