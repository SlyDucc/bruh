"""Expose the Sim ecosystem and its catalog lookup to scenarios and the viewer."""

from evolutionary_neural_networks.sim_adapter.cells import Cells, Config
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry
from evolutionary_neural_networks.sim_adapter.generation import generate_world

__all__ = ["build_ecosystem_cells", "material_id"]


def material_id(chem: Chemistry, name: str) -> int:
    """Return the catalog id for `name`, raising a clear error if it is missing."""
    try:
        return chem.names.index(name)
    except ValueError:
        raise ValueError(f"material {name!r} is not in the catalog ({', '.join(chem.names)})") from None


def build_ecosystem_cells(grid: Config, chem: Chemistry, seed: int) -> Cells:
    """Build the seeded ecosystem used by the viewer and the physics gates."""
    return generate_world(grid, chem, seed, preset="ecosystem").cells
