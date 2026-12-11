"""Seeded ecosystem terrain for the matter world (ADR 0012, section 11).

`build_ecosystem_cells` builds one deterministic world per seed. It
starts from `initial_cells`, then fills a low-frequency heightfield,
carves a pond, and places a sand dune, vegetation, a wood cluster,
and a fire pocket near the pond. The same generator feeds the viewer
demo terrain and the Gates 1 to 4 runner, so both see one ecosystem.

Materials are picked by catalog name through `material_id`, the one
lookup helper in this module. It raises a clear error on a missing
name, as in `viewer/matter_sim.py`. The generator works from an
8 by 8 by 8 grid up to the default 32 by 16 by 32 grid. Small grids
get smaller features, and placement never writes outside the
interior or above a water cell.

The soil floor is at least three cells thick (`y = 1..3`) away from
the pond. This keeps the viewer pond contract: thick soil under the
bank and open air above every water cell at tick zero. Rock appears
as surface outcrops and as pond basin lining instead of a base row,
so the three soil rows stay intact. Fire cells carry their catalog
`burn_ticks`, and every cell starts at its material start
temperature, as in `initial_cells`.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry

__all__ = ["build_ecosystem_cells", "material_id"]


def material_id(chem: Chemistry, name: str) -> int:
    """Return the catalog id for `name`, raising a clear error if it is missing."""
    try:
        return chem.names.index(name)
    except ValueError:
        raise ValueError(f"material {name!r} is not in the catalog ({', '.join(chem.names)})") from None


def _pick(rng: np.random.Generator, candidates: list[tuple[int, int]], count: int) -> list[tuple[int, int]]:
    """Pick up to `count` distinct seeded candidates in seeded order."""
    if count <= 0 or not candidates:
        return []
    order = rng.permutation(len(candidates))
    return [candidates[int(i)] for i in order[:count]]


def build_ecosystem_cells(grid: Config, chem: Chemistry, seed: int) -> Cells:
    """Build one seeded ecosystem world on `grid` from `chem`.

    Features: heightfield soil with rock outcrops and clay pond-bank
    pockets, a carved pond with open air above, a sand dune, plant
    columns with seed and fruit near the pond, a wood cluster near
    the pond, and a fire pocket next to the wood (with a solid wood cell
    directly above each fire cell when interior, and a plant column
    within two cells of the wood cluster when available) with oil on the
    pond surface nearby. Placement degrades gracefully on small
    grids and never overwrites the shell or a cell above water.
    """
    size_x, size_y, size_z = grid.size_x, grid.size_y, grid.size_z
    rng = np.random.default_rng(int(seed))
    ids = {
        name: material_id(chem, name)
        for name in ("air", "soil", "rock", "clay", "water", "sand", "plant", "seed", "fruit", "wood", "fire", "oil")
    }
    base = initial_cells(grid, chem)
    material = np.asarray(base.material, dtype=np.uint8).copy()
    burn = np.zeros(material.shape, dtype=np.uint8)

    def interior(x: int, y: int, z: int) -> bool:
        return 1 <= x < size_x - 1 and 1 <= y < size_y - 1 and 1 <= z < size_z - 1

    # Low-frequency heightfield: a seeded 3 by 3 coarse map of floor
    # heights. The floor top is at least y=3 where the grid allows it,
    # so the soil under the bank stays three cells thick.
    top_hi = max(1, size_y - 4)
    top_lo = min(3, top_hi)
    coarse = rng.integers(top_lo, top_hi + 1, size=(3, 3))
    top = np.zeros((size_x, size_z), dtype=np.int64)
    for x in range(1, size_x - 1):
        for z in range(1, size_z - 1):
            top[x, z] = coarse[min(2, x * 3 // size_x), min(2, z * 3 // size_z)]
            material[x, 1 : int(top[x, z]) + 1, z] = ids["soil"]

    def surface_y(x: int, z: int) -> int:
        return int(top[x, z]) + 1

    def land_columns() -> list[tuple[int, int]]:
        return [(x, z) for x in range(1, size_x - 1) for z in range(1, size_z - 1)]

    # Carved pond. The center and radii stay at least two cells from
    # the interior edge, so the pond never reaches the x=1 column and
    # the bank keeps its full soil thickness.
    pond_mask = np.zeros((size_x, size_z), dtype=bool)
    pond_top = np.zeros((size_x, size_z), dtype=np.int64)
    radius_x = int(rng.integers(max(1, size_x // 6), max(2, size_x // 4) + 1))
    radius_z = int(rng.integers(max(1, size_z // 6), max(2, size_z // 4) + 1))
    radius_x = max(1, min(radius_x, max(1, (size_x - 5) // 2)))
    radius_z = max(1, min(radius_z, max(1, (size_z - 5) // 2)))

    def _center(radius: int, size: int) -> int:
        lo, hi = radius + 2, size - 2 - radius
        if hi <= lo:  # tiny grid: relax the two-cell edge margin
            lo, hi = max(1, radius), size - radius
        return int(rng.integers(lo, hi))

    center_x = _center(radius_x, size_x)
    center_z = _center(radius_z, size_z)
    pond_depth = int(rng.integers(2, 4))
    for x in range(1, size_x - 1):
        for z in range(1, size_z - 1):
            if ((x - center_x) / radius_x) ** 2 + ((z - center_z) / radius_z) ** 2 <= 1.0:
                pond_mask[x, z] = True
    for x, z in land_columns():
        if not pond_mask[x, z]:
            continue
        water_top = int(top[x, z]) - 1
        if water_top < 1:
            pond_mask[x, z] = False
            continue
        pond_top[x, z] = water_top
        water_bot = max(1, water_top - pond_depth + 1)
        if water_bot > 1 and rng.random() < 0.5:
            material[x, water_bot - 1, z] = ids["rock"] if rng.random() < 0.5 else ids["clay"]
        material[x, water_bot : water_top + 1, z] = ids["water"]
        material[x, water_top + 1 : size_y - 1, z] = ids["air"]

    def pond_distance(x: int, z: int) -> int:
        if not pond_mask.any():
            return 99
        pond_xs, pond_zs = np.nonzero(pond_mask)
        return int(np.max(np.maximum(np.abs(pond_xs - x), np.abs(pond_zs - z)).min(), 0))

    # Clay pockets along the pond bank, and rock outcrops set back
    # from the interior edge so the x=1 and z=1 columns keep soil.
    for x, z in land_columns():
        if pond_mask[x, z] or pond_distance(x, z) != 1:
            continue
        if rng.random() < 0.5:
            material[x, int(top[x, z]), z] = ids["clay"]
    outcrop_spots = [
        (x, z) for x, z in land_columns() if 2 <= x <= size_x - 3 and 2 <= z <= size_z - 3 and not pond_mask[x, z]
    ]
    for x, z in _pick(rng, outcrop_spots, max(1, len(outcrop_spots) // 12)):
        material[x, int(top[x, z]), z] = ids["rock"]

    occupied: set[tuple[int, int]] = set()

    # Sand dune: a small mound on a land column away from the pond,
    # sitting on the soil so gravity settling shows at once.
    dune_spots = [(x, z) for x, z in outcrop_spots if pond_distance(x, z) >= 2]
    for x, z in _pick(rng, dune_spots, 1):
        occupied.add((x, z))
        for dx, dz in ((0, 0), (1, 0), (0, 1)):
            nx, nz = x + dx, z + dz
            y = surface_y(nx, nz) if interior(nx, surface_y(nx, nz), nz) and not pond_mask[nx, nz] else -1
            if y > 0:
                material[nx, y, nz] = ids["sand"]
                occupied.add((nx, nz))
        if interior(x, surface_y(x, z) + 1, z):
            material[x, surface_y(x, z) + 1, z] = ids["sand"]

    interior_cols = max(1, (size_x - 2) * (size_z - 2))

    # Wood cluster near the pond bank, on the surface.
    def bank_columns(max_dist: int) -> list[tuple[int, int]]:
        return [
            (x, z)
            for x, z in land_columns()
            if not pond_mask[x, z] and (x, z) not in occupied and pond_distance(x, z) <= max_dist
        ]

    wood_count = int(np.clip(round(interior_cols * 0.014), 2, 12))
    wood_cells: list[tuple[int, int]] = []
    for max_dist in (2, 3, 99):
        wood_cells = _pick(rng, bank_columns(max_dist), wood_count)
        if wood_cells:
            break
    wood_set = set(wood_cells)
    for index, (x, z) in enumerate(wood_cells):
        y = surface_y(x, z)
        if not interior(x, y, z):
            continue
        material[x, y, z] = ids["wood"]
        occupied.add((x, z))
        if index % 3 == 2 and interior(x, y + 1, z):
            material[x, y + 1, z] = ids["wood"]

    # Fire pocket next to the wood and near the pond, with oil on
    # the adjacent pond surface. Fire gets its catalog burn ticks.
    fire_spots: list[tuple[int, int]] = []
    for x, z in land_columns():
        if pond_mask[x, z] or (x, z) in occupied:
            continue
        near_wood = any((x + dx, z + dz) in wood_set for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)))
        if near_wood and pond_distance(x, z) <= 2 and interior(x, surface_y(x, z), z):
            fire_spots.append((x, z))
    if not fire_spots:
        fire_spots = [
            (x, z)
            for x, z in land_columns()
            if not pond_mask[x, z]
            and (x, z) not in occupied
            and any((x + dx, z + dz) in wood_set for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)))
            and interior(x, surface_y(x, z), z)
        ]
    # Prefer fire spots with a same-height wood neighbor to ground the
    # overhang post (brief 181); fall back to all spots when none qualify.
    grounded_spots = [
        (x, z)
        for x, z in fire_spots
        if any(
            (x + dx, z + dz) in wood_set and surface_y(x + dx, z + dz) == surface_y(x, z)
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1))
        )
    ]
    if grounded_spots:
        fire_spots = grounded_spots
    fire_cells = _pick(rng, fire_spots, 2 if interior_cols >= 200 else 1)
    fire_burn = min(int(np.asarray(chem.burn_ticks)[ids["fire"]]), 255)
    cluster_set = set(wood_set)
    for x, z in fire_cells:
        y = surface_y(x, z)
        material[x, y, z] = ids["fire"]
        burn[x, y, z] = fire_burn
        occupied.add((x, z))
        if interior(x, y + 1, z):
            material[x, y + 1, z] = ids["wood"]
            wood_set.add((x, z))
            # Ground the overhang on a post atop one adjacent cluster column
            # at the same surface height, so the support pass keeps it.
            posts = [
                (x + dx, z + dz)
                for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1))
                if (x + dx, z + dz) in cluster_set
                and surface_y(x + dx, z + dz) == y
                and interior(x + dx, y + 1, z + dz)
                and material[x + dx, y + 1, z + dz] == ids["air"]
            ]
            if posts:
                wx, wz = posts[0]
                material[wx, y + 1, wz] = ids["wood"]
    oil_placed = 0
    for x, z in fire_cells:
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, nz = x + dx, z + dz
            if 0 <= nx < size_x and 0 <= nz < size_z and pond_mask[nx, nz] and pond_top[nx, nz] >= 1:
                material[nx, int(pond_top[nx, nz]), nz] = ids["oil"]
                oil_placed += 1
                break
    if oil_placed == 0 and fire_cells and pond_mask.any():
        fx, fz = fire_cells[0]
        pond_cols = [(int(x), int(z)) for x, z in zip(*np.nonzero(pond_mask), strict=True)]
        nearest = min(max(abs(x - fx), abs(z - fz)) for x, z in pond_cols)
        choices = [(x, z) for x, z in pond_cols if max(abs(x - fx), abs(z - fz)) == nearest]
        nx, nz = choices[int(rng.integers(0, len(choices)))]
        if pond_top[nx, nz] >= 1:
            material[nx, int(pond_top[nx, nz]), nz] = ids["oil"]

    # Vegetation near the pond: plant columns, then seed and fruit
    # scattered on the soil surface nearby. On the default grid
    # this holds well over 15 edible cells for Gate 3 recovery.
    plant_count = int(np.clip(round(interior_cols * 0.018), 2, 16))
    plant_spots: list[tuple[int, int]] = []
    for max_dist in (3, 5, 99):
        plant_spots = _pick(rng, bank_columns(max_dist), plant_count)
        if plant_spots:
            break
    if wood_set and not any(max(abs(x - wx), abs(z - wz)) <= 2 for x, z in plant_spots for wx, wz in wood_set):
        near_wood = [
            (x, z)
            for x, z in bank_columns(99)
            if (x, z) not in plant_spots and any(max(abs(x - wx), abs(z - wz)) <= 2 for wx, wz in wood_set)
        ]
        plant_spots = plant_spots + _pick(rng, near_wood, 1)
    plant_set = set(plant_spots)
    for x, z in plant_spots:
        height = int(rng.integers(1, 4))
        for y in range(surface_y(x, z), surface_y(x, z) + height):
            if interior(x, y, z):
                material[x, y, z] = ids["plant"]
        occupied.add((x, z))
    scatter_spots = [
        (x, z)
        for x, z in land_columns()
        if not pond_mask[x, z]
        and (x, z) not in occupied
        and pond_distance(x, z) <= 5
        and interior(x, surface_y(x, z), z)
    ]
    for x, z in _pick(rng, scatter_spots, max(2, plant_count // 2)):
        material[x, surface_y(x, z), z] = ids["seed"]
        occupied.add((x, z))
    fruit_done = 0
    for x, z in _pick(rng, scatter_spots, plant_count):
        if (x, z) in occupied:
            continue
        material[x, surface_y(x, z), z] = ids["fruit"]
        occupied.add((x, z))
        fruit_done += 1
        if fruit_done >= max(1, plant_count // 3):
            break
    _ = plant_set, wood_set

    temp = chem.start_temp[jnp.asarray(material, jnp.uint8)].astype(jnp.bfloat16)
    return base.replace(material=jnp.asarray(material, jnp.uint8), temp=temp, burn=jnp.asarray(burn, jnp.uint8))
