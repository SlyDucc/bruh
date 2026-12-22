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

from dataclasses import dataclass, field

import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.biology.life import stagger_ages
from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.physics.moisture import hydrate_cells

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


@dataclass
class _Terrain:
    """Mutable terrain state threaded through the placement helpers."""

    size_x: int
    size_y: int
    size_z: int
    ids: dict
    material: np.ndarray
    burn: np.ndarray
    top: np.ndarray
    pond_mask: np.ndarray
    pond_top: np.ndarray
    occupied: set = field(default_factory=set)

    def interior(self, x: int, y: int, z: int) -> bool:
        return 1 <= x < self.size_x - 1 and 1 <= y < self.size_y - 1 and 1 <= z < self.size_z - 1

    def surface_y(self, x: int, z: int) -> int:
        return int(self.top[x, z]) + 1

    def land_columns(self) -> list[tuple[int, int]]:
        return [(x, z) for x in range(1, self.size_x - 1) for z in range(1, self.size_z - 1)]

    def pond_distance(self, x: int, z: int) -> int:
        if not self.pond_mask.any():
            return 99
        pond_xs, pond_zs = np.nonzero(self.pond_mask)
        return int(np.max(np.maximum(np.abs(pond_xs - x), np.abs(pond_zs - z)).min(), 0))

    def bank_columns(self, max_dist: int) -> list[tuple[int, int]]:
        return [
            (x, z)
            for x, z in self.land_columns()
            if not self.pond_mask[x, z] and (x, z) not in self.occupied and self.pond_distance(x, z) <= max_dist
        ]

    def interior_cols(self) -> int:
        return max(1, (self.size_x - 2) * (self.size_z - 2))


def _pond_center(rng: np.random.Generator, radius: int, size: int) -> int:
    """Draw one pond center coordinate, relaxing the edge margin on tiny grids."""
    lo, hi = radius + 2, size - 2 - radius
    if hi <= lo:
        lo, hi = max(1, radius), size - radius
    return int(rng.integers(lo, hi))


def _smooth_heights(rng: np.random.Generator, size_x: int, size_z: int, lo: int, hi: int) -> np.ndarray:
    """Return a smooth `(X, Z)` integer heightfield in `[lo, hi]` from a 3x3 coarse grid."""
    knots = rng.uniform(lo, hi + 1, size=(3, 3))
    xs, zs = np.linspace(0, 2, size_x), np.linspace(0, 2, size_z)
    x0, z0 = np.minimum(np.floor(xs).astype(int), 1), np.minimum(np.floor(zs).astype(int), 1)
    fx, fz = (xs - x0)[:, None], (zs - z0)[None, :]
    row0 = knots[x0][:, z0] * (1 - fx) + knots[x0 + 1][:, z0] * fx
    row1 = knots[x0][:, z0 + 1] * (1 - fx) + knots[x0 + 1][:, z0 + 1] * fx
    return np.clip(np.floor(row0 * (1 - fz) + row1 * fz), lo, hi).astype(np.int64)


def _min_neighbor8(arr: np.ndarray, **pad_kwargs) -> np.ndarray:
    """Return the 3x3 neighborhood minimum of `arr` with `np.pad` boundary options."""
    p = np.pad(arr, 1, **pad_kwargs)
    h, w = arr.shape
    return np.minimum.reduce([p[1 + dx : 1 + dx + h, 1 + dz : 1 + dz + w] for dx in (-1, 0, 1) for dz in (-1, 0, 1)])


def _clamp_slopes(top: np.ndarray, lo: int, hi: int) -> None:
    """Clamp interior column heights in place so every 8-neighbor differs by at most 1."""
    inner = np.maximum(top[1:-1, 1:-1], lo)
    for _ in range(max(1, hi - lo + 1)):
        nxt = np.minimum(inner, _min_neighbor8(inner, mode="edge") + 1)
        if np.array_equal(nxt, inner):
            break
        inner = nxt
    top[1:-1, 1:-1] = inner


def _shore_distances(pond_mask: np.ndarray) -> np.ndarray:
    """Return Chebyshev distance inside `pond_mask` to the nearest non-pond column."""
    dist = np.where(pond_mask, 99, 0).astype(np.int64)
    while True:
        nxt = np.where(pond_mask, np.minimum(dist, _min_neighbor8(dist, constant_values=0) + 1), 0)
        if np.array_equal(nxt, dist):
            return dist
        dist = nxt


def build_ecosystem_cells(grid: Config, chem: Chemistry, seed: int) -> Cells:
    """Build one seeded ecosystem world on `grid` from `chem`.

    Heightfield soil, a carved pond, clay and rock, a sand dune, a
    wood cluster with a fire pocket and oil near the pond, and plant
    columns with seed and fruit nearby. Degrades on small grids and
    never overwrites the shell or a cell above water. The placement
    helpers draw from one `rng` in a fixed sequence (see the ecosystem golden test).
    """
    rng = np.random.default_rng(int(seed))
    ids = {
        name: material_id(chem, name)
        for name in ("air", "soil", "rock", "clay", "water", "sand", "plant", "seed", "fruit", "wood", "fire", "oil")
    }
    base = initial_cells(grid, chem)
    material = np.asarray(base.material, dtype=np.uint8).copy()
    top_hi = max(1, grid.size_y - 4)
    top_lo = min(3, top_hi)
    t = _Terrain(
        size_x=grid.size_x,
        size_y=grid.size_y,
        size_z=grid.size_z,
        ids=ids,
        material=material,
        burn=np.zeros(material.shape, dtype=np.uint8),
        top=_smooth_heights(rng, grid.size_x, grid.size_z, top_lo, top_hi),
        pond_mask=np.zeros((grid.size_x, grid.size_z), dtype=bool),
        pond_top=np.zeros((grid.size_x, grid.size_z), dtype=np.int64),
    )
    _carve_pond(t, rng, top_lo, top_hi)
    outcrop_spots = _place_clay_rock(t, rng)
    _place_sand_dune(t, rng, outcrop_spots)
    wood_set = _place_wood_cluster(t, rng)
    _place_fire_pocket(t, rng, chem, wood_set)
    _place_vegetation(t, rng, wood_set)
    temp = chem.start_temp[jnp.asarray(t.material, jnp.uint8)].astype(jnp.bfloat16)
    built = base.replace(material=jnp.asarray(t.material, jnp.uint8), temp=temp, burn=jnp.asarray(t.burn, jnp.uint8))
    hydrated = hydrate_cells(built, chem, steps=16, ground_saturation=0.35, seed=int(seed))
    return stagger_ages(hydrated, chem, int(seed))


def _carve_pond(t: _Terrain, rng: np.random.Generator, top_lo: int, top_hi: int) -> None:
    """Fill slope-clamped soil, then carve a level-surface bowl pond."""
    radius_x = int(rng.integers(max(1, t.size_x // 6), max(2, t.size_x // 4) + 1))
    radius_z = int(rng.integers(max(1, t.size_z // 6), max(2, t.size_z // 4) + 1))
    radius_x = max(1, min(radius_x, max(1, (t.size_x - 5) // 2)))
    radius_z = max(1, min(radius_z, max(1, (t.size_z - 5) // 2)))
    center_x = _pond_center(rng, radius_x, t.size_x)
    center_z = _pond_center(rng, radius_z, t.size_z)
    pond_depth = int(rng.integers(2, 4))
    for x, z in t.land_columns():
        if ((x - center_x) / radius_x) ** 2 + ((z - center_z) / radius_z) ** 2 <= 1.0:
            t.pond_mask[x, z] = True
    water_top = top_lo
    for x, z in t.land_columns():
        if t.pond_mask[x, z] or t.pond_distance(x, z) == 1:
            t.top[x, z] = water_top
    _clamp_slopes(t.top, water_top, top_hi)
    for x, z in t.land_columns():
        t.material[x, 1 : int(t.top[x, z]) + 1, z] = t.ids["soil"]
    shore_dist = _shore_distances(t.pond_mask)
    for x, z in t.land_columns():
        if not t.pond_mask[x, z]:
            continue
        t.pond_top[x, z] = water_top
        depth = min(pond_depth, int(shore_dist[x, z]))
        water_bot = max(1, water_top - depth + 1)
        if water_bot > 1 and rng.random() < 0.5:
            t.material[x, water_bot - 1, z] = t.ids["rock"] if rng.random() < 0.5 else t.ids["clay"]
        t.material[x, water_bot : water_top + 1, z] = t.ids["water"]
        t.material[x, water_top + 1 : t.size_y - 1, z] = t.ids["air"]


def _place_clay_rock(t: _Terrain, rng: np.random.Generator) -> list[tuple[int, int]]:
    """Place clay bank pockets and rock outcrops; return the outcrop spots."""
    for x, z in t.land_columns():
        if t.pond_mask[x, z] or t.pond_distance(x, z) != 1:
            continue
        if rng.random() < 0.5:
            t.material[x, int(t.top[x, z]), z] = t.ids["clay"]
    outcrop_spots = [
        (x, z)
        for x, z in t.land_columns()
        if 2 <= x <= t.size_x - 3 and 2 <= z <= t.size_z - 3 and not t.pond_mask[x, z]
    ]
    for x, z in _pick(rng, outcrop_spots, max(1, len(outcrop_spots) // 12)):
        t.material[x, int(t.top[x, z]), z] = t.ids["rock"]
    return outcrop_spots


def _place_sand_dune(t: _Terrain, rng: np.random.Generator, outcrop_spots: list[tuple[int, int]]) -> None:
    """Place a small sand mound on a land column away from the pond."""
    dune_spots = [(x, z) for x, z in outcrop_spots if t.pond_distance(x, z) >= 2]
    for x, z in _pick(rng, dune_spots, 1):
        t.occupied.add((x, z))
        for dx, dz in ((0, 0), (1, 0), (0, 1)):
            nx, nz = x + dx, z + dz
            y = t.surface_y(nx, nz) if t.interior(nx, t.surface_y(nx, nz), nz) and not t.pond_mask[nx, nz] else -1
            if y > 0:
                t.material[nx, y, nz] = t.ids["sand"]
                t.occupied.add((nx, nz))
        if t.interior(x, t.surface_y(x, z) + 1, z):
            t.material[x, t.surface_y(x, z) + 1, z] = t.ids["sand"]


def _place_wood_cluster(t: _Terrain, rng: np.random.Generator) -> set[tuple[int, int]]:
    """Place the wood cluster near the pond bank, on the surface."""
    wood_count = int(np.clip(round(t.interior_cols() * 0.014), 2, 12))
    wood_cells: list[tuple[int, int]] = []
    for max_dist in (2, 3, 99):
        wood_cells = _pick(rng, t.bank_columns(max_dist), wood_count)
        if wood_cells:
            break
    wood_set = set(wood_cells)
    for index, (x, z) in enumerate(wood_cells):
        y = t.surface_y(x, z)
        if not t.interior(x, y, z):
            continue
        t.material[x, y, z] = t.ids["wood"]
        t.occupied.add((x, z))
        if index % 3 == 2 and t.interior(x, y + 1, z):
            t.material[x, y + 1, z] = t.ids["wood"]
    return wood_set


def _near_any(x: int, z: int, targets: set[tuple[int, int]]) -> bool:
    """Return whether a 4-neighbor of `(x, z)` is in `targets`."""
    return any((x + dx, z + dz) in targets for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)))


def _fire_spots(t: _Terrain, wood_set: set[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return fire spots near wood and one cell back from water, preferring grounded neighbors."""
    spots: list[tuple[int, int]] = []
    for x, z in t.land_columns():
        if t.pond_mask[x, z] or (x, z) in t.occupied:
            continue
        if _near_any(x, z, wood_set) and 2 <= t.pond_distance(x, z) <= 3 and t.interior(x, t.surface_y(x, z), z):
            spots.append((x, z))
    if not spots:
        spots = [
            (x, z)
            for x, z in t.land_columns()
            if not t.pond_mask[x, z]
            and (x, z) not in t.occupied
            and _near_any(x, z, wood_set)
            and t.interior(x, t.surface_y(x, z), z)
        ]
    grounded = [
        (x, z)
        for x, z in spots
        if any(
            (x + dx, z + dz) in wood_set and t.surface_y(x + dx, z + dz) == t.surface_y(x, z)
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1))
        )
    ]
    return grounded or spots


def _place_fire_pocket(t: _Terrain, rng: np.random.Generator, chem: Chemistry, wood_set: set) -> None:
    """Place fire next to the wood, ground its overhang, then oil the pond."""
    fire_cells = _pick(rng, _fire_spots(t, wood_set), 2 if t.interior_cols() >= 200 else 1)
    fire_burn = min(int(np.asarray(chem.burn_ticks)[t.ids["fire"]]), 255)
    cluster_set = set(wood_set)
    for x, z in fire_cells:
        y = t.surface_y(x, z)
        t.material[x, y, z] = t.ids["fire"]
        t.burn[x, y, z] = fire_burn
        t.occupied.add((x, z))
        if t.interior(x, y + 1, z):
            t.material[x, y + 1, z] = t.ids["wood"]
            wood_set.add((x, z))
            posts = [
                (x + dx, z + dz)
                for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1))
                if (x + dx, z + dz) in cluster_set
                and t.surface_y(x + dx, z + dz) == y
                and t.interior(x + dx, y + 1, z + dz)
                and t.material[x + dx, y + 1, z + dz] == t.ids["air"]
            ]
            if posts:
                wx, wz = posts[0]
                t.material[wx, y + 1, wz] = t.ids["wood"]
    _place_oil(t, rng, fire_cells)


def _place_oil(t: _Terrain, rng: np.random.Generator, fire_cells: list[tuple[int, int]]) -> None:
    """Place oil on the pond surface adjacent to fire, else nearest pond cell."""
    oil_placed = 0
    for x, z in fire_cells:
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, nz = x + dx, z + dz
            if 0 <= nx < t.size_x and 0 <= nz < t.size_z and t.pond_mask[nx, nz] and t.pond_top[nx, nz] >= 1:
                t.material[nx, int(t.pond_top[nx, nz]), nz] = t.ids["oil"]
                oil_placed += 1
                break
    if oil_placed == 0 and fire_cells and t.pond_mask.any():
        fx, fz = fire_cells[0]
        pond_cols = [(int(x), int(z)) for x, z in zip(*np.nonzero(t.pond_mask), strict=True)]
        nearest = min(max(abs(x - fx), abs(z - fz)) for x, z in pond_cols)
        choices = [(x, z) for x, z in pond_cols if max(abs(x - fx), abs(z - fz)) == nearest]
        nx, nz = choices[int(rng.integers(0, len(choices)))]
        if t.pond_top[nx, nz] >= 1:
            t.material[nx, int(t.pond_top[nx, nz]), nz] = t.ids["oil"]


def _near_target(x: int, z: int, targets: set[tuple[int, int]]) -> bool:
    """Return whether any target lies within Chebyshev distance two."""
    return any(max(abs(x - tx), abs(z - tz)) <= 2 for tx, tz in targets)


def _scatter_spots(t: _Terrain) -> list[tuple[int, int]]:
    """Return unoccupied land columns near the pond with an interior surface."""
    return [
        (x, z)
        for x, z in t.land_columns()
        if not t.pond_mask[x, z]
        and (x, z) not in t.occupied
        and t.pond_distance(x, z) <= 5
        and t.interior(x, t.surface_y(x, z), z)
    ]


def _soil_bank_columns(t: _Terrain, max_dist: int) -> list[tuple[int, int]]:
    """Return unoccupied bank columns whose surface cell is soil."""
    return [(x, z) for x, z in t.bank_columns(max_dist) if t.material[x, int(t.top[x, z]), z] == t.ids["soil"]]


def _place_vegetation(t: _Terrain, rng: np.random.Generator, wood_set: set) -> None:
    """Place plant columns near the pond, then scatter seed and fruit nearby."""
    plant_count = int(np.clip(round(t.interior_cols() * 0.018), 2, 16))
    plant_spots: list[tuple[int, int]] = []
    for max_dist in (3, 5, 99):
        plant_spots = _pick(rng, _soil_bank_columns(t, max_dist), plant_count)
        if plant_spots:
            break
    if wood_set and not any(_near_target(x, z, wood_set) for x, z in plant_spots):
        near_wood = [
            (x, z) for x, z in _soil_bank_columns(t, 99) if (x, z) not in plant_spots and _near_target(x, z, wood_set)
        ]
        plant_spots = plant_spots + _pick(rng, near_wood, 1)
    for x, z in plant_spots:
        height = int(rng.integers(1, 4))
        for y in range(t.surface_y(x, z), t.surface_y(x, z) + height):
            if t.interior(x, y, z):
                t.material[x, y, z] = t.ids["plant"]
        t.occupied.add((x, z))
    scatter_spots = _scatter_spots(t)
    for x, z in _pick(rng, scatter_spots, max(2, plant_count // 2)):
        t.material[x, t.surface_y(x, z), z] = t.ids["seed"]
        t.occupied.add((x, z))
    fruit_done = 0
    for x, z in _pick(rng, scatter_spots, plant_count):
        if (x, z) in t.occupied:
            continue
        t.material[x, t.surface_y(x, z), z] = t.ids["fruit"]
        t.occupied.add((x, z))
        fruit_done += 1
        if fruit_done >= max(1, plant_count // 3):
            break
