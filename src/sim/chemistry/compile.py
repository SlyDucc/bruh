"""Catalog loader and compiler: catalog records to `Chemistry` JAX arrays (ADR 0012, section 2)."""

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp

from sim.chemistry.tables import Chemistry, rate_to_chance, spread_chance
from sim.schema.base import ANY, E_MAX, K_REACT, CatalogError
from sim.schema.materials import Catalog, parse_catalog_files, resolve_catalog_files

DEFAULT_CATALOG_DIR: Path = Path(__file__).resolve().parents[1] / "catalog"
DEFAULT_HEAT_SPEEDUP = 488000.0
_INF = float("inf")


def default_catalog_dir() -> Path:
    """Return the path to the shipped matter catalog directory."""
    return DEFAULT_CATALOG_DIR


def load_catalog(dir_or_path: str | Path | None = None) -> Catalog:
    """Load and validate a catalog directory or a single TOML file.

    When `dir_or_path` is None, loads the shipped catalog at
    `DEFAULT_CATALOG_DIR`.
    """
    target = DEFAULT_CATALOG_DIR if dir_or_path is None else dir_or_path
    return parse_catalog_files(resolve_catalog_files(target))


def compile_catalog(
    path: str | Path | None = None,
    cell_size_m: float = 0.25,
    tick_s: float = 0.05,
    heat_speedup: float = DEFAULT_HEAT_SPEEDUP,
    geo_temp: float = 30.0,
    sky_temp: float = 20.0,
) -> Chemistry:
    """Compile a catalog directory or file into a Chemistry object.

    When `path` is None, compiles the shipped catalog at
    `DEFAULT_CATALOG_DIR`. `heat_speedup` is a dimensionless game speed
    for heat diffusion. `geo_temp` and `sky_temp` are geothermal and sky
    temperatures in degrees Celsius for the heat pass boundary sources.
    """
    if cell_size_m <= 0:
        raise ValueError(f"cell_size_m must be positive, got {cell_size_m}")
    if tick_s < 0:
        raise ValueError(f"tick_s must not be negative, got {tick_s}")
    if heat_speedup < 0:
        raise ValueError(f"heat_speedup must not be negative, got {heat_speedup}")
    return _compile_catalog(load_catalog(path), tick_s, cell_size_m, heat_speedup, geo_temp, sky_temp)


def _req_code(value: bool | None) -> int:
    return -1 if value is None else int(value)


def _place_reaction(
    tables: dict[str, Any], counts: list[list[int]], i: int, j: int, values: tuple[Any, ...], a: str, b: str, file: str
) -> None:
    slot = counts[i][j]
    if slot >= K_REACT:
        raise CatalogError(
            f"{file}: material '{a}': field 'reactions': more than K_REACT={K_REACT} reactions "
            f"for ordered pair ('{a}', '{b}')"
        )
    keys = ("prod_a", "prod_b", "chance", "temp_lo", "temp_hi", "charged_req", "burning_req", "one_way")
    for key, value in zip(keys, values, strict=True):
        tables[key][i][j][slot] = value
    counts[i][j] += 1


def _fill_reactions(catalog: Catalog, index: dict[str, int], tick_s: float) -> tuple[jax.Array, ...]:
    n = len(index)
    tables: dict[str, Any] = {
        "prod_a": [[[-1] * K_REACT for _ in range(n)] for _ in range(n)],
        "prod_b": [[[-1] * K_REACT for _ in range(n)] for _ in range(n)],
        "chance": [[[0.0] * K_REACT for _ in range(n)] for _ in range(n)],
        "temp_lo": [[[-_INF] * K_REACT for _ in range(n)] for _ in range(n)],
        "temp_hi": [[[_INF] * K_REACT for _ in range(n)] for _ in range(n)],
        "charged_req": [[[-1] * K_REACT for _ in range(n)] for _ in range(n)],
        "burning_req": [[[-1] * K_REACT for _ in range(n)] for _ in range(n)],
        "one_way": [[[False] * K_REACT for _ in range(n)] for _ in range(n)],
    }
    counts = [[0] * n for _ in range(n)]
    for reaction in catalog.reactions:
        a_id, b_id = index[reaction.a], index[reaction.b]
        common = (
            rate_to_chance(reaction.rate_per_s, tick_s),
            -_INF if reaction.temp_min is None else reaction.temp_min,
            _INF if reaction.temp_max is None else reaction.temp_max,
            _req_code(reaction.charged),
            _req_code(reaction.burning),
        )
        values = (index[reaction.prod_a], index[reaction.prod_b], *common, reaction.one_way)
        _place_reaction(tables, counts, a_id, b_id, values, reaction.a, reaction.b, reaction.source_file)
        if not reaction.one_way and a_id != b_id:
            mirrored = (index[reaction.prod_b], index[reaction.prod_a], *common, True)
            _place_reaction(tables, counts, b_id, a_id, mirrored, reaction.b, reaction.a, reaction.source_file)
    mirror = [[[False] * K_REACT for _ in range(n)] for _ in range(n)]
    for a in range(n):
        for b in range(n):
            for sb in range(K_REACT):
                for sa in range(K_REACT):
                    if (
                        tables["chance"][a][b][sa] > 0
                        and not tables["one_way"][a][b][sa]
                        and tables["chance"][b][a][sb] == tables["chance"][a][b][sa]
                        and tables["temp_lo"][b][a][sb] == tables["temp_lo"][a][b][sa]
                        and tables["temp_hi"][b][a][sb] == tables["temp_hi"][a][b][sa]
                        and tables["charged_req"][b][a][sb] == tables["charged_req"][a][b][sa]
                        and tables["burning_req"][b][a][sb] == tables["burning_req"][a][b][sa]
                        and tables["prod_a"][b][a][sb] == tables["prod_b"][a][b][sa]
                        and tables["prod_b"][b][a][sb] == tables["prod_a"][a][b][sa]
                    ):
                        mirror[b][a][sb] = True
    return (
        jnp.asarray(tables["prod_a"], dtype=jnp.int32),
        jnp.asarray(tables["prod_b"], dtype=jnp.int32),
        jnp.asarray(tables["chance"], dtype=jnp.float32),
        jnp.asarray(tables["temp_lo"], dtype=jnp.float32),
        jnp.asarray(tables["temp_hi"], dtype=jnp.float32),
        jnp.asarray(tables["charged_req"], dtype=jnp.int8),
        jnp.asarray(tables["burning_req"], dtype=jnp.int8),
        jnp.asarray(tables["one_way"], dtype=jnp.bool_),
        jnp.asarray(mirror, dtype=jnp.bool_),
    )


def _fill_emits(catalog: Catalog, index: dict[str, int], tick_s: float) -> tuple[jax.Array, ...]:
    n = len(index)
    product = [[-1] * E_MAX for _ in range(n)]
    direction = [[ANY] * E_MAX for _ in range(n)]
    chance = [[0.0] * E_MAX for _ in range(n)]
    need = [[-1] * E_MAX for _ in range(n)]
    need_below = [[-1] * E_MAX for _ in range(n)]
    min_light = [[0.0] * E_MAX for _ in range(n)]
    need_moist_below = [[0.0] * E_MAX for _ in range(n)]
    consume_moist_below = [[0.0] * E_MAX for _ in range(n)]
    temp_lo = [[-_INF] * E_MAX for _ in range(n)]
    temp_hi = [[_INF] * E_MAX for _ in range(n)]
    for material_id, material in enumerate(catalog.materials):
        for slot, rule in enumerate(material.emit):
            product[material_id][slot] = index[rule.product]
            direction[material_id][slot] = rule.direction
            chance[material_id][slot] = rate_to_chance(rule.rate_per_s, tick_s)
            need[material_id][slot] = -1 if rule.need is None else index[rule.need]
            need_below[material_id][slot] = -1 if rule.need_below is None else index[rule.need_below]
            min_light[material_id][slot] = rule.min_light
            need_moist_below[material_id][slot] = rule.need_moisture_below
            consume_moist_below[material_id][slot] = rule.consume_moisture_below
            temp_lo[material_id][slot] = -_INF if rule.temp_min is None else rule.temp_min
            temp_hi[material_id][slot] = _INF if rule.temp_max is None else rule.temp_max
    return (
        jnp.asarray(product, dtype=jnp.int32),
        jnp.asarray(direction, dtype=jnp.int32),
        jnp.asarray(chance, dtype=jnp.float32),
        jnp.asarray(need, dtype=jnp.int32),
        jnp.asarray(need_below, dtype=jnp.int32),
        jnp.asarray(min_light, dtype=jnp.float32),
        jnp.asarray(need_moist_below, dtype=jnp.float32),
        jnp.asarray(consume_moist_below, dtype=jnp.float32),
        jnp.asarray(temp_lo, dtype=jnp.float32),
        jnp.asarray(temp_hi, dtype=jnp.float32),
    )


def _diffusivity(material: Any) -> float:
    if material.heat_capacity > 0.0 and material.density > 0.0:
        return material.conductivity / (material.density * material.heat_capacity)
    return 0.0


def _scalar(value: float) -> jax.Array:
    return jnp.asarray(float(value), dtype=jnp.float32)


def _moisture_pair_g(materials: tuple) -> jax.Array:
    """Precompute symmetric capped harmonic-mean capillary conductance `(N, N)` for `moisture_pass`."""
    n = len(materials)
    caps = [float(m.water_capacity) for m in materials]
    wicks = [float(m.water_wicking) for m in materials]
    grid = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            w_sum = wicks[i] + wicks[j]
            if w_sum > 0.0 and caps[i] > 0.0 and caps[j] > 0.0:
                w_pair = 2.0 * wicks[i] * wicks[j] / w_sum
                grid[i][j] = min(w_pair, 0.125 * min(caps[i], caps[j]))
    return jnp.asarray(grid, dtype=jnp.float32)


def _compile_material_tables(catalog: Catalog, index: dict, tick_s: float) -> dict:
    """Return the per-material Chemistry kwargs for one catalog."""
    materials = catalog.materials

    def into(name: str | None) -> int:
        return -1 if name is None else index[name]

    def floats(getter: Any) -> jax.Array:
        return jnp.asarray([getter(m) for m in materials], dtype=jnp.float32)

    return dict(
        names=tuple(material.name for material in materials),
        color=jnp.asarray([list(m.color) for m in materials], dtype=jnp.uint8),
        state=jnp.asarray([m.state for m in materials], dtype=jnp.int8),
        density=floats(lambda m: m.density),
        mass=floats(lambda m: m.mass),
        viscosity=floats(lambda m: m.viscosity),
        hardness=floats(lambda m: m.hardness),
        dig_steps=jnp.asarray([m.dig_steps for m in materials], dtype=jnp.uint8),
        dig_cost=floats(lambda m: m.dig_energy / m.dig_steps),
        edible=jnp.asarray([m.edible for m in materials], dtype=jnp.bool_),
        submerges=jnp.asarray([m.submerges for m in materials], dtype=jnp.bool_),
        span=jnp.asarray([m.span for m in materials], dtype=jnp.int32),
        break_into=jnp.asarray([into(m.break_into) for m in materials], dtype=jnp.int32),
        unsupported=jnp.asarray([m.unsupported for m in materials], dtype=jnp.int8),
        start_temp=floats(lambda m: m.start_temp),
        conductivity=floats(lambda m: m.conductivity),
        heat_capacity=floats(lambda m: m.heat_capacity),
        transparency=floats(lambda m: min(1.0, max(0.0, m.transparency))),
        diffusivity=floats(_diffusivity),
        temp_high=floats(lambda m: _INF if m.temp_high is None else m.temp_high),
        high_into=jnp.asarray([into(m.high_into) for m in materials], dtype=jnp.int32),
        temp_low=floats(lambda m: -_INF if m.temp_low is None else m.temp_low),
        low_into=jnp.asarray([into(m.low_into) for m in materials], dtype=jnp.int32),
        flammability=jnp.asarray([rate_to_chance(m.flammability, tick_s) for m in materials], dtype=jnp.float32),
        burn_ticks=jnp.asarray([m.burn_ticks for m in materials], dtype=jnp.int32),
        burn_into=jnp.asarray([into(m.burn_into) for m in materials], dtype=jnp.int32),
        burn_heat=floats(lambda m: m.burn_heat),
        conducts=jnp.asarray([m.conducts for m in materials], dtype=jnp.bool_),
        charged_into=jnp.asarray([into(m.charged_into) for m in materials], dtype=jnp.int32),
        max_age=jnp.asarray([m.max_age for m in materials], dtype=jnp.int32),
        age_into=jnp.asarray([into(m.age_into) for m in materials], dtype=jnp.int32),
        odor=floats(lambda m: m.odor),
        energy=floats(lambda m: m.energy),
        toxicity=floats(lambda m: m.toxicity),
        damage=floats(lambda m: m.damage),
        carryable=jnp.asarray([m.carryable for m in materials], dtype=jnp.bool_),
        water_capacity=floats(lambda m: m.water_capacity),
        water_wicking=floats(lambda m: m.water_wicking),
        water_source=jnp.asarray([m.water_source for m in materials], dtype=jnp.bool_),
        evap_rate=floats(lambda m: m.evap_rate * tick_s),
        moisture_pair_g=_moisture_pair_g(materials),
        empty=jnp.asarray(["empty" in m.tags for m in materials], dtype=jnp.bool_),
        spread_chance=jnp.asarray([spread_chance(m.viscosity, tick_s) for m in materials], dtype=jnp.float32),
    )


def _compile_reaction_tables(catalog: Catalog, index: dict, tick_s: float) -> tuple[tuple, tuple]:
    """Return the `(reactions, emits)` table tuples for one catalog."""
    return _fill_reactions(catalog, index, tick_s), _fill_emits(catalog, index, tick_s)


def _compile_catalog(
    catalog: Catalog, tick_s: float, cell_size_m: float, heat_speedup: float, geo_temp: float, sky_temp: float
) -> Chemistry:
    materials = catalog.materials
    index = {material.name: i for i, material in enumerate(materials)}
    reactions, emits = _compile_reaction_tables(catalog, index, tick_s)
    return Chemistry(
        **_compile_material_tables(catalog, index, tick_s),
        prod_a=reactions[0],
        prod_b=reactions[1],
        chance=reactions[2],
        temp_lo=reactions[3],
        temp_hi=reactions[4],
        charged_req=reactions[5],
        burning_req=reactions[6],
        one_way=reactions[7],
        mirror_ok=reactions[8],
        emit_product=emits[0],
        emit_dir=emits[1],
        emit_chance=emits[2],
        emit_need=emits[3],
        emit_need_below=emits[4],
        emit_min_light=emits[5],
        emit_need_moisture_below=emits[6],
        emit_consume_moisture_below=emits[7],
        emit_temp_lo=emits[8],
        emit_temp_hi=emits[9],
        tick_s=_scalar(tick_s),
        cell_size_m=_scalar(cell_size_m),
        heat_speedup=_scalar(heat_speedup),
        geo_temp=_scalar(geo_temp),
        sky_temp=_scalar(sky_temp),
    )
