"""Tests for the shipped matter catalog (ADR 0012, slice 1)."""

import ast
import math
import re
from pathlib import Path

import jax.numpy as jnp
import pytest

from evolutionary_neural_networks.matter.chemistry import (
    DEFAULT_CATALOG_DIR,
    compile_catalog,
    default_catalog_dir,
    load_catalog,
)
from evolutionary_neural_networks.matter.schema.base import (
    GAS,
    LIQUID,
    POWDER,
    SOLID,
    UNSUPPORTED_BREAK,
    UNSUPPORTED_FALL,
)

EXPECTED_NAMES = (
    "air",
    "bedrock",
    "fire",
    "smoke",
    "ash",
    "rock",
    "sand",
    "soil",
    "clay",
    "mud",
    "brick",
    "glass",
    "seed",
    "plant",
    "fruit",
    "rot",
    "wood",
    "metal",
    "chargedmetal",
    "water",
    "ice",
    "steam",
    "vapor",
    "oil",
)


def idx(chem: object, name: str) -> int:
    """Return the material id for a name in a compiled catalog."""
    return chem.names.index(name)  # type: ignore[attr-defined]


def test_shipped_catalog_names_and_order() -> None:
    """The shipped catalog has 24 materials in sorted-file order, air first."""
    chem = compile_catalog()
    assert chem.names == EXPECTED_NAMES
    assert chem.names[0] == "air"
    assert len(chem.names) == 24


def test_shipped_catalog_shapes_and_dtypes() -> None:
    """Compiled arrays have the expected shapes and dtypes."""
    chem = compile_catalog()
    n = len(chem.names)
    assert chem.color.shape == (n, 3)
    assert chem.color.dtype == jnp.uint8
    assert chem.state.dtype == jnp.int8
    assert chem.density.dtype == jnp.float32
    assert chem.prod_a.shape == (n, n, 2)
    assert chem.chance.shape == (n, n, 2)
    assert chem.emit_product.shape == (n, 3)
    assert chem.emit_chance.shape == (n, 3)
    assert chem.heat_capacity.shape == (n,) and chem.heat_capacity.dtype == jnp.float32
    assert chem.transparency.shape == (n,) and chem.transparency.dtype == jnp.float32
    assert chem.diffusivity.shape == (n,) and chem.diffusivity.dtype == jnp.float32
    assert chem.empty.shape == (n,) and chem.empty.dtype == jnp.bool_


def test_shipped_catalog_states_and_densities() -> None:
    """States and density ordering are physically consistent."""
    chem = compile_catalog()
    assert int(chem.state[idx(chem, "rock")]) == SOLID
    assert int(chem.state[idx(chem, "sand")]) == POWDER
    assert int(chem.state[idx(chem, "water")]) == LIQUID
    assert int(chem.state[idx(chem, "air")]) == GAS
    assert float(chem.density[idx(chem, "water")]) > float(chem.density[idx(chem, "oil")])
    assert float(chem.density[idx(chem, "oil")]) > float(chem.density[idx(chem, "steam")])
    assert float(chem.density[idx(chem, "bedrock")]) == 5000.0
    gas_d = {n: float(chem.density[idx(chem, n)]) for n in ("steam", "smoke", "fire", "air")}
    assert gas_d["steam"] == pytest.approx(0.6) and gas_d["smoke"] == pytest.approx(1.0)
    assert gas_d["air"] == pytest.approx(1.2)
    assert gas_d["steam"] < gas_d["smoke"] < gas_d["air"] < float(chem.density[idx(chem, "oil")])
    assert gas_d["fire"] < gas_d["air"]
    liquid_d = [float(chem.density[idx(chem, n)]) for n in ("water", "oil", "mud")]
    assert max(gas_d.values()) < min(liquid_d)


def test_shipped_catalog_phase_and_fire_fields() -> None:
    """Phase thresholds, fire data, and seed energy are consistent."""
    chem = compile_catalog()
    water, ice, steam = idx(chem, "water"), idx(chem, "ice"), idx(chem, "steam")
    fire, smoke = idx(chem, "fire"), idx(chem, "smoke")
    assert float(chem.temp_low[water]) == 0.0 and int(chem.low_into[water]) == ice
    assert float(chem.temp_high[water]) == 100.0 and int(chem.high_into[water]) == steam
    assert float(chem.temp_high[ice]) == 0.0 and int(chem.high_into[ice]) == water
    assert float(chem.temp_low[steam]) == 100.0 and int(chem.low_into[steam]) == water
    vapor = idx(chem, "vapor")
    assert int(chem.state[vapor]) == GAS
    assert float(chem.density[vapor]) == pytest.approx(0.7)
    assert float(chem.temp_low[vapor]) == 23.0 and int(chem.low_into[vapor]) == water
    assert float(chem.start_temp[fire]) == 800.0
    assert int(chem.burn_ticks[fire]) == 20
    assert int(chem.burn_into[fire]) == smoke
    assert float(chem.burn_heat[fire]) == 400.0
    assert float(chem.burn_heat[idx(chem, "oil")]) == 150.0
    assert float(chem.energy[idx(chem, "seed")]) == 40.0
    assert bool(chem.carryable[idx(chem, "seed")])
    assert float(chem.energy[idx(chem, "soil")]) == 0.0


def test_shipped_catalog_reactions_and_sentinels() -> None:
    """Shipped reactions compile as documented, with -1 and inf sentinels."""
    chem = compile_catalog()
    fire, water, oil, ash = idx(chem, "fire"), idx(chem, "water"), idx(chem, "oil"), idx(chem, "ash")
    steam, smoke, mud = idx(chem, "steam"), idx(chem, "smoke"), idx(chem, "mud")
    assert float(chem.chance[fire, water, 0]) > 0.0
    assert int(chem.prod_a[fire, water, 0]) == steam
    assert int(chem.prod_b[fire, water, 0]) == steam
    assert bool(chem.one_way[fire, water, 0])
    assert float(chem.chance[water, fire, 0]) == 0.0
    assert int(chem.prod_a[fire, oil, 0]) == smoke
    assert int(chem.prod_b[fire, oil, 0]) == ash
    assert int(chem.prod_a[ash, water, 0]) == mud
    assert int(chem.prod_b[ash, water, 0]) == water
    air, vapor = idx(chem, "air"), idx(chem, "vapor")
    assert float(chem.chance[water, air, 0]) > 0.0
    assert int(chem.prod_a[water, air, 0]) == air
    assert int(chem.prod_b[water, air, 0]) == vapor
    assert float(chem.temp_lo[water, air, 0]) == 25.0
    assert bool(chem.one_way[water, air, 0])
    assert int((chem.chance > 0).sum()) == 8
    bedrock = idx(chem, "bedrock")
    assert int(chem.break_into[bedrock]) == -1
    assert math.isinf(float(chem.temp_high[bedrock]))
    assert math.isinf(float(chem.temp_low[bedrock]))
    oil_chance = float(chem.flammability[oil])
    assert oil_chance == pytest.approx(1.0 - math.exp(-0.5 * 0.05), abs=1e-6)
    assert oil_chance < 0.5


def test_shipped_catalog_heat_and_light_fields() -> None:
    """Heat capacity, transparency, and diffusivity match the catalog values."""
    chem = compile_catalog()
    water = idx(chem, "water")
    assert float(chem.heat_capacity[water]) == 4200.0
    assert float(chem.transparency[idx(chem, "air")]) == pytest.approx(1.0)
    assert float(chem.transparency[water]) == pytest.approx(0.8)
    assert float(chem.transparency[idx(chem, "rock")]) == 0.0
    expected = 0.6 / (1000.0 * 4200.0)
    assert float(chem.diffusivity[water]) == pytest.approx(expected, rel=1e-5)
    assert float(chem.diffusivity[idx(chem, "air")]) == pytest.approx(0.026 / (1.2 * 1000.0), rel=1e-5)


def test_shipped_catalog_empty_mask() -> None:
    """Only air is empty in the shipped catalog."""
    chem = compile_catalog()
    assert bool(chem.empty[idx(chem, "air")])
    for name in chem.names[1:]:
        assert not bool(chem.empty[idx(chem, name)]), name


def test_compile_scalars_and_defaults() -> None:
    """tick, cell, speedup, geo, and sky scalars store the compile parameters."""
    chem = compile_catalog()
    assert chem.tick_s.shape == () and chem.tick_s.dtype == jnp.float32
    assert float(chem.tick_s) == pytest.approx(0.05)
    assert float(chem.cell_size_m) == pytest.approx(0.25)
    assert float(chem.geo_temp) == pytest.approx(30.0)
    assert float(chem.sky_temp) == pytest.approx(20.0)
    assert float(chem.heat_speedup) == pytest.approx(488000.0)
    custom = compile_catalog(tick_s=0.02, cell_size_m=0.5, heat_speedup=1000.0, geo_temp=35.0, sky_temp=15.0)
    assert float(custom.tick_s) == pytest.approx(0.02)
    assert float(custom.cell_size_m) == pytest.approx(0.5)
    assert float(custom.heat_speedup) == pytest.approx(1000.0)
    assert float(custom.geo_temp) == pytest.approx(35.0)
    assert float(custom.sky_temp) == pytest.approx(15.0)


def test_shipped_catalog_mirror_ok() -> None:
    """`mirror_ok` is true only on reverse slots of two-way reactions."""
    chem = compile_catalog()
    n = len(chem.names)
    assert chem.mirror_ok.shape == (n, n, 2)
    assert chem.mirror_ok.dtype == jnp.bool_
    fire, water, oil, ash = idx(chem, "fire"), idx(chem, "water"), idx(chem, "oil"), idx(chem, "ash")
    # Two-way reactions: listed (fire, oil) and (ash, water). The mirrored
    # reverse slots mirror them, so mirror_ok is true there.
    assert bool(chem.mirror_ok[oil, fire, 0])
    assert bool(chem.mirror_ok[water, ash, 0])
    # The listed slots do not mirror the mirrored reverse slots, because
    # those slots carry one_way true.
    assert not bool(chem.mirror_ok[fire, oil, 0])
    assert not bool(chem.mirror_ok[ash, water, 0])
    # One-way fire+water: no slot mirrors in either direction.
    assert not bool(chem.mirror_ok[water, fire, 0])
    assert not bool(chem.mirror_ok[fire, water, 0])
    # Empty slots never mirror.
    assert not bool(chem.mirror_ok[oil, fire, 1])
    assert not bool(chem.mirror_ok[water, fire, 1])
    assert not bool(chem.mirror_ok[idx(chem, "bedrock"), idx(chem, "rock")].any())
    # Only the two mirrored reverse slots of the shipped two-way reactions.
    assert int(chem.mirror_ok.sum()) == 2


def test_shipped_catalog_unsupported_policies() -> None:
    """Wood, brick, and glass break; the other named solids fall intact."""
    chem = compile_catalog()
    assert chem.unsupported.shape == (len(chem.names),)
    assert chem.unsupported.dtype == jnp.int8
    for name in ("wood", "brick", "glass"):
        assert int(chem.unsupported[idx(chem, name)]) == UNSUPPORTED_BREAK, name
    for name in ("rock", "metal", "chargedmetal", "ice", "plant", "fruit", "bedrock"):
        assert int(chem.unsupported[idx(chem, name)]) == UNSUPPORTED_FALL, name


_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCAN_ROOTS = ("src", "tests", "scripts", "experiments")
_EVOLVE_ALLOWLIST = frozenset(
    {
        "experiments/evolve/comm.py",
        "experiments/evolve/stage1.py",
        "experiments/evolve/stage2.py",
        "experiments/evolve/stage3.py",
        "experiments/evolve/stage4.py",
        "experiments/evolve/stage4_stepup.py",
    }
)
_MANUAL_CATALOG_RE = re.compile(r"""["']matter["']\s*/\s*["']catalog["']""")


def _assigns_catalog_dir(source: str) -> bool:
    """Return True if a module defines a local `CATALOG_DIR` constant."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == "CATALOG_DIR" for t in node.targets):
                return True
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == "CATALOG_DIR":
                return True
    return False


def test_default_catalog_dir_and_implicit_loaders() -> None:
    """`default_catalog_dir()`, `load_catalog()`, and `compile_catalog()` match explicit paths."""
    catalog_dir = default_catalog_dir()
    assert catalog_dir == DEFAULT_CATALOG_DIR
    assert catalog_dir.is_dir()
    assert any(catalog_dir.glob("*.toml"))
    assert load_catalog() == load_catalog(catalog_dir)
    default_chem = compile_catalog()
    explicit_chem = compile_catalog(catalog_dir)
    assert default_chem.names == explicit_chem.names
    assert bool((default_chem.color == explicit_chem.color).all())


def test_no_duplicated_catalog_dir_paths() -> None:
    """No Python module outside the frozen evolve allowlist hardcodes the catalog path."""
    offenders: list[str] = []
    for root_name in _SCAN_ROOTS:
        root = _REPO_ROOT / root_name
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.py")):
            rel = path.relative_to(_REPO_ROOT).as_posix()
            if rel in _EVOLVE_ALLOWLIST or rel == "tests/python/matter/test_catalog.py":
                continue
            text = path.read_text(encoding="utf-8")
            if _assigns_catalog_dir(text) or _MANUAL_CATALOG_RE.search(text):
                offenders.append(rel)
    assert offenders == [], f"Use matter.chemistry.default_catalog_dir()/compile_catalog() instead: {offenders}"
