"""Schema validation and conversion tests for the matter catalog."""

import math
import tempfile
from pathlib import Path

import pytest

from evolutionary_neural_networks.matter.chemistry import (
    compile_catalog,
    rate_to_chance,
    speed_to_cells_per_tick,
)
from evolutionary_neural_networks.matter.schema import UNSUPPORTED_BREAK, UNSUPPORTED_FALL, CatalogError

pytestmark = pytest.mark.xdist_group("passes")


def write_catalog(tmp_path: Path, files: dict[str, str]) -> Path:
    """Write TOML text files into a temp catalog directory."""
    catalog_dir = Path(tempfile.mkdtemp(dir=tmp_path))
    for name, text in files.items():
        (catalog_dir / name).write_text(text)
    return catalog_dir


def material(
    name: str, extra: str = "", state: str = "solid", density: str = "1000.0", color: str = "[1, 2, 3]"
) -> str:
    """Build one minimal material TOML record with valid required fields."""
    return f'[[material]]\nname = "{name}"\ncolor = {color}\nstate = "{state}"\ndensity = {density}\n{extra}'


def air(extra: str = "") -> str:
    """Build a minimal valid air record."""
    return material("air", extra, state="gas", density="1.0")


def compile_error(tmp_path: Path, files: dict[str, str], *parts: str) -> None:
    """Assert compilation fails with every part in the error message."""
    with pytest.raises(CatalogError) as excinfo:
        compile_catalog(write_catalog(tmp_path, files))
    message = str(excinfo.value)
    for part in parts:
        assert part in message


def test_unknown_into_field(tmp_path: Path) -> None:
    """Each into field rejects an unknown material name."""
    for field_name in ("break_into", "high_into", "low_into", "burn_into", "charged_into", "age_into"):
        files = {"a.toml": air() + material("water", f'{field_name} = "ghost"\n')}
        compile_error(tmp_path, files, "a.toml", "water", field_name, "ghost")


def test_unknown_emit_product_and_need(tmp_path: Path) -> None:
    """Emit rules reject an unknown product and an unknown need."""
    emit = '[[material.emit]]\nproduct = "ghost"\ndirection = "any"\nrate_per_s = 1.0\n'
    compile_error(tmp_path, {"a.toml": air(emit)}, "a.toml", "air", "emit.product", "ghost")
    need_emit = '[[material.emit]]\nproduct = "air"\ndirection = "up"\nrate_per_s = 1.0\nneed = "ghost"\n'
    compile_error(tmp_path, {"a.toml": air(need_emit)}, "a.toml", "air", "emit.need", "ghost")


def test_unknown_reaction_names(tmp_path: Path) -> None:
    """Each reaction name field rejects an unknown material name."""
    base = {"a": '"air"', "b": '"water"', "prod_a": '"steam"', "prod_b": '"steam"'}
    for field_name in ("a", "b", "prod_a", "prod_b"):
        values = dict(base)
        values[field_name] = '"ghost"'
        reaction = (
            f"[[reaction]]\na = {values['a']}\nb = {values['b']}\n"
            f"prod_a = {values['prod_a']}\nprod_b = {values['prod_b']}\nrate_per_s = 1.0\n"
        )
        text = air() + material("water") + material("steam", state="gas", density="1.0") + reaction
        compile_error(tmp_path, {"a.toml": text}, "a.toml", field_name, "ghost")


def test_missing_required_field(tmp_path: Path) -> None:
    """Each required field fails when it is absent."""
    lines = {
        "name": 'name = "air"\n',
        "color": "color = [1, 2, 3]\n",
        "state": 'state = "gas"\n',
        "density": "density = 1.0\n",
    }
    for field_name in lines:
        body = "".join(text for key, text in lines.items() if key != field_name)
        compile_error(tmp_path, {"a.toml": "[[material]]\n" + body}, "a.toml", field_name, "missing")


def test_bad_state_and_bad_color(tmp_path: Path) -> None:
    """A bad state string and a bad color each fail validation."""
    compile_error(tmp_path, {"a.toml": material("air", state="plasma", density="1.0")}, "a.toml", "air", "state")
    for color in ("[256, 0, 0]", "[1, 2]"):
        compile_error(
            tmp_path, {"a.toml": material("air", state="gas", density="1.0", color=color)}, "a.toml", "air", "color"
        )


def test_duplicate_material_name(tmp_path: Path) -> None:
    """A duplicate material name fails validation."""
    compile_error(tmp_path, {"a.toml": air() + material("air")}, "a.toml", "air", "name", "duplicate")


def test_too_many_materials(tmp_path: Path) -> None:
    """More than 256 materials fails validation."""
    records = air() + "".join(material(f"m{i}") for i in range(256))
    compile_error(tmp_path, {"a.toml": records}, "a.toml", "m255", "name", "256")


def test_too_many_emit_rules(tmp_path: Path) -> None:
    """More than 3 emit rules for one material fails validation."""
    emit = '[[material.emit]]\nproduct = "air"\ndirection = "any"\nrate_per_s = 1.0\n'
    compile_error(tmp_path, {"a.toml": air(emit * 4)}, "a.toml", "air", "emit", "E_MAX")


def test_too_many_reactions_per_pair(tmp_path: Path) -> None:
    """More than 2 reactions for one ordered pair fails validation."""
    reaction = '[[reaction]]\na = "air"\nb = "water"\nprod_a = "air"\nprod_b = "water"\nrate_per_s = 1.0\n'
    text = air() + material("water") + reaction * 3
    compile_error(tmp_path, {"a.toml": text}, "a.toml", "air", "reactions", "K_REACT")


def test_air_must_be_first(tmp_path: Path) -> None:
    """Air not first, and air missing, both fail validation."""
    compile_error(tmp_path, {"a.toml": material("rock") + air()}, "a.toml", "rock", "name", "air")
    compile_error(tmp_path, {"a.toml": material("rock")}, "a.toml", "rock", "name", "air")


def test_good_catalog_compiles(tmp_path: Path) -> None:
    """A small good catalog compiles with ids, shapes, and sentinels."""
    water_extra = 'viscosity = 0.001\ntemp_high = 100.0\nhigh_into = "steam"\ntemp_low = 0.0\nlow_into = "ice"\n'
    ice_extra = 'temp_high = 0.0\nhigh_into = "water"\n'
    reaction = (
        '[[reaction]]\na = "air"\nb = "water"\nprod_a = "steam"\nprod_b = "steam"\n'
        "rate_per_s = 2.0\ntemp_min = 10.0\ncharged = true\n"
    )
    text = air() + material("water", water_extra, state="liquid") + material("steam", state="gas", density="1.0")
    text += material("ice", ice_extra) + reaction
    chem = compile_catalog(write_catalog(tmp_path, {"a.toml": text}))
    assert chem.names == ("air", "water", "steam", "ice")
    assert chem.names.index("air") == 0
    assert chem.color.shape == (4, 3)
    assert chem.density.shape == (4,)
    assert chem.prod_a.shape == (4, 4, 2)
    assert chem.emit_product.shape == (4, 3)
    assert int(chem.break_into[0]) == -1
    assert math.isinf(float(chem.temp_high[0]))
    assert math.isinf(float(chem.temp_low[0]))
    assert int(chem.high_into[1]) == 2
    assert int(chem.low_into[1]) == 3
    assert int(chem.high_into[3]) == 1
    assert (chem.emit_product == -1).all()
    assert int(chem.prod_a[0, 2, 0]) == -1
    assert float(chem.chance[0, 2, 0]) == 0.0
    assert float(chem.chance[0, 1, 0]) > 0.0
    assert float(chem.temp_lo[0, 1, 0]) == 10.0
    assert math.isinf(float(chem.temp_hi[0, 1, 0]))
    assert int(chem.charged_req[0, 1, 0]) == 1
    assert int(chem.burning_req[0, 1, 0]) == -1
    assert float(chem.chance[1, 0, 0]) > 0.0


def test_rate_to_chance_known_values() -> None:
    """Rate conversion matches 1 - exp(-rate * tick) with clipping."""
    assert rate_to_chance(0.0, 0.05) == 0.0
    assert rate_to_chance(20.0, 0.05) == pytest.approx(1.0 - math.exp(-1.0))
    assert rate_to_chance(-5.0, 0.05) == 0.0
    assert rate_to_chance(1e9, 0.05) == pytest.approx(1.0)


def test_speed_to_cells_per_tick() -> None:
    """Speed conversion matches speed * tick / cell size."""
    assert speed_to_cells_per_tick(0.25, 0.25, 0.05) == pytest.approx(0.05)
    assert speed_to_cells_per_tick(1.0, 0.25, 0.05) == pytest.approx(0.2)
    assert speed_to_cells_per_tick(0.0, 0.25, 0.05) == 0.0


def test_spread_chance_monotonic_in_viscosity(tmp_path: Path) -> None:
    """Spread chance falls as viscosity rises, and flammability converts."""
    thin = material("thin", "viscosity = 0.001\nflammability = 20.0\n", state="liquid")
    thick = material("thick", "viscosity = 1.0\n", state="liquid")
    chem = compile_catalog(write_catalog(tmp_path, {"a.toml": air() + thin + thick}))
    assert float(chem.spread_chance[1]) > float(chem.spread_chance[2]) > 0.0
    assert float(chem.spread_chance[1]) == pytest.approx(1.0 - math.exp(-1.0), abs=1e-5)
    assert float(chem.flammability[1]) == pytest.approx(1.0 - math.exp(-1.0), abs=1e-5)


def test_transparency_range(tmp_path: Path) -> None:
    """Transparency above 1 or below 0 fails, naming file, material, and field."""
    compile_error(tmp_path, {"a.toml": air("transparency = 1.5\n")}, "a.toml", "air", "transparency")
    compile_error(tmp_path, {"a.toml": air("transparency = -0.1\n")}, "a.toml", "air", "transparency")


def test_heat_capacity_and_transparency_defaults(tmp_path: Path) -> None:
    """Omitted heat fields default to 1000.0 and 0.0, and diffusivity is zero at zero heat capacity."""
    zero_hc = material("zero", "conductivity = 1.0\nheat_capacity = 0.0\n")
    good = material("good", "conductivity = 2.0\n")
    catalog = write_catalog(tmp_path, {"a.toml": air() + good + zero_hc})
    chem = compile_catalog(catalog)
    assert float(chem.heat_capacity[0]) == 1000.0
    assert float(chem.transparency[0]) == 0.0
    assert float(chem.diffusivity[1]) == pytest.approx(2.0 / (1000.0 * 1000.0), rel=1e-5)
    assert float(chem.diffusivity[2]) == 0.0


def test_empty_tag_compiles_to_mask(tmp_path: Path) -> None:
    """A material tagged empty sets its mask entry; untagged materials stay false."""
    text = air('tags = ["empty"]\n') + material("rock")
    chem = compile_catalog(write_catalog(tmp_path, {"a.toml": text}))
    assert bool(chem.empty[0])
    assert not bool(chem.empty[1])


def test_unsupported_field_defaults_to_fall_and_validates_break_into(tmp_path: Path) -> None:
    """Omitted unsupported falls; break needs break_into; unknown values fail."""
    chem = compile_catalog(write_catalog(tmp_path, {"a.toml": air() + material("rock")}))
    assert chem.unsupported.shape == (2,)
    assert int(chem.unsupported[0]) == UNSUPPORTED_FALL
    assert int(chem.unsupported[chem.names.index("rock")]) == UNSUPPORTED_FALL
    text = air() + material("wood", 'unsupported = "break"\nbreak_into = "ash"\n') + material("ash")
    chem = compile_catalog(write_catalog(tmp_path, {"a.toml": text}))
    assert int(chem.unsupported[chem.names.index("wood")]) == UNSUPPORTED_BREAK
    compile_error(
        tmp_path,
        {"a.toml": air() + material("wood", 'unsupported = "break"\n')},
        "a.toml",
        "wood",
        "unsupported",
        "unsupported='break' requires break_into",
    )
    unknown = air() + material("wood", 'unsupported = "explode"\nbreak_into = "ash"\n') + material("ash")
    compile_error(tmp_path, {"a.toml": unknown}, "a.toml", "wood", "unsupported", "explode")
