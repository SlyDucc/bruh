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
from evolutionary_neural_networks.matter.schema.base import (
    E_MAX,
    K_REACT,
    UNSUPPORTED_BREAK,
    UNSUPPORTED_FALL,
    UP,
    CatalogError,
)


def write_catalog(tmp_path: Path, files: dict[str, str]) -> Path:
    catalog_dir = Path(tempfile.mkdtemp(dir=tmp_path))
    for name, text in files.items():
        (catalog_dir / name).write_text(text)
    return catalog_dir


def material(
    name: str, extra: str = "", state: str = "solid", density: str = "1000.0", color: str = "[1, 2, 3]"
) -> str:
    return f'[[material]]\nname = "{name}"\ncolor = {color}\nstate = "{state}"\ndensity = {density}\n{extra}'


def air(extra: str = "") -> str:
    return material("air", extra, state="gas", density="1.0")


def compile_error(tmp_path: Path, files: dict[str, str], *parts: str) -> None:
    with pytest.raises(CatalogError) as excinfo:
        compile_catalog(write_catalog(tmp_path, files))
    message = str(excinfo.value)
    for part in parts:
        assert part in message


def test_unknown_into_field(tmp_path: Path) -> None:
    for field_name in ("break_into", "high_into", "low_into", "burn_into", "charged_into", "age_into"):
        files = {"a.toml": air() + material("water", f'{field_name} = "ghost"\n')}
        compile_error(tmp_path, files, "a.toml", "water", field_name, "ghost")


def test_tick_counts_must_fit_the_cell_counters(tmp_path: Path) -> None:
    for field_name in ("burn_ticks", "max_age"):
        for value in (-1, 256):
            files = {"a.toml": air() + material("wood", f"{field_name} = {value}\n")}
            compile_error(tmp_path, files, "a.toml", "wood", field_name, "0 to 255")
        chem = compile_catalog(write_catalog(tmp_path, {"a.toml": air() + material("wood", f"{field_name} = 255\n")}))
        assert int(getattr(chem, field_name)[1]) == 255


def test_unknown_emit_product_and_need(tmp_path: Path) -> None:
    emit = '[[material.emit]]\nproduct = "ghost"\ndirection = "any"\nrate_per_s = 1.0\n'
    compile_error(tmp_path, {"a.toml": air(emit)}, "a.toml", "air", "emit.product", "ghost")
    need_emit = '[[material.emit]]\nproduct = "air"\ndirection = "up"\nrate_per_s = 1.0\nneed = "ghost"\n'
    compile_error(tmp_path, {"a.toml": air(need_emit)}, "a.toml", "air", "emit.need", "ghost")


def test_unknown_reaction_names(tmp_path: Path) -> None:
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
    compile_error(tmp_path, {"a.toml": material("air", state="plasma", density="1.0")}, "a.toml", "air", "state")
    for color in ("[256, 0, 0]", "[1, 2]"):
        compile_error(
            tmp_path, {"a.toml": material("air", state="gas", density="1.0", color=color)}, "a.toml", "air", "color"
        )


def test_duplicate_material_name(tmp_path: Path) -> None:
    compile_error(tmp_path, {"a.toml": air() + material("air")}, "a.toml", "air", "name", "duplicate")


def test_too_many_materials(tmp_path: Path) -> None:
    records = air() + "".join(material(f"m{i}") for i in range(256))
    compile_error(tmp_path, {"a.toml": records}, "a.toml", "m255", "name", "256")


def test_too_many_emit_rules(tmp_path: Path) -> None:
    emit = '[[material.emit]]\nproduct = "air"\ndirection = "any"\nrate_per_s = 1.0\n'
    compile_error(tmp_path, {"a.toml": air(emit * 4)}, "a.toml", "air", "emit", "E_MAX")


def test_too_many_reactions_per_pair(tmp_path: Path) -> None:
    reaction = '[[reaction]]\na = "air"\nb = "water"\nprod_a = "air"\nprod_b = "water"\nrate_per_s = 1.0\n'
    text = air() + material("water") + reaction * 3
    compile_error(tmp_path, {"a.toml": text}, "a.toml", "air", "reactions", "K_REACT")


def test_records_at_every_limit_compile(tmp_path: Path) -> None:
    emit = '[[material.emit]]\nproduct = "air"\ndirection = 0\nchance_per_s = 0\nmin_light = 1.0\n'
    reaction = '[[reaction]]\na = "air"\nb = "wood"\nprod_a = "air"\nprod_b = "wood"\nrate_per_s = 0\n'
    text = air() + material("wood", "dig_steps = 255\ndig_energy = 51\nspan = 2.0\n" + emit * E_MAX, density="0.0")
    chem = compile_catalog(write_catalog(tmp_path, {"a.toml": text + reaction * K_REACT}))
    assert int(chem.dig_steps[1]) == 255 and float(chem.dig_cost[1]) == pytest.approx(0.2)
    assert int(chem.span[1]) == 2 and float(chem.diffusivity[1]) == 0.0
    assert (chem.emit_product[1] == 0).all() and (chem.emit_dir[1] == UP).all() and (chem.emit_min_light[1] == 1).all()
    assert (chem.prod_a[0, 1] == 0).all() and (chem.prod_b[0, 1] == 1).all()


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("mass", "true"),
        ("mass", '"heavy"'),
        ("span", "true"),
        ("span", "1.5"),
        ("span", "-1"),
        ("conducts", "1"),
        ("burn_into", '""'),
        ("burn_into", "3"),
        ("density", "-1.0"),
        ("dig_steps", "0"),
        ("dig_steps", "256"),
        ("dig_energy", "0"),
        ("dig_energy", "inf"),
        ("water_capacity", "1.1"),
        ("evap_rate", "-0.1"),
    ],
)
def test_bad_material_values_name_the_field(tmp_path: Path, field_name: str, value: str) -> None:
    text = "".join(line + "\n" for line in material("wood").splitlines() if not line.startswith(field_name))
    compile_error(tmp_path, {"a.toml": air() + text + f"{field_name} = {value}\n"}, "a.toml", "wood", field_name)


@pytest.mark.parametrize(
    ("field_name", "value"),
    [("direction", "4"), ("direction", "true"), ("direction", '"left"'), ("rate_per_s", "-1"), ("min_light", "1.1")],
)
def test_bad_emit_values_name_the_field(tmp_path: Path, field_name: str, value: str) -> None:
    rule = {"product": '"air"', "rate_per_s": "1.0", field_name: value}
    emit = "[[material.emit]]\n" + "".join(f"{key} = {setting}\n" for key, setting in rule.items())
    compile_error(tmp_path, {"a.toml": air(emit)}, "a.toml", "air", f"emit.{field_name}")


def test_air_must_be_first(tmp_path: Path) -> None:
    compile_error(tmp_path, {"a.toml": material("rock") + air()}, "a.toml", "rock", "name", "air")
    compile_error(tmp_path, {"a.toml": material("rock")}, "a.toml", "rock", "name", "air")


def test_good_catalog_compiles(tmp_path: Path) -> None:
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
    assert rate_to_chance(0.0, 0.05) == 0.0
    assert rate_to_chance(20.0, 0.05) == pytest.approx(1.0 - math.exp(-1.0))
    assert rate_to_chance(-5.0, 0.05) == 0.0
    assert rate_to_chance(1e9, 0.05) == pytest.approx(1.0)


def test_speed_to_cells_per_tick() -> None:
    assert speed_to_cells_per_tick(0.25, 0.25, 0.05) == pytest.approx(0.05)
    assert speed_to_cells_per_tick(1.0, 0.25, 0.05) == pytest.approx(0.2)
    assert speed_to_cells_per_tick(0.0, 0.25, 0.05) == 0.0


def test_spread_chance_monotonic_in_viscosity(tmp_path: Path) -> None:
    thin = material("thin", "viscosity = 0.001\nflammability = 20.0\n", state="liquid")
    thick = material("thick", "viscosity = 1.0\n", state="liquid")
    chem = compile_catalog(write_catalog(tmp_path, {"a.toml": air() + thin + thick}))
    assert float(chem.spread_chance[1]) > float(chem.spread_chance[2]) > 0.0
    assert float(chem.spread_chance[1]) == pytest.approx(1.0 - math.exp(-1.0), abs=1e-5)
    assert float(chem.flammability[1]) == pytest.approx(1.0 - math.exp(-1.0), abs=1e-5)


def test_transparency_range(tmp_path: Path) -> None:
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
    text = air('tags = ["empty"]\n') + material("rock")
    chem = compile_catalog(write_catalog(tmp_path, {"a.toml": text}))
    assert bool(chem.empty[0])
    assert not bool(chem.empty[1])


def test_unsupported_field_defaults_to_fall_and_validates_break_into(tmp_path: Path) -> None:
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
