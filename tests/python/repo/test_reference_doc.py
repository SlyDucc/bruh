"""Tests for the generated matter reference document."""

import importlib.util
from pathlib import Path

from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog

ROOT = Path(__file__).resolve().parents[3]
GENERATOR_PATH = ROOT / "scripts" / "gen_matter_reference.py"
REFERENCE_PATH = ROOT / "docs" / "reference" / "matter-materials.md"


def _load_generator():
    spec = importlib.util.spec_from_file_location("gen_matter_reference", GENERATOR_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generated_reference_is_current() -> None:
    generator = _load_generator()
    rendered = generator.render()
    assert REFERENCE_PATH.read_bytes() == rendered.encode("utf-8")
    chem = compile_catalog()
    for name in chem.names:
        assert name in rendered, name


def test_survival_properties_match_catalog() -> None:
    """Check the generated columns independently of the generator's field list."""
    text = REFERENCE_PATH.read_text()
    lines = text[text.index("| id | name |") :].split("\n\n", 1)[0].splitlines()
    header = lines[0].strip(" |").split(" | ")
    for field in ("dig_energy", "dig_steps", "dig_cost", "edible", "submerges"):
        assert field in header and f"| `{field}` |" in text
    chem = compile_catalog()
    for i, (name, line) in enumerate(zip(chem.names, lines[2:], strict=True)):
        row = dict(zip(header, line.strip(" |").split(" | "), strict=True))
        assert row["name"] == name
        assert int(row["dig_steps"]) == int(chem.dig_steps[i])
        assert row["dig_energy"] == format(float(chem.dig_cost[i]) * int(chem.dig_steps[i]), ".6g")
        assert row["dig_cost"] == format(float(chem.dig_cost[i]), ".6g")
        assert row["edible"] == str(bool(chem.edible[i])).lower()
        assert row["submerges"] == str(bool(chem.submerges[i])).lower()


def test_reference_lists_every_active_reaction_in_input_order() -> None:
    chem = compile_catalog()
    text = REFERENCE_PATH.read_text()
    table = text[text.index("| a | b | slot |") :].split("\n\n", 1)[0]
    rows = [line.strip(" |").split(" | ") for line in table.splitlines()[2:]]
    assert [(a, b, int(slot)) for a, b, slot, *_ in rows] == [
        (chem.names[i], chem.names[j], slot) for i, j, slot in (chem.chance > 0).nonzero().tolist()
    ]
