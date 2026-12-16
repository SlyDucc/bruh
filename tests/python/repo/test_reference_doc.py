"""Tests for the generated matter reference document."""

import importlib.util
from pathlib import Path

from evolutionary_neural_networks.matter.chemistry import compile_catalog, load_catalog

ROOT = Path(__file__).resolve().parents[3]
GENERATOR_PATH = ROOT / "scripts" / "gen_matter_reference.py"
REFERENCE_PATH = ROOT / "docs" / "reference" / "matter-materials.md"


def _load_generator():
    """Load the generator module from its file path."""
    spec = importlib.util.spec_from_file_location("gen_matter_reference", GENERATOR_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generated_reference_is_current() -> None:
    """The committed reference matches a fresh render and lists every material."""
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
    for material, line in zip(load_catalog().materials, lines[2:], strict=True):
        row = dict(zip(header, line.strip(" |").split(" | "), strict=True))
        assert row["name"] == material.name
        assert int(row["dig_steps"]) == material.dig_steps
        assert float(row["dig_energy"]) == material.dig_energy
        assert row["dig_cost"] == format(material.dig_energy / material.dig_steps, ".6g")
        assert row["edible"] == str(material.edible).lower()
        assert row["submerges"] == str(material.submerges).lower()
