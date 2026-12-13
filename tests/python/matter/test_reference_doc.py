"""Tests for the generated matter reference document (mail 225, slice a)."""

import importlib.util
from pathlib import Path

import pytest

from evolutionary_neural_networks.matter.chemistry import compile_catalog

pytestmark = pytest.mark.xdist_group("passes")

ROOT = Path(__file__).resolve().parents[3]
CATALOG_DIR = ROOT / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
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
    chem = compile_catalog(CATALOG_DIR)
    for name in chem.names:
        assert name in rendered, name
