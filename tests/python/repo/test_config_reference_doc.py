"""Tests that the generated blocks and the hand-written tables of the configuration docs match the code."""

import dataclasses
import importlib.util
import re
from pathlib import Path

import pytest

from evolutionary_neural_networks.brains.growing import config as growing_config
from evolutionary_neural_networks.brains.io import BrainConfig
from evolutionary_neural_networks.matter.agents.bodies import BodyConfig
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.sandbox.scene import PASS_NAMES, SCENE_FORMAT_VERSION
from evolutionary_neural_networks.matter.step import DEFAULT_PASSES
from evolutionary_neural_networks.matter.world import WorldConfig
from evolutionary_neural_networks.viewer.sandbox.presets import AGENT_KINDS, PRESET_NAMES

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "src" / "evolutionary_neural_networks"
GENERATOR_PATH = ROOT / "scripts" / "gen_config_reference.py"
CONFIG_PATH = ROOT / "docs" / "reference" / "config-and-presets.md"
CONFIG_DOC = CONFIG_PATH.read_text(encoding="utf-8")
GUIDE_DOC = (ROOT / "docs" / "reference" / "matter-guide.md").read_text(encoding="utf-8")


def _load_generator():
    """Load the generator module from its file path."""
    spec = importlib.util.spec_from_file_location("gen_config_reference", GENERATOR_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GENERATOR = _load_generator()
CONFIG_BLOCKS = GENERATOR.DOCS[CONFIG_PATH]


def _block(text: str, name: str) -> str:
    """Return the text of the first generated block `name` in `text`."""
    return text.split(f"<!-- generated:begin {name} -->", 1)[1].split(f"<!-- generated:end {name} -->", 1)[0]


def _section(text: str, heading: str) -> str:
    """Return the text from `heading` to the next heading line."""
    start = text.index(f"\n{heading}\n") + 1
    match = re.search(r"^#", text[start + len(heading) + 1 :], re.MULTILINE)
    end = len(text) if match is None else start + len(heading) + 1 + match.start()
    return text[start:end]


def _names(text: str) -> tuple[str, ...]:
    """Return the first cell of each body row of the first table in `text`, with no backticks."""
    rows = text.split("\n|", 1)[1].split("\n\n", 1)[0].splitlines()
    return tuple(row.strip("|").split("|")[0].strip(" `") for row in rows[2:])


def test_generated_blocks_are_current() -> None:
    """The generator `--check` mode finds no stale block in the committed documents."""
    assert GENERATOR.main(["--check"]) == 0


def test_render_repairs_a_stale_value_and_a_stale_row() -> None:
    """A wrong value and a row for no field both render back to the committed text."""
    row = "| `max_agents` | 4 |"
    assert row in CONFIG_DOC
    stale = CONFIG_DOC.replace(row, "| `no_such_field` | 1 | Stale |\n| `max_agents` | 5 |")
    assert GENERATOR.render_doc(stale, CONFIG_BLOCKS) == CONFIG_DOC


def test_render_adds_a_missing_row_with_an_empty_note() -> None:
    """A field with no row gets a row with its value and an empty last cell; other rows keep their prose."""
    row = next(line for line in CONFIG_DOC.splitlines() if line.startswith("| `physics_ticks` |"))
    rendered = GENERATOR.render_doc(CONFIG_DOC.replace(row + "\n", ""), CONFIG_BLOCKS)
    assert rendered == CONFIG_DOC.replace(row, "| `physics_ticks` | 4 | |")


def test_render_keeps_an_escaped_pipe_in_a_note() -> None:
    """A note with an escaped pipe stays one cell and renders back unchanged."""
    row = next(line for line in CONFIG_DOC.splitlines() if line.startswith("| `physics_ticks` |"))
    escaped = CONFIG_DOC.replace(row, "| `physics_ticks` | 4 | Ticks per step, `a \\| b` |")
    assert GENERATOR.render_doc(escaped, CONFIG_BLOCKS) == escaped


def test_render_rejects_unknown_and_missing_blocks() -> None:
    """A block name with no renderer, or a renderer with no block, raises instead of passing silently."""
    with pytest.raises(ValueError, match="unknown \\['no-such-block'\\]"):
        GENERATOR.render_doc(
            CONFIG_DOC + "<!-- generated:begin no-such-block --><!-- generated:end no-such-block -->", CONFIG_BLOCKS
        )
    with pytest.raises(ValueError, match="missing \\['pass-table'\\]"):
        GENERATOR.render_doc(CONFIG_DOC.replace("generated:begin pass-table", "begin pass-table"), CONFIG_BLOCKS)


@pytest.mark.parametrize(
    ("block", "cls"),
    [("grid-config", Config), ("world-config", WorldConfig), ("body-config", BodyConfig)],
)
def test_matter_blocks_list_every_field_default(block: str, cls: type) -> None:
    """Each field and its default are in the block. This check does not use the generator field list."""
    text = _block(CONFIG_DOC, block)
    for field in dataclasses.fields(cls):
        if field.default is dataclasses.MISSING:
            assert f"| `{field.name}` | " in text, f"{block} has no row for `{field.name}`"
        else:
            cell = f"`{field.default}`" if isinstance(field.default, bool | None) else repr(field.default)
            assert f"| `{field.name}` | {cell} |" in text, f"{block} row `{field.name}` differs from {cell}"


def test_brain_blocks_list_every_field() -> None:
    """The two brain tables together hold one row for each `BrainConfig` field."""
    rows = _names(_block(CONFIG_DOC, "brain-config")) + _names(_block(CONFIG_DOC, "brain-companion"))
    assert sorted(rows) == sorted(f.name for f in dataclasses.fields(BrainConfig))


def test_brain_validation_rules_match_code() -> None:
    """The stated limits on `synapse_levels`, `init_conns`, and the mutation chances raise in code."""
    for kwargs in ({"synapse_levels": 128}, {"init_conns": 0}, {"candidates": 0}, {"mut_add_conn": 1.5}):
        with pytest.raises(ValueError):
            BrainConfig(**kwargs)
    with pytest.raises(ValueError):
        BrainConfig(synapse_slots=4)
    assert "from 0 to 127" in CONFIG_DOC and "`init_conns` and `candidates` must be at least 1" in CONFIG_DOC


def test_growing_constants_match_code() -> None:
    """The growing config constants in the plasticity section match the module."""
    section = _section(CONFIG_DOC, "### Shared plasticity constants")
    constants = re.findall(r"`(\w+)` (\d+\.\d+)", section.split("adds", 1)[1])
    assert constants, "config-and-presets.md names no growing config constant"
    for name, number in constants:
        assert float(number) == getattr(growing_config, name), f"growing constant `{name}`: doc says {number}"


def test_pass_names_match_default_passes() -> None:
    """The sandbox `PASS_NAMES` follow `DEFAULT_PASSES`, the order that the generated pass table shows."""
    assert PASS_NAMES == tuple(pass_fn.__name__.removesuffix("_pass") for pass_fn in DEFAULT_PASSES)


def test_presets_and_agent_kinds_match_code() -> None:
    """The preset and agent kind tables list exactly the names in the code."""
    section = _section(CONFIG_DOC, "## Sandbox presets and scenes")
    presets = _names(section)
    assert presets == PRESET_NAMES, f"config-and-presets.md presets {presets} differ from PRESET_NAMES {PRESET_NAMES}"
    kinds = _names(_section(CONFIG_DOC, "### Sandbox starter agents"))
    assert kinds == AGENT_KINDS, f"config-and-presets.md agent kinds {kinds} differ from AGENT_KINDS {AGENT_KINDS}"
    assert f"format version {SCENE_FORMAT_VERSION} " in CONFIG_DOC, "scene format version differs from the code"


def test_guide_code_references_resolve() -> None:
    """Every `file.py:name` reference in the matter guide names a real definition."""
    refs = re.findall(r"`((?:[\w/]+/)?\w+\.py):(\w+)`", GUIDE_DOC)
    assert refs, "matter-guide.md holds no code references"
    for path, name in refs:
        files = [f for f in PACKAGE.rglob("*.py") if str(f).endswith("/" + path)]
        assert files, f"matter-guide.md reference `{path}:{name}`: no such file"
        pattern = re.compile(rf"^(?:def|class) {name}\b|^{name}\b\s*[:=]", re.MULTILINE)
        found = any(pattern.search(f.read_text(encoding="utf-8")) for f in files)
        assert found, f"matter-guide.md reference `{path}:{name}`: no such definition"
