"""Tests that the value tables in the configuration reference and the matter guide match the code."""

import ast
import dataclasses
import inspect
import re
from pathlib import Path

import pytest

from evolutionary_neural_networks.brains import plasticity
from evolutionary_neural_networks.brains.growing import config as growing_config
from evolutionary_neural_networks.brains.io import N_ACTIONS, BrainConfig, matter_brain_config
from evolutionary_neural_networks.matter import chemistry
from evolutionary_neural_networks.matter.agents import actions, senses
from evolutionary_neural_networks.matter.agents.bodies import BodyConfig
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.sandbox.scene import PASS_NAMES, SCENE_FORMAT_VERSION
from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES, DEFAULT_PASSES
from evolutionary_neural_networks.matter.world import WorldConfig
from evolutionary_neural_networks.viewer.sandbox.presets import AGENT_KINDS, PRESET_NAMES

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "src" / "evolutionary_neural_networks"
CONFIG_DOC = (ROOT / "docs" / "reference" / "config-and-presets.md").read_text(encoding="utf-8")
GUIDE_DOC = (ROOT / "docs" / "reference" / "matter-guide.md").read_text(encoding="utf-8")


def _section(text: str, heading: str) -> str:
    """Return the text from `heading` to the next heading line."""
    start = text.index(f"\n{heading}\n") + 1
    match = re.search(r"^#", text[start + len(heading) + 1 :], re.MULTILINE)
    end = len(text) if match is None else start + len(heading) + 1 + match.start()
    return text[start:end]


def _rows(text: str, index: int = 0) -> list[list[str]]:
    """Return the body rows of table number `index` in `text`, with cells stripped."""
    tables, current = [], []
    for line in text.splitlines():
        if line.startswith("|"):
            current.append([cell.strip() for cell in line.strip().strip("|").split("|")])
        elif current:
            tables.append(current)
            current = []
    if current:
        tables.append(current)
    return tables[index][2:]


def _value(cell: str):
    """Parse a documented value: a backticked bool, number, or name."""
    text = cell.strip("`")
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def _check(where: str, doc, code) -> None:
    """Fail with the doc row and the code value when they differ in value or type."""
    same = doc == code and isinstance(doc, bool) == isinstance(code, bool)
    assert same, f"{where}: doc says {doc!r}, code says {code!r}"


def _name(cell: str) -> str:
    return cell.strip("`")


def _field_defaults(cls) -> dict:
    """Return each dataclass field default, or the string `required` when the field has none."""
    out = {}
    for field in dataclasses.fields(cls):
        if field.default is not dataclasses.MISSING:
            out[field.name] = field.default
        elif field.default_factory is not dataclasses.MISSING:
            out[field.name] = field.default_factory()
        else:
            out[field.name] = "required"
    return out


def test_brain_tables_match_brain_config() -> None:
    """Every `BrainConfig` field has a row with its saved key, matter value, and default."""
    saved = dict(zip(BrainConfig().to_dict(), (f.name for f in dataclasses.fields(BrainConfig)), strict=True))
    matter, bare = matter_brain_config(), BrainConfig()
    seen = set()
    for heading in ("## Brain config", "### Companion fields the brain reads"):
        for row in _rows(_section(CONFIG_DOC, heading)):
            field, key, doc_matter, doc_default = _name(row[0]), _name(row[1]), _value(row[2]), _value(row[3])
            where = f"config-and-presets.md brain row `{field}`"
            assert field in {f.name for f in dataclasses.fields(BrainConfig)}, f"{where}: no such BrainConfig field"
            assert saved.get(key) == field, f"{where}: saved key {key!r} maps to {saved.get(key)!r} in code"
            _check(f"{where} matter config", doc_matter, getattr(matter, field))
            _check(f"{where} default", doc_default, getattr(bare, field))
            seen.add(field)
    missing = set(saved.values()) - seen
    assert not missing, f"config-and-presets.md has no brain row for BrainConfig fields {sorted(missing)}"


def test_brain_validation_rules_match_code() -> None:
    """The stated limits on `synapse_levels`, `init_conns`, and the mutation chances raise in code."""
    for kwargs in ({"synapse_levels": 128}, {"init_conns": 0}, {"candidates": 0}, {"mut_add_conn": 1.5}):
        with pytest.raises(ValueError):
            BrainConfig(**kwargs)
    with pytest.raises(ValueError):
        BrainConfig(synapse_slots=4)
    assert "from 0 to 127" in CONFIG_DOC and "`init_conns` and `candidates` must be at least 1" in CONFIG_DOC


def test_plasticity_constants_match_code() -> None:
    """The shared plasticity table and the growing config constants match the modules."""
    section = _section(CONFIG_DOC, "### Shared plasticity constants")
    for row in _rows(section):
        name = _name(row[0])
        _check(f"config-and-presets.md plasticity row `{name}`", _value(row[1]), getattr(plasticity, name))
    for name, number in re.findall(r"`(\w+)` (\d+\.\d+)", section.split("adds", 1)[1]):
        _check(f"config-and-presets.md growing constant `{name}`", float(number), getattr(growing_config, name))


def test_grid_config_matches_code() -> None:
    """The grid `Config` table matches the dataclass defaults."""
    code = _field_defaults(Config)
    rows = _rows(_section(CONFIG_DOC, "## Matter grid and cells"))
    assert {_name(row[0]) for row in rows} == set(code), "config-and-presets.md grid rows differ from Config fields"
    for row in rows:
        name = _name(row[0])
        doc = "required" if row[1] == "no default" else _value(row[1])
        _check(f"config-and-presets.md grid row `{name}`", doc, code[name])


def test_chemistry_scalars_match_code() -> None:
    """The compile scalars and spread rate constants match `compile_catalog` and `chemistry`."""
    defaults = {k: v.default for k, v in inspect.signature(chemistry.compile_catalog).parameters.items()}
    for row in _rows(_section(CONFIG_DOC, "## Matter chemistry scalars")):
        name = _name(row[0])
        code = defaults[name] if name in defaults else getattr(chemistry, name)
        _check(f"config-and-presets.md chemistry row `{name}`", _value(row[1]), code)


def test_world_config_matches_code() -> None:
    """The `WorldConfig` table covers every field and matches its defaults."""
    code = _field_defaults(WorldConfig)
    rows = _rows(_section(CONFIG_DOC, "## Matter world config"))
    assert {_name(row[0]) for row in rows} == set(code), "config-and-presets.md world rows differ from WorldConfig"
    for row in rows:
        name = _name(row[0])
        where = f"config-and-presets.md world row `{name}`"
        if name == "body":
            _check(where, row[1], f"`{type(code[name]).__name__}()`")
            assert code[name] == BodyConfig(), f"{where}: default body is not BodyConfig()"
        else:
            doc = "required" if row[1] == "required" else _value(row[1])
            _check(where, doc, code[name])


def test_body_config_matches_code() -> None:
    """The two-column `BodyConfig` table covers every field and matches its defaults."""
    code = _field_defaults(BodyConfig)
    documented = {}
    for row in _rows(_section(CONFIG_DOC, "### Body config defaults")):
        documented[_name(row[0])] = _value(row[1])
        if row[2] or row[3]:
            documented[_name(row[2])] = _value(row[3])
    assert set(documented) == set(code), "config-and-presets.md body rows differ from BodyConfig fields"
    for name, doc in documented.items():
        _check(f"config-and-presets.md body row `{name}`", doc, code[name])


def test_pass_order_and_rates_match_code() -> None:
    """The pass table lists the passes in `DEFAULT_PASSES` order with `DEFAULT_PASS_RATES`."""
    rows = _rows(_section(CONFIG_DOC, "### Step passes and rates"))
    assert len(rows) == len(DEFAULT_PASSES), "config-and-presets.md pass table length differs from DEFAULT_PASSES"
    for row, pass_fn, rate in zip(rows, DEFAULT_PASSES, DEFAULT_PASS_RATES, strict=True):
        name = pass_fn.__name__.removesuffix("_pass")
        where = f"config-and-presets.md pass row {row[0]}"
        _check(where + " name", _name(row[1]), name)
        _check(where + " rate", _value(row[2]), rate)
    assert str(DEFAULT_PASS_RATES) in GUIDE_DOC, f"matter-guide.md omits DEFAULT_PASS_RATES {DEFAULT_PASS_RATES}"
    assert PASS_NAMES == tuple(_name(row[1]) for row in rows), "PASS_NAMES differs from the documented pass order"


def test_senses_and_actions_match_code() -> None:
    """The senses constants and the action logit count match the code."""
    for row in _rows(_section(CONFIG_DOC, "### Senses and actions")):
        name = _name(row[0])
        _check(f"config-and-presets.md senses row `{name}`", _value(row[1]), getattr(senses, name))
    _check("N_ACTIONS in actions", 13, actions.N_ACTIONS)
    _check("N_ACTIONS in brains/io", 13, N_ACTIONS)
    assert "reads 13 logits by default" in CONFIG_DOC


def test_presets_and_agent_kinds_match_code() -> None:
    """The preset and agent kind tables list exactly the names in the code."""
    section = _section(CONFIG_DOC, "## Sandbox presets and scenes")
    presets = tuple(_name(row[0]) for row in _rows(section))
    assert presets == PRESET_NAMES, f"config-and-presets.md presets {presets} differ from PRESET_NAMES {PRESET_NAMES}"
    kinds = tuple(_name(row[0]) for row in _rows(_section(CONFIG_DOC, "### Sandbox starter agents")))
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


def test_guide_catalog_count_matches_code() -> None:
    """The guide states the shipped material count."""
    count = len(chemistry.compile_catalog().names)
    assert f"The catalog holds {count} materials" in GUIDE_DOC, f"matter-guide.md material count differs from {count}"
