"""Generate the value blocks of the configuration reference and the matter guide from the code.

A generated block is the text between a `<!-- generated:begin NAME -->` marker and the
`<!-- generated:end NAME -->` marker that follows it. The script changes only that text:

    python scripts/gen_config_reference.py            # write the blocks
    python scripts/gen_config_reference.py --check    # exit 1 when a block is stale

The last column of a table with a `Meaning`, `Rule`, or `Use` header is prose. The script keeps
the prose that the document holds for each row, and leaves the cell empty for a new row.
"""

from __future__ import annotations

import argparse
import difflib
import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_helper(name: str):
    """Load one helper module from the scripts folder beside this file."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


try:
    import _config_ref_blocks as blocks
except ImportError:
    blocks = _load_helper("_config_ref_blocks")

# Each document with generated blocks, and the renderer for each block name.
DOCS: dict[Path, dict[str, blocks.Renderer]] = {
    ROOT / "docs" / "reference" / "config-and-presets.md": blocks.CONFIG_BLOCKS,
    ROOT / "docs" / "reference" / "matter-guide.md": blocks.GUIDE_BLOCKS,
}
BLOCK = re.compile(r"(<!-- generated:begin ([\w-]+) -->)(.*?)(<!-- generated:end \2 -->)", re.DOTALL)
# A table cell border: a `|` with no backslash before it, so prose can hold an escaped `\|`.
CELL_BORDER = re.compile(r"(?<!\\)\|")


def _notes(body: str) -> dict[str, str]:
    """Return the last cell of each table row in a block, keyed by the first cell with no backticks.

    A cell can hold an escaped pipe (`\\|`); only a pipe with no backslash before it ends a cell.
    """
    notes = {}
    for line in body.splitlines():
        if line.startswith("|"):
            cells = [cell.strip() for cell in CELL_BORDER.split(line.strip()[1:-1])]
            notes[cells[0].strip("`")] = cells[-1]
    return notes


def render_doc(text: str, renderers: dict[str, blocks.Renderer]) -> str:
    """Return `text` with each generated block rendered again from the code.

    Raises `ValueError` when a block name has no renderer or a renderer has no block in `text`.
    """
    found = {match.group(2) for match in BLOCK.finditer(text)}
    if found != set(renderers):
        unknown, missing = sorted(found - set(renderers)), sorted(set(renderers) - found)
        raise ValueError(f"generated blocks differ from the renderers: unknown {unknown}, missing {missing}")
    return BLOCK.sub(lambda m: m.group(1) + renderers[m.group(2)](_notes(m.group(3))) + m.group(4), text)


def _outputs() -> list[tuple[Path, str, str]]:
    """Return each document path with its committed text and its fresh rendered text."""
    out = []
    for path, renderers in DOCS.items():
        committed = path.read_text(encoding="utf-8")
        try:
            out.append((path, committed, render_doc(committed, renderers)))
        except ValueError as error:
            raise SystemExit(f"{path.relative_to(ROOT)}: {error}") from error
    return out


def _report_stale(path: Path, committed: str, rendered: str) -> None:
    """Print the first lines of the diff from the committed document to the fresh render."""
    diff = list(difflib.unified_diff(committed.splitlines(), rendered.splitlines(), lineterm="", n=0))
    print(f"{path.relative_to(ROOT)}: generated blocks are stale ({len(diff)} diff lines)")
    for line in diff[:20]:
        print(line)
    print("Run `python scripts/gen_config_reference.py` to update the blocks.")


def main(argv: list[str] | None = None) -> int:
    """Write the generated blocks, or check them with `--check`, and return the exit code."""
    parser = argparse.ArgumentParser(description="Generate the value blocks of the configuration reference.")
    parser.add_argument("--check", action="store_true", help="exit 1 when a committed block differs from the code")
    args = parser.parse_args(argv)
    stale = [output for output in _outputs() if output[1] != output[2]]
    for path, committed, rendered in stale:
        if args.check:
            _report_stale(path, committed, rendered)
        else:
            path.write_text(rendered, encoding="utf-8", newline="\n")
            print(f"{path.relative_to(ROOT)}: updated")
    return 1 if args.check and stale else 0


if __name__ == "__main__":
    raise SystemExit(main())
