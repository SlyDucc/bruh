"""Generate the CLI reference, and print the package map on request, from the tracked sources."""

from __future__ import annotations

import argparse
import difflib
import importlib.util
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLI_OUT = ROOT / "docs" / "reference" / "cli-reference.md"


def _load_helper(name: str):
    """Load one helper module from the scripts folder beside this file."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


try:
    import _gen_cli_ref
    import _gen_pkg_map
except ImportError:
    _gen_cli_ref = _load_helper("_gen_cli_ref")
    _gen_pkg_map = _load_helper("_gen_pkg_map")


def render_cli_reference() -> str:
    """Return the CLI reference text for this repository."""
    return _gen_cli_ref.render_cli_reference(ROOT)


def render_package_map() -> str:
    """Return the package map text for this repository."""
    return _gen_pkg_map.render_package_map(ROOT)


def _outputs() -> list[tuple[Path, str]]:
    """Return each committed generated file path with its fresh rendered text."""
    return [(CLI_OUT, render_cli_reference())]


def _write_atomic(path: Path, text: str) -> None:
    """Write text to a path through a temp file in the same folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _check_one(path: Path, rendered: str) -> bool:
    """Return True when a committed file matches its render, and print a diff summary otherwise."""
    rel = path.relative_to(ROOT)
    if not path.exists():
        print(f"{rel}: missing")
        return False
    committed = path.read_text(encoding="utf-8")
    if committed == rendered:
        return True
    diff = list(difflib.unified_diff(committed.splitlines(), rendered.splitlines(), lineterm=""))
    print(f"{rel}: differs ({len(diff)} diff lines)")
    for line in diff[:20]:
        print(line)
    return False


def main(argv: list[str] | None = None) -> int:
    """Write the CLI reference, check it with `--check`, or print the package map, and return the exit code.

    The package map is not committed (ADR 0021, section 9): `--package-map` prints it to stdout.
    """
    parser = argparse.ArgumentParser(description="Generate the CLI reference, or print the package map.")
    parser.add_argument("--check", action="store_true", help="exit 1 when a committed file differs from a fresh render")
    parser.add_argument("--package-map", action="store_true", help="print the package map to stdout and exit")
    args = parser.parse_args(argv)
    if args.package_map:
        print(render_package_map(), end="")
        return 0
    outputs = _outputs()
    if args.check:
        return 0 if all(_check_one(path, text) for path, text in outputs) else 1
    for path, text in outputs:
        _write_atomic(path, text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
