"""Render the CLI reference from the help output of each command."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

MODULES = (
    "evolutionary_neural_networks.viewer",
    "evolutionary_neural_networks.viewer.matter",
    "evolutionary_neural_networks.train",
    "evolutionary_neural_networks.bench",
    "evolutionary_neural_networks.bench.replay",
    "evolutionary_neural_networks.es",
    "evolutionary_neural_networks.dashboard",
)
HEADER = (
    "---",
    "type: Reference",
    'title: "CLI reference: module and script help"',
    'description: "Lists the help text for every project command line module and script."',
    "status: active",
    "tags:",
    "  - cli",
    "  - commands",
    "  - reference",
    "---",
)


def _env(root: Path) -> dict[str, str]:
    """Return the environment for help runs, with fixed width and CPU JAX."""
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["COLUMNS"] = "100"
    src = str(root / "src")
    env["PYTHONPATH"] = src + os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else src
    return env


def _normalize(text: str, root: Path) -> str:
    """Return help text with repository paths replaced and trailing spaces removed."""
    lines = text.replace(str(root), "<repo>").splitlines()
    return "\n".join(line.rstrip() for line in lines).strip("\n")


def run_help(root: Path, argv: list[str]) -> str:
    """Return the normalized help output for one command, or raise on failure."""
    proc = subprocess.run(
        argv,
        cwd=root,
        env=_env(root),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip().splitlines()
        raise RuntimeError(f"help failed for {' '.join(argv)}: {detail[-1] if detail else proc.returncode}")
    return _normalize(proc.stdout, root)


def _module_help(root: Path, module: str) -> str:
    """Return the help output for one package module."""
    return run_help(root, [sys.executable, "-m", module, "--help"])


def _world_flags_help() -> str:
    """Return the help text for the shared world flags."""
    from evolutionary_neural_networks.world.cli import add_world_args

    def formatter(prog: str) -> argparse.HelpFormatter:
        """Return a help formatter with the standard fixed width."""
        return argparse.HelpFormatter(prog, width=100, max_help_position=24)

    parser = argparse.ArgumentParser(prog="world flags", formatter_class=formatter)
    add_world_args(parser)
    return "\n".join(line.rstrip() for line in parser.format_help().splitlines()).strip("\n")


def _tracked(root: Path, pattern: str) -> list[str]:
    """Return the sorted tracked files that match one git pathspec."""
    proc = subprocess.run(
        ["git", "ls-files", "--", pattern],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    return sorted(line.strip() for line in proc.stdout.splitlines() if line.strip())


def _script_help(root: Path, rel: str) -> str | None:
    """Return the help output for one script, or None when the script has no help."""
    try:
        return run_help(root, [sys.executable, rel, "--help"])
    except RuntimeError:
        return None


def _python_scripts(root: Path) -> list[tuple[str, str]]:
    """Return the help output for each tracked public Python script that has help."""
    found: list[tuple[str, str]] = []
    for rel in _tracked(root, "scripts/*.py"):
        if Path(rel).name.startswith("_"):
            continue
        text = _script_help(root, rel)
        if text:
            found.append((rel, text))
    return found


def _shell_summary(path: Path) -> str:
    """Return the first comment line after the shebang line of a shell script."""
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if stripped.startswith("#!"):
            continue
        if stripped.startswith("#"):
            return " ".join(stripped.lstrip("#").split()).replace("|", "\\|")
        if stripped:
            break
    return "-"


def _shell_table(root: Path) -> list[str]:
    """Return the summary table lines for the tracked shell scripts."""
    lines = ["| Script | Summary |", "| :--- | :--- |"]
    for rel in _tracked(root, "scripts/*.sh"):
        lines.append(f"| `{rel}` | {_shell_summary(root / rel)} |")
    return lines


def _fenced(heading: str, command: str, text: str) -> list[str]:
    """Return the heading, command line, and fenced help block for one command."""
    return [heading, "", f"Command: `{command}`.", "", "```text", text, "```", ""]


def render_cli_reference(root: Path) -> str:
    """Return the CLI reference text for the modules and scripts under a repository root."""
    lines: list[str] = [
        *HEADER,
        "",
        "# CLI reference: module and script help",
        "",
        "Do not edit this file by hand.",
        "Run `JAX_PLATFORMS=cpu .venv/bin/python scripts/gen_project_reference.py` to regenerate this file.",
        "The generator runs each command with `--help`, `COLUMNS=100`, and `JAX_PLATFORMS=cpu`.",
        "Repository root paths show as `<repo>` in this file.",
        "",
        "## Modules",
        "",
    ]
    for module in MODULES:
        heading = f"### `{module}`"
        lines.extend(_fenced(heading, f"python -m {module} --help", _module_help(root, module)))
    lines.extend(["## Shared world flags", ""])
    source = "add_world_args in evolutionary_neural_networks.world.cli"
    lines.extend(_fenced("### `world flags`", source, _world_flags_help()))
    scripts = _python_scripts(root)
    lines.extend(["## Python scripts", "", f"This section lists {len(scripts)} scripts.", ""])
    for rel, text in scripts:
        lines.extend(_fenced(f"### `{rel}`", f".venv/bin/python {rel} --help", text))
    lines.extend(["## Shell scripts", "", *_shell_table(root), ""])
    return "\n".join(lines)
