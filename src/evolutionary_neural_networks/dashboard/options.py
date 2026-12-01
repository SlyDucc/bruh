"""The trainer's command-line options as a form schema, and form values back to a command line.

The schema comes from the trainer's own argparse parser, so a new trainer option shows up in the
dashboard without a change here. Nothing here imports JAX.
"""

from __future__ import annotations

import argparse
import math
import pathlib

# Options the dashboard sets itself, or that make no sense in a form.
HIDDEN = {"help", "log_dir"}
RUN_KEYS = ("steps", "chunk", "snapshot_every", "load")
# Not a trainer option: the share of GPU memory the run's JAX process may take (XLA_PYTHON_CLIENT_MEM_FRACTION).
MEM_FRACTION = {
    "key": "mem_fraction",
    "flag": None,
    "type": "float",
    "default": 0.3,
    "help": "share of GPU memory for this run (0.05 to 0.95); lower it to run several experiments at once",
    "choices": None,
    "group": "Run",
}
TYPES = {int: "int", float: "float", str: "str"}


def _parser() -> argparse.ArgumentParser:
    from evolutionary_neural_networks.train.__main__ import build_parser

    return build_parser()


def _group(key: str) -> str:
    if key.startswith("bench_"):
        return "Benchmark"
    if key in RUN_KEYS:
        return "Run"
    return "World"


def schema() -> list[dict]:
    """One entry per form field: key, flag, type (int, float, str, bool), default, help, choices, group."""
    fields = []
    for action in _parser()._actions:
        if action.dest in HIDDEN or not action.option_strings:
            continue
        if isinstance(action, argparse._StoreTrueAction):
            kind = "bool"
        else:
            kind = TYPES.get(action.type, "str")
        fields.append(
            {
                "key": action.dest,
                "flag": action.option_strings[-1],
                "type": kind,
                "default": action.default,
                "help": action.help or "",
                "choices": list(action.choices) if action.choices else None,
                "group": _group(action.dest),
            }
        )
    return fields + [MEM_FRACTION]


def _coerce(field: dict, value):
    kind = field["type"]
    if kind == "bool":
        if not isinstance(value, bool):
            raise ValueError(f"{field['key']} must be true or false")
        return value
    if value is None or value == "":
        return None
    try:
        if kind == "int":
            if isinstance(value, float) and not value.is_integer():
                raise ValueError
            value = int(value)
        elif kind == "float":
            value = float(value)
            if not math.isfinite(value):
                raise ValueError
        else:
            value = str(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field['key']} must be {'an' if kind == 'int' else 'a'} {kind}") from None
    if field["choices"] and value not in field["choices"]:
        raise ValueError(f"{field['key']} must be one of {field['choices']}")
    return value


def clean(options: dict, project: pathlib.Path) -> dict:
    """Checked and typed option values (unknown keys and empty values are errors or dropped)."""
    fields = {f["key"]: f for f in schema()}
    unknown = set(options) - set(fields)
    if unknown:
        raise ValueError(f"unknown options: {sorted(unknown)}")
    out = {}
    for key, value in options.items():
        value = _coerce(fields[key], value)
        if value is not None:
            out[key] = value
    if "mem_fraction" in out and not 0.05 <= out["mem_fraction"] <= 0.95:
        raise ValueError("mem_fraction must be from 0.05 to 0.95")
    for key in ("steps", "chunk", "snapshot_every"):
        if key in out and out[key] < 1:
            raise ValueError(f"{key} must be at least 1")
    if "load" in out:
        path = (project / out["load"]).resolve()
        if not path.is_relative_to(project.resolve()) or not path.is_file():
            raise ValueError(f"load: no snapshot file {out['load']!r} in the project")
    return out


def to_argv(options: dict) -> list[str]:
    """Trainer flags for cleaned options (mem_fraction is not a flag)."""
    fields = {f["key"]: f for f in schema()}
    argv = []
    for key, value in options.items():
        field = fields[key]
        if field["flag"] is None:
            continue
        if field["type"] == "bool":
            if value:
                argv.append(field["flag"])
        else:
            argv += [field["flag"], str(value)]
    return argv
