"""A program's command-line options as a form schema, and form values back to a command line.

The schema comes from the program's own argparse parser, so a new option shows up in the dashboard without
a change here. `TRAIN` is the trainer's and `ES` is the evolution search's; each program gets its own
OptionSchema, and `schemas()` serves both as {"train": [...], "es": [...]}. Nothing here imports JAX.
"""

from __future__ import annotations

import argparse
import ast
import functools
import math
import pathlib
import threading
import types
from collections.abc import Callable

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


def _is_bench_subscript(node, name=None) -> bool:
    """True when `node` is a subscript of BENCHMARKS (with constant key `name`, when given)."""
    if not (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "BENCHMARKS"):
        return False
    return name is None or (isinstance(node.slice, ast.Constant) and node.slice.value == name)


@functools.cache
def _arena_benchmark_keys(arena_py: str) -> tuple[str, ...]:
    """The benchmark names arena.py puts in BENCHMARKS, read with ast so the server never imports it."""
    try:
        tree = ast.parse(pathlib.Path(arena_py).read_text())
    except (OSError, SyntaxError):
        return ()
    keys = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "BENCHMARKS" and isinstance(node.value, ast.Dict):
                    keys += [
                        k.value for k in node.value.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)
                    ]
                elif _is_bench_subscript(target) and isinstance(target.slice, ast.Constant):
                    keys.append(target.slice.value)
        elif isinstance(node, ast.For) and isinstance(node.target, ast.Tuple) and len(node.target.elts) == 2:
            # The 64-cell variants: for small, big in (("food-v1", "food-64"), ...): BENCHMARKS[big] = ...
            big = node.target.elts[1]
            if isinstance(big, ast.Name) and any(
                isinstance(stmt, ast.Assign) and any(_is_bench_subscript(t) for t in stmt.targets) for stmt in node.body
            ):
                if isinstance(node.iter, ast.Tuple):
                    for pair in node.iter.elts:
                        if (
                            isinstance(pair, ast.Tuple)
                            and len(pair.elts) == 2
                            and isinstance(pair.elts[1], ast.Constant)
                        ):
                            keys.append(pair.elts[1].value)
    return tuple(dict.fromkeys(keys))


def bench_choices(maps_dir=None) -> list[str]:
    """Every benchmark a form may offer: the arena benchmarks, plus `map:<stem>` for each bench/maps/*.json file.

    The names come from parsing bench/arena.py, never importing it, so the server process stays free of JAX.
    """
    pkg = pathlib.Path(__file__).parent.parent
    keys = list(_arena_benchmark_keys(str(pkg / "bench" / "arena.py")))
    maps = pathlib.Path(maps_dir) if maps_dir is not None else pkg / "bench" / "maps"
    if maps.is_dir():
        keys += [f"map:{path.stem}" for path in sorted(maps.glob("*.json"))]
    return sorted(keys)


def _train_parser() -> argparse.ArgumentParser:
    from evolutionary_neural_networks.train.__main__ import build_parser

    return build_parser()


def _train_group(key: str, run_keys: tuple[str, ...]) -> str:
    if key.startswith("bench_"):
        return "Benchmark"
    if key in run_keys:
        return "Run"
    return "World"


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
        # A map benchmark names a bench/maps/<stem>.json file; the choices enumerate the files present now,
        # but a map added after the server started still validates by its `map:` prefix (the search fails
        # loudly if the file is truly missing).
        if not (field["key"] == "benchmark" and isinstance(value, str) and value.startswith("map:") and len(value) > 4):
            raise ValueError(f"{field['key']} must be one of {field['choices']}")
    return value


class OptionSchema:
    """The form fields of one program: from its parser, minus `hidden` keys, plus the non-flag `extras` fields.

    group_fn(key, run_keys) names the form group of an option.
    """

    def __init__(
        self,
        build_parser: Callable[[], argparse.ArgumentParser],
        hidden: set[str],
        run_keys: tuple[str, ...],
        group_fn: Callable[[str, tuple[str, ...]], str],
        extras: list[dict],
    ):
        self.build_parser = build_parser
        self.hidden = hidden
        self.run_keys = run_keys
        self.group_fn = group_fn
        self.extras = extras

    def schema(self) -> list[dict]:
        """One entry per form field: key, flag, type (int, float, str, bool), default, help, choices, group."""
        fields = []
        for action in self.build_parser()._actions:
            if action.dest in self.hidden or not action.option_strings:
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
                    # The benchmark is the arena's choice, not free text (ast-parsed; see bench_choices).
                    "choices": bench_choices()
                    if action.dest == "benchmark"
                    else (list(action.choices) if action.choices else None),
                    "group": self.group_fn(action.dest, self.run_keys),
                }
            )
        return fields + self.extras

    def clean(self, options: dict, project: pathlib.Path) -> dict:
        """Checked and typed option values (unknown keys and empty values are errors or dropped)."""
        fields = {f["key"]: f for f in self.schema()}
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
        for key in (
            "steps",
            "chunk",
            "snapshot_every",
            "generations",
            "population",
            "elites",
            "seeds",
            "bench_every",
            "bench_top",
            "batch",
        ):
            if key in out and out[key] < 1:
                raise ValueError(f"{key} must be at least 1")
        if "load" in out:
            path = (project / out["load"]).resolve()
            if not path.is_relative_to(project.resolve()) or not path.is_file():
                raise ValueError(f"load: no snapshot file {out['load']!r} in the project")
        for key in ("genomes", "snapshot"):
            if key in out:
                path = (project / out[key]).resolve()
                if not path.is_relative_to(project.resolve()) or not path.is_file():
                    raise ValueError(f"{key}: no file {out[key]!r} in the project")
        return out

    def to_argv(self, options: dict) -> list[str]:
        """Trainer flags for cleaned options (mem_fraction is not a flag)."""
        fields = {f["key"]: f for f in self.schema()}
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


TRAIN = OptionSchema(_train_parser, HIDDEN, RUN_KEYS, _train_group, [MEM_FRACTION])
schema = TRAIN.schema
clean = TRAIN.clean
to_argv = TRAIN.to_argv

# ----- the evolution search -----
ES_RUN_KEYS = ("generations", "population", "elites", "seeds", "steps", "batch", "seed")
ES_HIDDEN = {"help", "out"}  # the dashboard sets --out itself
_es_lock = threading.Lock()
_es_captured: list[argparse.ArgumentParser] = []


class _CapturedParser(argparse.ArgumentParser):
    """An ArgumentParser that records itself, so the search parser can be captured below."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _es_captured.append(self)


def _es_parser() -> argparse.ArgumentParser:
    """The search's parser. Its module has parse_args but no build_parser (unlike the trainer), so call
    parse_args([]) with a stand-in argparse module and keep the parser it builds. Nothing runs the search."""
    from evolutionary_neural_networks.es import __main__ as es_main

    fake = types.SimpleNamespace(
        ArgumentParser=_CapturedParser, RawDescriptionHelpFormatter=argparse.RawDescriptionHelpFormatter
    )
    with _es_lock:
        _es_captured.clear()
        real = es_main.argparse
        es_main.argparse = fake
        try:
            es_main.parse_args([])
        finally:
            es_main.argparse = real
        return _es_captured[0]


def _es_group(key: str, run_keys: tuple[str, ...]) -> str:
    if key.startswith("bench_"):
        return "Benchmark"
    if key in run_keys:
        return "Run"
    return "World"


ES = OptionSchema(_es_parser, ES_HIDDEN, ES_RUN_KEYS, _es_group, [MEM_FRACTION])


def es_schema() -> list[dict]:
    """The evolution search's form fields (see OptionSchema.schema)."""
    return ES.schema()


def schemas() -> dict:
    """Both programs' form fields: {"train": [...], "es": [...]} (each entry shaped as in OptionSchema.schema)."""
    return {"train": TRAIN.schema(), "es": ES.schema()}
