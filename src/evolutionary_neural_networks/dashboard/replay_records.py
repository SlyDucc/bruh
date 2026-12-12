"""Prepares, stores, and reads replay branch records and run paths."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import subprocess

from evolutionary_neural_networks.bench.edits import validate_edit
from evolutionary_neural_networks.dashboard.files import NAME, check_name, read_json, write_json
from evolutionary_neural_networks.dashboard.replay_io import (
    _edit_config,
    _meta_config,
    _record_meta,
    _resolve_rank,
    _saved_map_sidecar,
)


def run_dir(root: pathlib.Path, run: str) -> pathlib.Path:
    path = root / check_name(run)
    if not path.is_dir():
        raise KeyError(run)
    return path


def branches_dir(run_dir: pathlib.Path) -> pathlib.Path:
    return run_dir / "replays" / "branches"


def record_path(run_dir: pathlib.Path, name: str) -> pathlib.Path:
    if not NAME.match(name or "") or not name.endswith(".npz"):
        raise ValueError(f"replay name must be a plain .npz file name, not {name!r}")
    path = run_dir / "replays" / name
    if not path.is_file():
        raise KeyError(name)
    return path


def clean_edits(edits, default_step: int, config: dict | None = None) -> list[dict]:
    """Validates edits in the server process (no JAX). `config` is a parent-meta /
    branch-record (or saved-map) config dict when available; see _edit_config."""
    if edits is None:
        return []
    if not isinstance(edits, list):
        raise ValueError("edits must be a list")
    effective = _edit_config(config)
    out = []
    for e in edits:
        e = validate_edit(e, effective) if effective is not None else validate_edit(e)
        out.append({**e, "step": int(e.get("step", default_step))})
    out.sort(key=lambda e: e["step"])
    return out


def make_branch_id(parent: str, start_step: int, seed: int, edits: list[dict], config: dict | None) -> str:
    digest = hashlib.sha256(
        json.dumps(
            {"parent": parent, "start": start_step, "seed": seed, "edits": edits, "config": config or {}},
            sort_keys=True,
        ).encode()
    ).hexdigest()[:10]
    return f"b{start_step}-s{seed}-{digest}"


def store_record(run_dir: pathlib.Path, record: dict, arrays: dict | None) -> None:
    folder = branches_dir(run_dir)
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / f"{record['id']}.json", record)
    if arrays:
        try:
            import numpy as np
        except ImportError:
            return
        path = folder / f"{record['id']}.npz"
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as f:
            np.savez(f, meta=np.array(json.dumps(record["meta"])), **arrays)
        tmp.replace(path)


def read_record(run_dir: pathlib.Path, branch_id: str) -> dict:
    if not NAME.match(branch_id or ""):
        raise ValueError(f"bad branch id {branch_id!r}")
    record = read_json(branches_dir(run_dir) / f"{branch_id}.json", None)
    if not isinstance(record, dict):
        raise KeyError(branch_id)
    return record


def branch_end(record: dict) -> int:
    """The last step index of a branch record: its meta steps, else its food rows minus one."""
    meta = record.get("meta") or {}
    if isinstance(meta.get("steps"), int) and not isinstance(meta.get("steps"), bool):
        return int(meta["steps"])
    shapes = record.get("arrays") or {}
    food = shapes.get("food") if isinstance(shapes, dict) else None
    if isinstance(food, (list, tuple)) and food:
        return max(0, int(food[0]) - 1)
    return int(record.get("start_step") or 0)


def cursor_of(record: dict) -> int:
    cursor = record.get("cursor", record.get("start_step", 0))
    if not isinstance(cursor, int) or isinstance(cursor, bool):
        cursor = record.get("start_step", 0)
    return max(0, min(int(cursor), branch_end(record)))


def save_record(run_dir: pathlib.Path, record: dict) -> None:
    folder = branches_dir(run_dir)
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / f"{record['id']}.json", record)


def maps_dir(run_dir: pathlib.Path) -> pathlib.Path:
    return run_dir / "maps"


def genome_file(run_dir: pathlib.Path) -> pathlib.Path:
    return run_dir / ("genomes-best.npz" if (run_dir / "genomes-best.npz").is_file() else "genomes.npz")


def run_benchmark(run_dir: pathlib.Path, benchmark) -> str | None:
    """The benchmark of a step-0 branch: the request's, else the run's config.json, else the genome's."""
    if benchmark:
        return str(benchmark).split(",")[0].strip()
    data = read_json(run_dir / "config.json", None)
    args = data.get("args") if isinstance(data, dict) else None
    bench = args.get("benchmark") if isinstance(args, dict) else None
    return str(bench).split(",")[0].strip() if bench else None


def saved_map_path(run_dir: pathlib.Path, name: str) -> pathlib.Path:
    path = maps_dir(run_dir) / f"{check_name(name)}.npz"
    if not path.is_file():
        raise KeyError(name)
    return path


def child_env(project: pathlib.Path) -> dict:
    return {**os.environ, "PYTHONPATH": str(project / "src"), "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.3"}


def saved_map_info(run_dir: pathlib.Path, map_name: str):
    """(path, hash, config) of a saved map, or (None, None, None) for the empty/random modes."""
    if map_name in ("empty", "random"):
        return None, None, None
    path = saved_map_path(run_dir, map_name)  # check_name + KeyError when unknown
    sidecar = _saved_map_sidecar(run_dir, check_name(map_name))
    map_hash = sidecar.get("hash") if isinstance(sidecar.get("hash"), str) else None
    return path, map_hash, _meta_config(sidecar)


def run_child_branch(python: str, project: pathlib.Path, run_dir: pathlib.Path, branch_id: str, args, spec) -> None:
    """Runs a branch child job with `spec` as its edits file; raises ValueError when it fails."""
    folder = branches_dir(run_dir)
    folder.mkdir(parents=True, exist_ok=True)
    edits_path = folder / f"{branch_id}.edits.json"
    write_json(edits_path, spec)
    cmd = [python, "-m", "evolutionary_neural_networks.dashboard.replays", *args, "--edits", str(edits_path)]
    done = subprocess.run(cmd, capture_output=True, text=True, env=child_env(project), cwd=project)
    edits_path.unlink(missing_ok=True)
    if done.returncode != 0:
        raise ValueError(f"branch job failed: {(done.stderr or done.stdout).strip()[-500:]}")
    stored = read_json(folder / f"{branch_id}.json", None)
    if not isinstance(stored, dict):
        raise ValueError("branch job wrote no branch record")


def run_terrain_child(python: str, project: pathlib.Path, cmd, out: pathlib.Path) -> dict:
    """Runs a terrain-at child job and returns the saved map sidecar it wrote."""
    done = subprocess.run(cmd, capture_output=True, text=True, env=child_env(project), cwd=project)
    if done.returncode != 0:
        raise ValueError(f"terrain job failed: {(done.stderr or done.stdout).strip()[-500:]}")
    sidecar = read_json(out.with_suffix(".json"), None)
    if not isinstance(sidecar, dict):
        raise ValueError("terrain job wrote no map")
    return sidecar


def branch_state(root: pathlib.Path, run: str, branch_id: str) -> dict:
    """The state dict of one branch record: meta, shapes, edits, and cursor position."""
    record = read_record(run_dir(root, run), branch_id)
    meta = record.get("meta", {}) if isinstance(record.get("meta"), dict) else {}
    return {
        "id": record["id"],
        "cursor": cursor_of(record),
        "end": branch_end(record),
        "meta": meta,
        "arrays": record.get("arrays", {}),
        "edits": record.get("edits", []),
        "parent": record.get("parent"),
        "start_step": record.get("start_step"),
        "seed": record.get("seed"),
        "origin": record.get("origin"),
        "map": record.get("map"),
        "map_hash": record.get("map_hash"),
        "benchmark": record.get("benchmark") or meta.get("benchmark"),
        "modified_rules": bool(record.get("modified_rules", meta.get("modified_rules", False))),
    }


def branch_parent(parent_path: pathlib.Path, name: str):
    """(meta, resolved rank) of a branch parent recording, with a missing rank filled in."""
    meta = _record_meta(parent_path)
    resolved_rank = _resolve_rank(meta, None, name)
    if isinstance(meta.get("rank"), int) and not isinstance(meta.get("rank"), bool):
        pass
    else:
        meta = {**meta, "rank": resolved_rank}
    return meta, resolved_rank


def check_branch_edits(edits: list[dict], start_step: int, steps: int) -> None:
    """Raises ValueError when a cleaned edit step is outside the branch span."""
    for e in edits:
        if e["step"] < start_step or e["step"] > steps:
            raise ValueError(f"edit at step {e['step']} is outside the branch (start {start_step}, end {steps})")


def check_branch_config(branch_config) -> None:
    """Raises ValueError when a branch config is given but is not an object."""
    if branch_config is not None and not isinstance(branch_config, dict):
        raise ValueError("branch_config must be an object")


def branch_child_invocation(run_path, branch_id, record_file, start_step, seed, edits, branch_config, meta, rank):
    """(argv, spec) for the run-branch child job of a branch from a parent recording."""
    genome = meta.get("genome_file") or (
        "genomes-best.npz" if (run_path / "genomes-best.npz").is_file() else "genomes.npz"
    )
    args = [
        "run-branch",
        "--genome",
        str(run_path / genome),
        "--record",
        str(record_file),
        "--out",
        str(branches_dir(run_path) / branch_id),
        "--start-step",
        str(start_step),
        "--seed",
        str(seed),
    ]
    spec = {"edits": edits, "branch_config": branch_config or {}, "parent_meta": meta, "rank": rank}
    return args, spec


def step0_record(branch_id, map_name, map_hash, benchmark, seed, edits, branch_config) -> dict:
    """The stored record of a step-0 branch before its recording arrays are filled in."""
    return {
        "id": branch_id,
        "parent": None,
        "origin": "step0",
        "map": map_name,
        "map_hash": map_hash,
        "benchmark": benchmark,
        "start_step": 0,
        "seed": seed,
        "edits": edits,
        "branch_config": branch_config or {},
        "meta": {},
        "arrays": {},
        "modified_rules": False,
    }


def step0_child_invocation(
    run_path, branch_id, seed, genome_path, edits, branch_config, benchmark, map_name, map_hash, map_path
):
    """(argv, spec) for the run-branch0 child job of a step-0 branch."""
    args = [
        "run-branch0",
        "--genome",
        str(genome_path),
        "--out",
        str(branches_dir(run_path) / branch_id),
        "--seed",
        str(seed),
    ]
    spec = {
        "edits": edits,
        "branch_config": branch_config or {},
        "benchmark": benchmark,
        "map": map_name,
        "map_hash": map_hash,
        "map_file": str(map_path) if map_path is not None else None,
    }
    return args, spec


def check_new_map_name(run_path, run: str, name: str) -> None:
    """Raises ValueError for a reserved step-0 mode name or a map that already exists."""
    if name in ("empty", "random"):
        raise ValueError(f"map name {name!r} is reserved for step-0 branch terrain modes")
    existing = [f for f in (f"{name}.npz", f"{name}.json") if (maps_dir(run_path) / f).exists()]
    if existing:
        raise ValueError(
            f"map {name!r} already exists ({', '.join(existing)} in runs/{run}/maps); "
            "saved maps are immutable, choose a different name"
        )


def save_map_source(run_path, branch_id, replay_name, step: int):
    """(record, meta, source branch, source replay) a saved map is taken from, step-checked."""
    record = None
    source_branch = source_replay = None
    if branch_id is not None:
        record = read_record(run_path, branch_id)
        meta = record.get("meta", {}) if isinstance(record.get("meta"), dict) else {}
        source_branch = branch_id
    elif replay_name is not None:
        meta = _record_meta(record_path(run_path, replay_name))
        source_replay = replay_name
    else:
        raise ValueError("save_map needs a branch_id (or a replay name) to take the terrain from")
    steps = int(meta.get("steps", 0))
    if step > steps:
        raise ValueError(f"step must be from 0 to {steps} (the episode length), not {step}")
    return record, meta, source_branch, source_replay


def terrain_child_cmd(python, run_path, name, branch_id, step, record, replay_name) -> list:
    """The terrain-at child command that writes the saved map at `runs/<run>/maps/<name>`."""
    cmd = [
        python,
        "-m",
        "evolutionary_neural_networks.dashboard.replays",
        "terrain-at",
        "--genome",
        str(genome_file(run_path)),
        "--out",
        str(maps_dir(run_path) / name),
        "--step",
        str(step),
    ]
    if record is not None:
        cmd += ["--branch-record", str(branches_dir(run_path) / f"{branch_id}.json")]
        if record.get("origin") == "step0" and record.get("map") not in (None, "empty", "random"):
            cmd += ["--map-file", str(saved_map_path(run_path, record["map"]))]
    else:
        cmd += ["--record", str(record_path(run_path, replay_name))]
    return cmd
