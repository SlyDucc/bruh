"""Runs replay branch recomputation in child processes."""

from __future__ import annotations

import argparse
import json
import pathlib

from evolutionary_neural_networks.dashboard.files import read_json, write_json
from evolutionary_neural_networks.dashboard.replay_io import (
    _config_subset,
    _load_map_terrain,
    _resolve_rank,
    _write_map,
)


def _empty_terrain(replay, seed: int) -> dict:
    """Step-0 "empty" terrain: the seed's own patch centers, but no food, poison or water."""
    import numpy as np

    from evolutionary_neural_networks.bench.replay import terrain_of_state

    fresh = terrain_of_state(replay.make_state(int(seed)), replay.config)
    return {
        "food": np.zeros_like(fresh["food"]),
        "poison": np.zeros_like(fresh["poison"]),
        "water": np.zeros_like(fresh["water"]),
        "patch_centers": fresh["patch_centers"],
    }


def _child_branch0(argv) -> int:
    """The step-0 branch job: build the run's arena (rank 0), apply the map terrain, run, store."""
    from evolutionary_neural_networks.bench.replay import arena_replay, run_branch0, save_replay

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run-branch0")
    p.add_argument("--genome", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--edits", required=True)
    args = p.parse_args(argv)
    spec = read_json(pathlib.Path(args.edits), {})
    replay = arena_replay(args.genome, benchmark=spec.get("benchmark"))
    mode = spec.get("map") or "random"
    terrain = None
    if mode == "empty":
        terrain = _empty_terrain(replay, args.seed)
    elif spec.get("map_file"):
        terrain = _load_map_terrain(pathlib.Path(spec["map_file"]))
    branch = run_branch0(
        replay,
        args.seed,
        spec.get("edits", []),
        terrain=terrain,
        map_label=mode,
        branch_config=spec.get("branch_config") or {},
    )
    out = pathlib.Path(args.out)
    save_replay(out.with_suffix(".npz"), branch)
    map_hash = spec.get("map_hash")
    if map_hash is None and spec.get("map_file"):
        sidecar = read_json(pathlib.Path(spec["map_file"]).with_suffix(".json"), None)
        if isinstance(sidecar, dict) and isinstance(sidecar.get("hash"), str):
            map_hash = sidecar["hash"]
    record = {
        "id": out.name,
        "parent": None,
        "origin": "step0",
        "map": mode,
        "map_hash": map_hash,
        "benchmark": replay.benchmark,
        "start_step": 0,
        "seed": args.seed,
        "edits": branch["meta"]["edits"],
        "branch_config": branch["meta"]["branch_config"],
        "meta": branch["meta"],
        "arrays": {k: [int(s) for s in v.shape] for k, v in branch["arrays"].items()},
        "modified_rules": bool(branch["meta"].get("modified_rules", False)),
    }
    write_json(out.with_suffix(".json"), record)
    print(json.dumps({"id": out.name, "arrays": record["arrays"]}))
    return 0


def _terrain_from_branch(args):
    """(state, replay, branch id, parent name) for a --branch-record terrain job."""
    from evolutionary_neural_networks.bench.replay import arena_replay, branch0_state_at, branch_state_at

    record = read_json(pathlib.Path(args.branch_record), {})
    meta = record.get("meta", {})
    ranks = meta.get("ranks") or []
    replay = arena_replay(
        args.genome,
        rank=int(ranks[0]) if ranks else 0,
        benchmark=record.get("benchmark") or meta.get("benchmark"),
        steps=int(meta.get("steps", 0)) or None,
        group_mode=meta.get("group_mode"),
    )
    if record.get("origin") == "step0":
        terrain = None
        if args.map_file:
            terrain = _load_map_terrain(pathlib.Path(args.map_file))
        elif record.get("map") == "empty":
            terrain = _empty_terrain(replay, int(record["seed"]))
        ws = branch0_state_at(
            replay,
            int(record["seed"]),
            record.get("edits", []),
            args.step,
            terrain=terrain,
            branch_config=record.get("branch_config") or {},
        )
    else:
        ws = branch_state_at(
            replay,
            int(meta["parent_seed"]),
            int(record["start_step"]),
            int(record["seed"]),
            record.get("edits", []),
            args.step,
            branch_config=record.get("branch_config") or {},
        )
    return ws, replay, record.get("id"), record.get("parent")


def _terrain_from_replay(args):
    """(state, replay, record name) for a --record terrain job."""
    from evolutionary_neural_networks.bench.replay import arena_replay, branch0_state_at, load_replay

    meta = load_replay(args.record)["meta"]
    replay = arena_replay(
        args.genome,
        rank=int(meta.get("rank", 0)),
        benchmark=meta.get("benchmark"),
        steps=int(meta.get("steps", 0)) or None,
        group_mode=meta.get("group_mode"),
    )
    ws = branch0_state_at(replay, int(meta["seed"]), [], args.step)
    return ws, replay, pathlib.Path(args.record).name


def _child_terrain(argv) -> int:
    """The save-map job: re-run a branch (or replay) to a step and write its terrain as a saved map."""
    from evolutionary_neural_networks.bench.replay import terrain_of_state

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("terrain-at")
    p.add_argument("--genome", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--branch-record")
    p.add_argument("--record")
    p.add_argument("--map-file")
    args = p.parse_args(argv)
    if args.branch_record:
        ws, replay, source_branch, source_replay = _terrain_from_branch(args)
    else:
        ws, replay, source_replay = _terrain_from_replay(args)
        source_branch = None
    out = pathlib.Path(args.out)
    digest = _write_map(
        out,
        terrain_of_state(ws, replay.config),
        {
            "name": out.name,
            "step": args.step,
            "branch_id": source_branch,
            "replay": source_replay,
            "benchmark": replay.benchmark,
            "config": _config_subset(replay.config),
        },
    )
    print(json.dumps({"name": out.name, "hash": digest}))
    return 0


def _child_main(argv) -> int:
    """The branch job (child process; the only place JAX is imported): rebuild the parent arena, run, store."""
    argv = list(argv or [])
    if argv[:1] == ["run-branch0"]:
        return _child_branch0(argv)
    if argv[:1] == ["terrain-at"]:
        return _child_terrain(argv)
    from evolutionary_neural_networks.bench.replay import arena_replay, load_replay, run_branch, save_replay

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run-branch")
    p.add_argument("--genome", required=True)
    p.add_argument("--record", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--start-step", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--edits", required=True)
    args = p.parse_args(argv)
    spec = read_json(pathlib.Path(args.edits), {})
    recording = load_replay(args.record)
    meta = recording["meta"]
    parent_meta = spec.get("parent_meta") if isinstance(spec, dict) else None
    rank = _resolve_rank(parent_meta, meta, args.record, spec.get("rank") if isinstance(spec, dict) else None)
    replay = arena_replay(
        args.genome,
        rank=rank,
        benchmark=meta.get("benchmark") or (parent_meta or {}).get("benchmark"),
        steps=int(meta.get("steps", (parent_meta or {}).get("steps", 0))) or None,
        group_mode=meta.get("group_mode") or (parent_meta or {}).get("group_mode"),
    )
    branch = run_branch(
        replay,
        args.start_step,
        args.seed,
        spec.get("edits", []),
        parent_seed=int(meta.get("seed", (parent_meta or {}).get("seed"))),
        branch_config=spec.get("branch_config") or {},
    )
    out = pathlib.Path(args.out)
    save_replay(out.with_suffix(".npz"), branch)
    record = {
        "id": out.name,
        "parent": pathlib.Path(args.record).name,
        "start_step": args.start_step,
        "seed": args.seed,
        "edits": branch["meta"]["edits"],
        "branch_config": branch["meta"]["branch_config"],
        "cursor": args.start_step,
        "meta": branch["meta"],
        "arrays": {k: [int(s) for s in v.shape] for k, v in branch["arrays"].items()},
    }
    write_json(out.with_suffix(".json"), record)
    print(json.dumps({"id": out.name, "arrays": record["arrays"]}))
    return 0


def main(argv=None) -> int:
    return _child_main(argv)
