"""Creates and controls replay branches and saved maps."""

from __future__ import annotations

import pathlib
import sys

from evolutionary_neural_networks.dashboard.files import check_name
from evolutionary_neural_networks.dashboard.gpu import gpu_status
from evolutionary_neural_networks.dashboard.replay_io import (
    _config_subset,
    _load_map_terrain,
    _meta_config,
    _shapes,
    _write_map,
)
from evolutionary_neural_networks.dashboard.replay_jobs import MIN_FREE_MB
from evolutionary_neural_networks.dashboard.replay_records import (
    branch_child_invocation,
    branch_end,
    branch_parent,
    branch_state,
    branches_dir,
    check_branch_config,
    check_branch_edits,
    check_new_map_name,
    child_env,
    clean_edits,
    cursor_of,
    genome_file,
    make_branch_id,
    maps_dir,
    read_record,
    record_path,
    run_benchmark,
    run_child_branch,
    run_dir,
    run_terrain_child,
    save_map_source,
    save_record,
    saved_map_info,
    saved_map_path,
    step0_child_invocation,
    step0_record,
    store_record,
    terrain_child_cmd,
)

ACTIONS = ("pause", "step", "play", "apply_edits")


class Replays:
    """Branch creation and state for one runs root. `run_branch_fn(meta, edits, start, seed, config)`, when
    given, replaces the child process (tests); it returns a recording dict {"meta", "arrays"}.
    `run_branch0_fn(seed=, map=, benchmark=, edits=, branch_config=, terrain=)` and
    `save_terrain_fn(record=, meta=, step=, run_dir=)` do the same for step-0 branches and saved maps
    (`terrain` is the saved map's terrain dict when `map` names one, else None)."""

    def __init__(
        self,
        root: pathlib.Path,
        project: pathlib.Path,
        python: str = sys.executable,
        run_branch_fn=None,
        run_branch0_fn=None,
        save_terrain_fn=None,
    ):
        self.root = pathlib.Path(root)
        self.project = pathlib.Path(project)
        self.python = python
        self.run_branch_fn = run_branch_fn
        self.run_branch0_fn = run_branch0_fn
        self.save_terrain_fn = save_terrain_fn

    def _check_gpu(self) -> None:
        status = gpu_status()
        if status is not None and status["memory_total_mb"] - status["memory_used_mb"] < MIN_FREE_MB:
            raise ValueError("the GPU has less than 1024 MB free (a training run is using it); stop it or wait")

    _clean_edits = staticmethod(clean_edits)
    branch_id = staticmethod(make_branch_id)
    _branch_end = staticmethod(branch_end)
    _cursor_of = staticmethod(cursor_of)
    _run_benchmark = staticmethod(run_benchmark)

    def _run_dir(self, run: str) -> pathlib.Path:
        return run_dir(self.root, run)

    def _branches(self, run_dir: pathlib.Path) -> pathlib.Path:
        return branches_dir(run_dir)

    def _record_path(self, run_dir: pathlib.Path, name: str) -> pathlib.Path:
        return record_path(run_dir, name)

    def _store(self, run_dir: pathlib.Path, record: dict, arrays: dict | None) -> None:
        store_record(run_dir, record, arrays)

    def _read_record(self, run_dir: pathlib.Path, branch_id: str) -> dict:
        return read_record(run_dir, branch_id)

    def _save_record(self, run_dir: pathlib.Path, record: dict) -> None:
        save_record(run_dir, record)

    def _maps(self, run_dir: pathlib.Path) -> pathlib.Path:
        return maps_dir(run_dir)

    def _genome_file(self, run_dir: pathlib.Path) -> pathlib.Path:
        return genome_file(run_dir)

    def _saved_map_path(self, run_dir: pathlib.Path, name: str) -> pathlib.Path:
        return saved_map_path(run_dir, name)

    def _child_env(self) -> dict:
        return child_env(self.project)

    def create_branch(self, run: str, name: str, start_step, seed, edits=None, branch_config=None) -> str:
        """Runs the branch to the end (synchronously, in a child process) and returns its id."""
        run_path = self._run_dir(run)
        parent_path = self._record_path(run_path, name)
        try:
            start_step, seed = int(start_step), int(seed)
        except (TypeError, ValueError):
            raise ValueError("step and seed must be integers") from None
        meta, resolved_rank = branch_parent(parent_path, name)
        steps = int(meta.get("steps", 0))
        if not 0 <= start_step <= steps:
            raise ValueError(f"step must be from 0 to {steps} (the parent episode length), not {start_step}")
        edits = self._clean_edits(edits, start_step, _meta_config(meta))
        check_branch_edits(edits, start_step, steps)
        check_branch_config(branch_config)
        branch_id = self.branch_id(name, start_step, seed, edits, branch_config)
        record = {
            "id": branch_id,
            "parent": name,
            "start_step": start_step,
            "seed": seed,
            "edits": edits,
            "branch_config": branch_config or {},
            "cursor": start_step,
            "meta": meta,
            "arrays": {},
        }
        if self.run_branch_fn is not None:
            recording = self.run_branch_fn(meta, edits, start_step, seed, branch_config or {})
            record["meta"] = recording["meta"]
            record["arrays"] = _shapes(recording["arrays"])
            self._store(run_path, record, recording["arrays"])
            return branch_id
        self._check_gpu()
        args, spec = branch_child_invocation(
            run_path, branch_id, parent_path, start_step, seed, edits, branch_config, meta, resolved_rank
        )
        run_child_branch(self.python, self.project, run_path, branch_id, args, spec)
        return branch_id

    def create_branch0(
        self, run: str, seed, map: str = "random", benchmark=None, edits=None, branch_config=None
    ) -> str:
        """Runs a step-0 branch to the end (synchronously, in a child process) and returns its id.

        `map` is "empty" (no food, poison or water; the seed's own patch centers), "random" (the
        benchmark's fresh terrain for the seed), or the name of a map saved under ``runs/<run>/maps``.
        The benchmark comes from `benchmark`, else the run's config.json, else the genome file. The
        genomes are rank 0's group, as the viewer uses. With no edits and map "random" the branch is
        the benchmark episode for `seed`.
        """
        run_path = self._run_dir(run)
        try:
            seed = int(seed)
        except (TypeError, ValueError):
            raise ValueError("seed must be an integer") from None
        map_path, map_hash, map_config = saved_map_info(run_path, map)
        benchmark = self._run_benchmark(run_path, benchmark)
        # Step-0 has no parent meta: gating config comes from the saved map sidecar when the
        # branch starts from one, otherwise there is none and the child enforces it.
        edits = self._clean_edits(edits, 0, map_config)
        check_branch_config(branch_config)
        branch_id = self.branch_id(
            f"step0:{map}", 0, seed, edits, {"benchmark": benchmark, "map": map, "branch_config": branch_config or {}}
        )
        record = step0_record(branch_id, map, map_hash, benchmark, seed, edits, branch_config)
        if self.run_branch0_fn is not None:
            terrain = _load_map_terrain(map_path) if map_path is not None else None
            recording = self.run_branch0_fn(
                seed=seed,
                map=map,
                benchmark=benchmark,
                edits=edits,
                branch_config=branch_config or {},
                terrain=terrain,
            )
            record["meta"] = recording["meta"]
            record["arrays"] = _shapes(recording["arrays"])
            record["modified_rules"] = bool(recording["meta"].get("modified_rules", False))
            self._store(run_path, record, recording["arrays"])
            return branch_id
        self._check_gpu()
        args, spec = step0_child_invocation(
            run_path,
            branch_id,
            seed,
            self._genome_file(run_path),
            edits,
            branch_config,
            benchmark,
            map,
            map_hash,
            map_path,
        )
        run_child_branch(self.python, self.project, run_path, branch_id, args, spec)
        return branch_id

    def save_map(self, run: str, name: str, branch_id=None, step=0, replay=None) -> dict:
        """Saves the terrain of a branch (or replay) at `step` as ``runs/<run>/maps/<name>.npz/.json``.

        The terrain is rebuilt by running the branch to that step in a child process (the recording
        does not store poison, water or patch centers). Saved maps are immutable: an existing
        ``<name>.npz`` or ``<name>.json`` (either half of the pair) refuses a second save.
        Names "empty" and "random" are reserved: they mean step-0 branch terrain modes.
        """
        run_path = self._run_dir(run)
        check_name(name)
        check_new_map_name(run_path, run, name)
        try:
            step = int(step)
        except (TypeError, ValueError):
            raise ValueError("step must be an integer") from None
        if step < 0:
            raise ValueError(f"step must be 0 or more, not {step}")
        record, meta, source_branch, source_replay = save_map_source(run_path, branch_id, replay, step)
        if self.save_terrain_fn is not None:
            terrain = self.save_terrain_fn(record=record, meta=meta, step=step, run_dir=run_path)
            digest = _write_map(
                self._maps(run_path) / name,
                terrain,
                {
                    "name": name,
                    "step": step,
                    "branch_id": source_branch,
                    "replay": source_replay,
                    "benchmark": meta.get("benchmark"),
                    "config": _config_subset(meta.get("config", {}) if isinstance(meta.get("config"), dict) else {}),
                },
            )
            return {"name": name, "step": step, "branch_id": source_branch, "replay": source_replay, "hash": digest}
        self._check_gpu()
        out = self._maps(run_path) / name
        cmd = terrain_child_cmd(self.python, run_path, name, branch_id, step, record, replay)
        sidecar = run_terrain_child(self.python, self.project, cmd, out)
        return {
            "name": name,
            "step": step,
            "branch_id": source_branch,
            "replay": source_replay,
            "hash": sidecar.get("hash"),
        }

    def state(self, run: str, branch_id: str) -> dict:
        return branch_state(self.root, run, branch_id)

    def control(self, run: str, branch_id: str, action: str, edits=None, n=None) -> dict:
        """Deterministic recompute-backed control over the branch cursor.

        The branch arrays are already fully computed, so ``pause`` (cursor unchanged), ``step {n}``
        (``cursor = min(end, cursor + n)``, n defaults to 1), and ``play`` (``cursor = end``) only move
        the cursor. ``apply_edits`` appends edits, recomputes the branch from the parent through the
        existing runner (a new branch id), and keeps ``cursor = min(cursor, end)`` on the new record.
        """
        if action not in ACTIONS:
            raise ValueError(f"action must be one of {ACTIONS}, not {action!r}")
        run_dir = self._run_dir(run)
        record = self._read_record(run_dir, branch_id)
        if action == "apply_edits":
            cursor = self._cursor_of(record)
            record_meta = record.get("meta") if isinstance(record.get("meta"), dict) else {}
            combined = self._clean_edits(
                list(record.get("edits", [])) + list(edits or []), record["start_step"], _meta_config(record_meta)
            )
            if record.get("origin") == "step0":
                new_id = self.create_branch0(
                    run,
                    record["seed"],
                    record.get("map") or "random",
                    record.get("benchmark"),
                    combined,
                    record.get("branch_config") or {},
                )
            else:
                new_id = self.create_branch(
                    run,
                    record["parent"],
                    record["start_step"],
                    record["seed"],
                    combined,
                    record.get("branch_config") or {},
                )
            new_record = self._read_record(run_dir, new_id)
            new_record["cursor"] = min(cursor, self._branch_end(new_record))
            self._save_record(run_dir, new_record)
            return {"ok": True, "action": action, "id": new_id, "state": self.state(run, new_id)}
        end = self._branch_end(record)
        cursor = self._cursor_of(record)
        if action == "step":
            step_n = 1 if n is None else n
            if not isinstance(step_n, int) or isinstance(step_n, bool) or step_n < 0:
                raise ValueError(f"step count n must be a non-negative integer, not {n!r}")
            cursor = min(end, cursor + step_n)
        elif action == "play":
            cursor = end
        record["cursor"] = cursor
        self._save_record(run_dir, record)
        return {"ok": True, "action": action, "state": self.state(run, branch_id)}
