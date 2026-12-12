"""Replay branches for the dashboard (ADR 0008 sections 6-7, slices 1-2): no JAX in the server process.

    POST /api/runs/<run>/replays/<name>/branch   {step, seed, edits?} -> {id}
    POST /api/runs/<run>/branches/<id>/control  {action: pause|step|play|apply_edits, edits?}
    GET  /api/runs/<run>/branches/<id>/state    {meta, arrays, edits, parent, start_step, seed}
    POST /api/runs/<run>/branches               {seed, map, benchmark?, edits?, branch_config?} -> {id}
        a branch at step 0: `map` is "empty", "random", or a saved map name (see save_map)
    POST /api/runs/<run>/maps                   {name, branch_id?, replay?, step} -> {name, step, hash}
        saves the terrain (food, poison, water, patch centers) at a step of a branch (or replay) to
        ``runs/<run>/maps/<name>.npz`` + ``<name>.json``; step 8 promotes saved maps to bench/maps

Replay files live in `runs/<run>/replays/<genome stem>-r<rank>-s<seed>.npz`. The `.npz` reader below is
a small standard-library reader for the recorded arrays, so the JSON data route needs no JAX and no NumPy.

Branches are reproducible recomputations: a branch record stores its parent, start step, seed, edits, and
a ``cursor`` (the current step), and its arrays are the full recomputed episode from the parent seed.
Control is deterministic and recompute-backed: ``pause`` leaves the cursor unchanged, ``step {n}`` moves it
to ``min(end, cursor + n)``, ``play`` moves it to the end, and ``apply_edits`` appends edits and re-runs the
branch from the parent through the existing runner, keeping ``cursor = min(cursor, end)``. Pause, step, and
play only move the cursor over the already-computed arrays; they never re-run the world.
The branch state keeps the slice-1 shape for slice-2 branches too, plus ``origin`` ("step0"),
``map``, ``benchmark`` and ``modified_rules`` keys. The routes that expose these methods live in
``dashboard/routes.py``; this module owns the run/branch/map logic and the child-process entry points.

Slice-1 limitation, by design: a branch runs to the end of the episode *synchronously* when it is created
(in a child process, so the server never imports JAX), and pause/step/play then just report the stored
result; ``apply_edits`` re-runs a branch from the same parent and start step with the combined edit list.
A branch record (parent recording, start step, seed, edits, meta) is stored as JSON beside its arrays at
``runs/<run>/replays/branches/<id>.json`` / ``<id>.npz``, so the branch is reproducible from the record.
``arrays`` in a state response is the per-key shape map (the arrays themselves stay in the .npz file).

This module is also the child-process entry point (``python -m ...dashboard.replays run-branch ...``);
only that entry point imports JAX, lazily, inside ``main``.
"""

from evolutionary_neural_networks.dashboard.replay_branches import ACTIONS, Replays
from evolutionary_neural_networks.dashboard.replay_io import (
    _DTYPES,
    MAX_DATA_ELEMENTS,
    REPLAY_NAME,
    _check_int,
    _config_subset,
    _count,
    _edit_config,
    _load_map_terrain,
    _meta_config,
    _nested,
    _npy_header,
    _npy_meta,
    _rank_from_name,
    _read_array,
    _record_meta,
    _resolve_rank,
    _saved_map_sidecar,
    _shapes,
    _terrain_arrays,
    _write_map,
    read_npz,
)
from evolutionary_neural_networks.dashboard.replay_jobs import (
    _QUERY_GPU,
    MAX_SEED,
    MEM_FRACTION,
    MIN_FREE_FRACTION,
    MIN_FREE_MB,
    RawBody,
    ReplayJobs,
    check_gpu_free,
)
from evolutionary_neural_networks.dashboard.replay_workers import (
    _child_branch0,
    _child_main,
    _child_terrain,
    _empty_terrain,
    main,
)

__all__ = [
    "ACTIONS",
    "MAX_DATA_ELEMENTS",
    "MAX_SEED",
    "MEM_FRACTION",
    "MIN_FREE_FRACTION",
    "MIN_FREE_MB",
    "REPLAY_NAME",
    "RawBody",
    "ReplayJobs",
    "Replays",
    "_DTYPES",
    "_QUERY_GPU",
    "_check_int",
    "_child_branch0",
    "_child_main",
    "_child_terrain",
    "_config_subset",
    "_count",
    "_edit_config",
    "_empty_terrain",
    "_load_map_terrain",
    "_meta_config",
    "_nested",
    "_npy_header",
    "_npy_meta",
    "_rank_from_name",
    "_read_array",
    "_record_meta",
    "_resolve_rank",
    "_saved_map_sidecar",
    "_shapes",
    "_terrain_arrays",
    "_write_map",
    "check_gpu_free",
    "main",
    "read_npz",
]


if __name__ == "__main__":
    raise SystemExit(main())
