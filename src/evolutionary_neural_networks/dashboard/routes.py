"""The dashboard's HTTP API as a route table. Handlers are small functions (server, params, query, body) -> JSON.

    GET  /                                  the page (and the other files in static/; see server.py)
    GET  /api/options                       both kinds' options as form fields: {"train": [...], "es": [...]}
    GET  /api/experiments                   saved experiments
    POST /api/experiments/save              {"name", "description", "options", "old_name"?}
    POST /api/experiments/delete            {"name"}
    GET  /api/runs                          run summaries, newest first
    GET  /api/gpu                           GPU memory and load (nvidia-smi), or null
    GET  /api/runs/<run>                    run details (launches, config, snapshots)
    GET  /api/runs/<run>/metrics?since=S    metrics rows with step > S
    GET  /api/runs/<run>/bench              food-v1 rows (the learning curve)
    GET  /api/runs/<run>/log?lines=N        the end of train.log
    POST /api/runs/start                    {"experiment"?, "options", "name"?, "kind"?}  (kind defaults to "train")
    POST /api/runs/<run>/stop               {}
    POST /api/runs/<run>/resume             {"steps"} or {"generations", "options": {"generations"}}
    POST /api/runs/<run>/notes              {"notes"}
    POST /api/runs/<run>/replays            {"genome", "rank"?, "seed"?}: record a replay (202, job)
    GET  /api/runs/<run>/replays            replay files and jobs
    GET  /api/runs/<run>/replays/<name>     the replay .npz file
    GET  /api/runs/<run>/replays/<name>/data  the replay as JSON for the web view
    POST /api/runs/<run>/replays/<name>/branch  {"step", "seed", "edits"?} -> {"id"} (runs to the end)
    POST /api/runs/<run>/branches               {"seed", "map", "benchmark"?, "edits"?, "branch_config"?} -> {"id"}
    POST /api/runs/<run>/maps                   {"name", "branch_id"?, "replay"?, "step"} -> {name, step, hash}
    POST /api/runs/<run>/branches/<id>/control  {"action", "edits"?}
    GET  /api/runs/<run>/branches/<id>/state    {meta, arrays (shapes), edits, parent, start_step, seed}
    POST /api/maps/<name>/benchmark         {source_map?, terrain?, base, rules?}: writes bench/maps/<name>-v<N>
    GET  /api/viewer                        the world viewer: snapshot, port, alive, ready
    POST /api/viewer/start                  {"snapshot", "rank"?, "seed"?}: show this snapshot, or the arena of
                                            a genome file (.npz) (stops the previous viewer)
    POST /api/viewer/stop                   {}

A pattern segment {name} matches any one path segment (given to the handler in `params`); a last segment * matches
the rest. A handler raises KeyError (404), ValueError (400) or OSError (500); the server maps them.
"""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import re
import subprocess
import sys
import threading
from collections.abc import Callable

from evolutionary_neural_networks.dashboard import options as opts
from evolutionary_neural_networks.dashboard.gpu import gpu_status
from evolutionary_neural_networks.dashboard.replays import RawBody, ReplayJobs


@dataclasses.dataclass(frozen=True)
class Route:
    method: str
    pattern: str
    handler: Callable  # (server, params: dict, query: dict, body: dict | None) -> JSON-able

    def match(self, method: str, parts: list[str]) -> dict | None:
        """The path parameters if this route handles the request, else None."""
        if method != self.method:
            return None
        pattern = [p for p in self.pattern.split("/") if p]
        rest = bool(pattern) and pattern[-1] == "*"
        if rest:
            pattern.pop()
        if len(parts) < len(pattern) or (len(parts) > len(pattern) and not rest):
            return None
        params = {}
        for want, got in zip(pattern, parts, strict=False):
            if want.startswith("{") and want.endswith("}"):
                params[want[1:-1]] = got
            elif want != got:
                return None
        return params


# ----- GET -----


def _options(server, params, query, body):
    return opts.schemas()


def _experiments(server, params, query, body):
    return server.experiments.list()


def _runs(server, params, query, body):
    return server.runs.list()


def _gpu(server, params, query, body):
    return gpu_status()


def _viewer(server, params, query, body):
    return server.viewer.status() if server.viewer else None


def _run_detail(server, params, query, body):
    return server.runs.detail(params["run"])


def _run_metrics(server, params, query, body):
    return server.runs.metrics(params["run"], float(query.get("since", ["-1"])[0]))


def _run_bench(server, params, query, body):
    return server.runs.bench(params["run"])


def _run_log(server, params, query, body):
    lines = max(1, min(2000, int(query.get("lines", ["200"])[0])))
    return {"log": server.runs.log(params["run"], lines)}


# ----- POST -----


def _experiment_save(server, params, query, body):
    return server.experiments.save(
        body.get("name"), body.get("description", ""), body.get("options", {}), server.project, body.get("old_name")
    )


def _experiment_delete(server, params, query, body):
    server.experiments.delete(body.get("name"))
    return {"ok": True}


def _need_viewer(server) -> None:
    if server.viewer is None:
        raise ValueError("this dashboard has no world viewer")


def _viewer_start(server, params, query, body):
    _need_viewer(server)
    return server.viewer.start(body.get("snapshot"), body.get("rank"), body.get("seed"))


def _viewer_stop(server, params, query, body):
    _need_viewer(server)
    server.viewer.stop()
    return {"ok": True}


def _viewer_other(server, params, query, body):
    _need_viewer(server)
    raise KeyError("api/viewer")


def _run_start(server, params, query, body):
    kind = body.get("kind") or "train"
    return {"run": server.runs.start(body.get("experiment"), body.get("options", {}), body.get("name"), kind=kind)}


def _run_stop(server, params, query, body):
    server.runs.stop(params["run"])
    return {"ok": True}


def _run_resume(server, params, query, body):
    nested = body.get("options") if isinstance(body.get("options"), dict) else {}
    steps = body.get("steps")
    if steps is None:
        steps = body.get("generations")
    if steps is None:
        steps = nested.get("generations")
    if steps is None:
        steps = nested.get("steps")
    server.runs.resume(params["run"], steps)
    return {"ok": True}


def _run_notes(server, params, query, body):
    server.runs.set_notes(params["run"], body.get("notes", ""))
    return {"ok": True}


_REPLAYS_LOCK = threading.Lock()


def _replays(server) -> ReplayJobs:
    """The run's replay job manager, made on first use (the dashboard __main__ passes one in).

    server.py keeps ReplayJobs on replay_jobs and the branch manager on replays; a bare
    namespace (tests) may have neither, so creation is lazy and thread-safe.
    """
    jobs = getattr(server, "replay_jobs", None)
    if jobs is None and isinstance(getattr(server, "replays", None), ReplayJobs):
        jobs = server.replays
        server.replay_jobs = jobs
    if jobs is None:
        with _REPLAYS_LOCK:
            jobs = getattr(server, "replay_jobs", None)
            if jobs is None:
                jobs = ReplayJobs(server.project, server.runs.root)
                server.replay_jobs = jobs
                if getattr(server, "replays", None) is None:
                    server.replays = jobs
    return jobs


def _run_replays(server, params, query, body):
    return _replays(server).list(params["run"])


def _run_replay_start(server, params, query, body):
    body = body or {}
    job = _replays(server).start(
        params["run"],
        body.get("genome") or body.get("genome_file"),
        body.get("rank"),
        body.get("seed"),
        steps=body.get("steps"),
        benchmark=body.get("benchmark"),
        group_mode=body.get("group_mode"),
        activity=body.get("activity"),
    )
    return 202, job


def _run_replay_file(server, params, query, body):
    path = _replays(server).file_path(params["run"], params["name"])
    return RawBody(path.read_bytes(), filename=params["name"])


def _run_replay_data(server, params, query, body):
    return _replays(server).data(params["run"], params["name"])


def _branch_create(server, params, query, body):
    body = body or {}
    return {
        "id": server.replays.create_branch(
            params["run"],
            params["name"],
            body.get("step"),
            body.get("seed"),
            body.get("edits"),
            body.get("branch_config"),
        )
    }


def _step0_map_name(value):
    """The step-0 `map` body value as a create_branch0 map name ("empty", "random", or a saved name)."""
    if value is None:
        return "random"
    if isinstance(value, str):
        if not value:
            raise ValueError("map must not be empty")
        return value
    if isinstance(value, dict):  # the web editor shape: {"kind": "empty"|"random"|"saved", "name"?}
        kind = value.get("kind")
        if kind in ("empty", "random"):
            return kind
        if kind == "saved":
            name = value.get("name")
            if not isinstance(name, str) or not name:
                raise ValueError("a saved map needs a name")
            return name
        raise ValueError("map kind must be 'empty', 'random', or 'saved'")
    raise ValueError("map must be 'empty', 'random', a saved map name, or an object with a 'kind'")


def _branch0_create(server, params, query, body):
    body = body or {}
    if not isinstance(body, dict):
        raise ValueError("send a JSON object")
    if body.get("seed") is None:
        raise ValueError("seed is required")
    benchmark = body.get("benchmark")
    if benchmark is not None and not isinstance(benchmark, str):
        raise ValueError("benchmark must be a string")
    return {
        "id": server.replays.create_branch0(
            params["run"],
            body.get("seed"),
            _step0_map_name(body.get("map")),
            benchmark,
            body.get("edits"),
            body.get("branch_config"),
        )
    }


def _map_save(server, params, query, body):
    body = body or {}
    if not isinstance(body, dict):
        raise ValueError("send a JSON object")
    name = body.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("name is required")
    branch_id = body.get("branch_id")
    if branch_id is not None and not isinstance(branch_id, str):
        raise ValueError("branch_id must be a string")
    replay = body.get("replay")
    if replay is not None and not isinstance(replay, str):
        raise ValueError("replay must be a string")
    return server.replays.save_map(params["run"], name, branch_id=branch_id, step=body.get("step", 0), replay=replay)


def _branch_control(server, params, query, body):
    return server.replays.control(params["run"], params["id"], body.get("action"), body.get("edits"), body.get("n"))


def _branch_state(server, params, query, body):
    return server.replays.state(params["run"], params["id"])


_MAP_BENCHMARK_TIMEOUT = 120

# Runs in a child process (see _map_benchmark): imports bench.maps and bench.arena there, where JAX and
# NumPy are welcome, and prints exactly one JSON line: {"benchmark": ..., "committed": false} on success
# or {"error": ..., "error_type": ...} on failure. The payload on stdin is
# {name, base, rules, terrain?, source: {run, map} | {map} | null, project, maps_dir}.
_MAP_BENCHMARK_CHILD = """
import json
import pathlib
import re
import sys


def _segment(value, what):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value) or ".." in value:
        raise ValueError(f"bad {what} {value!r}")
    return value


def _source_terrain(source, project, maps_dir):
    import numpy as np

    from evolutionary_neural_networks.bench import maps as map_module

    if isinstance(source, str) and "/" not in source:
        return map_module.load_map(source, maps_dir=maps_dir)[1]
    if isinstance(source, str):
        source = {"run": source.split("/", 1)[0], "map": source.split("/", 1)[1]}
    if not isinstance(source, dict):
        raise ValueError("source_map must name a saved map or carry a terrain")
    run, map_name = source.get("run"), source.get("map") or source.get("name")
    if run:
        path = pathlib.Path(project) / "runs" / _segment(run, "run") / "maps" / f"{_segment(map_name, 'map')}.npz"
        if not path.is_file():
            raise KeyError(str(path))
        with np.load(path) as data:
            return {key: data[key] for key in data.files}
    if map_name:
        return map_module.load_map(map_name, maps_dir=maps_dir)[1]
    raise ValueError("source_map must name a saved map or carry a terrain")


try:
    payload = json.load(sys.stdin)
    from evolutionary_neural_networks.bench import maps as map_module
    from evolutionary_neural_networks.bench.arena import BENCHMARKS

    terrain = payload.get("terrain")
    if terrain is None and payload.get("source") is not None:
        terrain = _source_terrain(payload["source"], payload.get("project") or ".", payload.get("maps_dir"))
    if terrain is None:
        raise ValueError("send source_map (a saved map) or terrain (an editor payload)")
    benchmark = map_module.save_benchmark(
        payload.get("name"),
        payload.get("base"),
        payload.get("rules") or {},
        terrain,
        maps_dir=payload.get("maps_dir"),
        benchmarks=BENCHMARKS,
    )
    print(json.dumps({"benchmark": benchmark, "committed": False}))
except KeyError as exc:
    print(json.dumps({"error": str(exc), "error_type": "KeyError"}))
except Exception as exc:  # every child failure becomes one JSON line the server can map to a 400
    print(json.dumps({"error": str(exc), "error_type": type(exc).__name__}))
"""


def _child_source(source):
    """The child payload's source: {run, map} for a runs-local map, {map} for a bench map, else unchanged."""
    if isinstance(source, str):
        if "/" in source:
            run, _, map_name = source.partition("/")
            return {"run": run, "map": map_name}
        return {"map": source}
    if isinstance(source, dict):
        out = {}
        if source.get("run"):
            out["run"] = source["run"]
        map_name = source.get("map") or source.get("name")
        if map_name:
            out["map"] = map_name
        return out
    return source


def _json_default(value):
    """JSON for payload values a direct caller handed us as arrays (duck-typed, so no NumPy import here)."""
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return tolist()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def _map_benchmark(server, params, query, body):
    """Makes a saved map into the next version of a map benchmark in bench/maps/ (ADR 0008, section 6).

    Body: {source_map?, terrain?, base, rules?}. source_map names a runs-local saved map
    ({"run", "map"}) or an existing bench map; terrain is an editor payload of food/poison/water/
    patch_centers lists. Returns the new benchmark name; committed is always false, because the two new
    files are written but not committed for the user.

    The writing happens in a child process, never here: bench.maps imports NumPy at module level and its
    BENCHMARKS lookup imports bench.arena, which imports JAX, and the dashboard server process must import
    neither. The child prints one JSON line; its errors come back as ValueError (400), or KeyError (404)
    for a missing saved map, with the child's message."""
    body = body or {}
    project = pathlib.Path(server.project)
    maps_dir = project / "src" / "evolutionary_neural_networks" / "bench" / "maps"
    terrain = body.get("terrain")
    source = body.get("source_map", body.get("source"))
    if terrain is None and isinstance(source, dict) and isinstance(source.get("terrain"), dict):
        terrain = source["terrain"]
    if terrain is None and source is None:
        raise ValueError("send source_map (a saved map) or terrain (an editor payload)")
    payload = {
        "name": params["name"],
        "base": body.get("base"),
        "rules": body.get("rules") or {},
        "terrain": terrain,
        "source": None if terrain is not None else _child_source(source),
        "project": str(project),
        "maps_dir": str(maps_dir),
    }
    env = dict(os.environ)
    src = str(project / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.3")  # the child imports JAX through bench.arena
    try:
        done = subprocess.run(
            [sys.executable, "-c", _MAP_BENCHMARK_CHILD],
            input=json.dumps(payload, default=_json_default),
            capture_output=True,
            text=True,
            cwd=project,
            env=env,
            timeout=_MAP_BENCHMARK_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        raise ValueError(f"map benchmark timed out after {_MAP_BENCHMARK_TIMEOUT}s") from None
    lines = [line for line in (done.stdout or "").splitlines() if line.strip()]
    result = None
    if lines:
        try:
            result = json.loads(lines[-1])
        except ValueError:
            result = None
    if not isinstance(result, dict):
        detail = (done.stderr or done.stdout or "").strip()[-500:]
        raise ValueError(f"map benchmark failed: {detail}" if detail else "map benchmark failed in child process")
    if "error" in result:
        message = str(result["error"])
        if result.get("error_type") in ("KeyError", "FileNotFoundError"):
            raise KeyError(message)
        raise ValueError(message)
    benchmark = result.get("benchmark")
    if not isinstance(benchmark, str) or not benchmark:
        raise ValueError("map benchmark child returned no benchmark name")
    return {"benchmark": benchmark, "committed": False}


ROUTES = (
    Route("GET", "/api/options", _options),
    Route("GET", "/api/experiments", _experiments),
    Route("GET", "/api/runs", _runs),
    Route("GET", "/api/gpu", _gpu),
    Route("GET", "/api/viewer", _viewer),
    Route("GET", "/api/runs/{run}", _run_detail),
    Route("GET", "/api/runs/{run}/metrics", _run_metrics),
    Route("GET", "/api/runs/{run}/bench", _run_bench),
    Route("GET", "/api/runs/{run}/log", _run_log),
    Route("POST", "/api/experiments/save", _experiment_save),
    Route("POST", "/api/experiments/delete", _experiment_delete),
    Route("POST", "/api/viewer/start", _viewer_start),
    Route("POST", "/api/viewer/stop", _viewer_stop),
    Route("POST", "/api/viewer/*", _viewer_other),
    Route("POST", "/api/runs/start", _run_start),
    Route("POST", "/api/runs/{run}/stop", _run_stop),
    Route("POST", "/api/runs/{run}/resume", _run_resume),
    Route("POST", "/api/runs/{run}/notes", _run_notes),
    Route("GET", "/api/runs/{run}/replays", _run_replays),
    Route("GET", "/api/runs/{run}/replays/{name}", _run_replay_file),
    Route("GET", "/api/runs/{run}/replays/{name}/data", _run_replay_data),
    Route("POST", "/api/runs/{run}/replays", _run_replay_start),
    Route("POST", "/api/runs/{run}/replays/{name}/branch", _branch_create),
    Route("POST", "/api/runs/{run}/branches", _branch0_create),
    Route("POST", "/api/runs/{run}/maps", _map_save),
    Route("POST", "/api/runs/{run}/branches/{id}/control", _branch_control),
    Route("GET", "/api/runs/{run}/branches/{id}/state", _branch_state),
    Route("POST", "/api/maps/{name}/benchmark", _map_benchmark),
)


def match(method: str, parts: list[str]) -> tuple[Callable, dict] | None:
    """The handler and path parameters for a request, or None."""
    for route in ROUTES:
        params = route.match(method, parts)
        if params is not None:
            return route.handler, params
    return None
