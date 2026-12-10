"""Runs of the evolution search (`evolutionary_neural_networks.es`): log.jsonl (one row for each generation) and
config.json, plus (for dashboard launches) run.json and es.log, like the trainer kind.

The dashboard can start, stop, and continue a search. Continuing keeps the experiment from config.json and
changes only the number of generations; the child then takes the next generation from the last genome file,
as `resume_state` in the search does.
"""

from __future__ import annotations

import os
import pathlib
import re
import signal
import subprocess
import threading
import time

from evolutionary_neural_networks.dashboard import options as opts
from evolutionary_neural_networks.dashboard import procs
from evolutionary_neural_networks.dashboard.files import check_name, jsonl, read_json, rewind, write_json
from evolutionary_neural_networks.dashboard.kinds.base import RunKind

MODULE = "evolutionary_neural_networks.es"

_RANDOM_FOOD = re.compile(r"val random\s+(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")


def _ablation(d: pathlib.Path) -> dict | None:
    """The social ablation of a run (ablate-social.json), or None when it is missing or unreadable."""
    data = read_json(d / "ablate-social.json", None)
    if not isinstance(data, dict):
        return None
    return {
        "msg_zero_drop": data.get("msg_zero_drop"),
        "msg_shuffled_drop": data.get("msg_shuffled_drop"),
        "coop_best_gen": data.get("coop_best_gen"),
        "seeds": data.get("seeds", data.get("n")),
    }


def is_es_run(d: pathlib.Path) -> bool:
    """True if d holds an evolution search run (log.jsonl and config.json, no trainer metrics.jsonl)."""
    return (d / "log.jsonl").exists() and (d / "config.json").exists() and not (d / "metrics.jsonl").exists()


def es_live_outs() -> set[pathlib.Path]:
    """The run directories (resolved) that a running evolution search writes to (Linux /proc)."""
    return procs.live_outs(MODULE)


def es_rows(d: pathlib.Path) -> list[dict]:
    """The generation rows of an evolution search, in order, with "step" = generations done.

    A continued search appends to log.jsonl; its "sec" restarts at 0, and the row of each launch gets "launch".
    """
    rows, sec, launch = [], None, 0
    for r in jsonl(d / "log.jsonl"):
        if not isinstance(r.get("generation"), int):
            continue
        if sec is not None and r.get("sec", 0) < sec:
            launch += 1
        sec = r.get("sec", 0)
        rows.append({**r, "step": r["generation"] + 1, "launch": launch})
    return rewind(rows)


def _check(options: dict) -> None:
    """The checks the search itself makes at startup, on the values with the parser defaults filled in."""
    filled = {f["key"]: f["default"] for f in opts.ES.schema()}
    filled.update(options)
    if filled.get("genomes") and filled.get("snapshot"):
        raise ValueError("genomes and snapshot cannot both be given")
    if not 0 < filled["elites"] <= filled["population"]:
        raise ValueError("need 0 < elites <= population")
    if not 1 <= filled["bench_top"] <= filled["elites"]:
        raise ValueError("need 1 <= bench_top <= elites")
    for key in ("seeds", "generations", "bench_every", "bench_seeds", "steps", "batch"):
        if filled[key] is not None and filled[key] < 1:
            raise ValueError(f"{key} must be at least 1")
    if filled.get("speciate_reserve") is not None and filled["speciate_reserve"] < 0:
        raise ValueError("speciate_reserve must be at least 0")
    for key in ("crossover_rate", "crossover_overlap"):
        if filled.get(key) is not None and not 0.0 <= filled[key] <= 1.0:
            raise ValueError(f"{key} must be from 0.0 to 1.0")


def _pid_for_out(d: pathlib.Path) -> int | None:
    """The pid of a running search whose --out is d (Linux /proc), or None."""
    target = d.resolve()
    for proc in pathlib.Path("/proc").glob("[0-9]*"):
        try:
            cmd = [a.decode(errors="replace") for a in (proc / "cmdline").read_bytes().split(b"\0")]
        except OSError:
            continue
        if MODULE not in cmd:
            continue
        arg = next((cmd[i + 1] for i, a in enumerate(cmd[:-1]) if a == "--out"), None)
        arg = arg or next((a.removeprefix("--out=") for a in cmd if a.startswith("--out=")), None)
        if arg and ((proc / "cwd").resolve() / arg).resolve() == target:
            return int(proc.name)
    return None


def _config_map_hash(config: dict) -> str | None:
    """The terrain hash a config.json carries (MAP_TERRAIN_HASH in the merged config, or a
    terrain_hash/map_hash spelling in config or args), or None."""
    containers = [config.get("config"), config, config.get("args")]
    keys = ("MAP_TERRAIN_HASH", "MAP_HASH", "terrain_hash", "map_hash", "map_terrain_hash")
    for container in containers:
        if isinstance(container, dict):
            for key in keys:
                value = container.get(key)
                if isinstance(value, str) and value:
                    return value
    return None


def _map_uncommitted(project: pathlib.Path, benchmark: str) -> bool | None:
    """True if a map benchmark's bench/maps files are not tracked by git in the project repo,
    False if they are, None when the git check itself fails (5s timeout)."""
    stem = benchmark.removeprefix("map:")
    rels = [
        f"src/evolutionary_neural_networks/bench/maps/{stem}.npz",
        f"src/evolutionary_neural_networks/bench/maps/{stem}.json",
    ]
    try:
        result = subprocess.run(
            ["git", "-C", str(project), "ls-files", "--error-unmatch", "--", *rels],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.returncode != 0


class EsKind(RunKind):
    name = "es"
    log_name = "es.log"
    label = "an evolution search run"

    def __init__(self, ctx):
        super().__init__(ctx)
        self._cache: dict[str, tuple[tuple, list[dict]]] = {}
        self._random_cache: dict[str, tuple[tuple, float | None]] = {}

    def detect(self, d: pathlib.Path) -> bool:
        return is_es_run(d)

    def list_context(self) -> set[pathlib.Path]:
        return es_live_outs()

    def _rows(self, d: pathlib.Path) -> list[dict]:
        """es_rows(d), read again only when log.jsonl changes."""
        try:
            st = (d / "log.jsonl").stat()
        except OSError:
            return []
        key = (st.st_mtime_ns, st.st_size)
        with self.ctx.lock:
            hit = self._cache.get(d.name)
        if hit and hit[0] == key:
            return hit[1]
        rows = es_rows(d)
        with self.ctx.lock:
            self._cache[d.name] = (key, rows)
        return rows

    def _random_food(self, d: pathlib.Path) -> float | None:
        """The random baseline food of the run's benchmark, from the last "val random <num>" in es.log.

        The benchmark definition is outside the dashboard, so the printed line is what the server
        can read without importing the benchmark code. Cached by the log file's stat. Some launches
        write the log beside the run folder (runs/<name>.es.log) instead of inside it, so the inside
        file is checked first, then that sibling file.
        """
        for path in (d / "es.log", d.parent / f"{d.name}.es.log"):
            try:
                st = path.stat()
            except OSError:
                continue
            key = (str(path), st.st_mtime_ns, st.st_size)
            with self.ctx.lock:
                hit = self._random_cache.get(d.name)
            if hit and hit[0] == key:
                value = hit[1]
            else:
                try:
                    hits = _RANDOM_FOOD.findall(path.read_text(errors="replace"))
                except OSError:
                    continue
                value = float(hits[-1]) if hits else None
                with self.ctx.lock:
                    self._random_cache[d.name] = (key, value)
            if value is not None:
                return value
        return None

    def summary(self, d: pathlib.Path, list_ctx: set[pathlib.Path] | None) -> dict:
        run = read_json(d / "run.json", {}) or {}
        config = read_json(d / "config.json", {}) or {}
        args = config.get("args") or {}
        rows = self._rows(d)
        last = rows[-1] if rows else None
        # The newest launch ran generations first .. first + args["generations"] - 1.
        first = next((r["generation"] for r in rows if last and r["launch"] == last["launch"]), 0)
        end = first + args["generations"] if isinstance(args.get("generations"), int) else None
        step = last["step"] if last else 0
        live = es_live_outs() if list_ctx is None else list_ctx
        if d.resolve() in live:
            status = "running"
        elif end is not None and step >= end:
            status = "finished"
        elif run.get("exit_code") not in (None, 0):
            status = "failed"
        else:
            status = "stopped"
        scored = next((r for r in reversed(rows) if "skill_top" in r), None)
        try:
            mtime = (d / "log.jsonl").stat().st_mtime
        except OSError:
            mtime = None
        launches = run.get("launches") or []
        return {
            "name": d.name,
            "kind": "es",
            "experiment": args.get("benchmark"),
            "status": status,
            "step": step,
            "end": end,
            "time": mtime,
            "created": (d / "config.json").stat().st_mtime,
            "brain_types": [args["brain"]] if args.get("brain") else [],
            "bench": None,
            "skill": scored.get("skill_top") if scored else None,
            "notes": run.get("notes", ""),
            "launches": len(launches),
            "from_dashboard": bool(launches),
        }

    def metrics(self, d: pathlib.Path, since: float) -> list[dict]:
        return [r for r in self._rows(d) if r["step"] > since]

    def bench(self, d: pathlib.Path) -> list[dict]:
        return [r for r in self._rows(d) if "skill_top" in r]  # the validation scores every bench_every

    def detail(self, d: pathlib.Path) -> dict:
        """The map hash and not-committed flag for a run on a map benchmark (ADR 0008, section 6).

        config.json is {args, source, config}; a map benchmark's merged config carries
        MAP_TERRAIN_HASH. `map_hash` passes that hash through when present. `map_uncommitted` is
        present only for a map:* benchmark: true when its bench/maps files are not tracked by git
        in the project repo, false when they are; a failed git check omits the key.
        """
        config = read_json(d / "config.json", {}) or {}
        args = config.get("args") or {}
        out: dict = {"ablation": _ablation(d), "random_food": self._random_food(d)}
        terrain_hash = _config_map_hash(config)
        if terrain_hash:
            out["map_hash"] = terrain_hash
        raw = args.get("benchmark")
        names = [b.strip() for b in str(raw).split(",") if b.strip()] if raw else []
        maps = [b for b in names if b.startswith("map:")]
        if maps:
            flags = [_map_uncommitted(self.ctx.project, b) for b in maps]
            known = [f for f in flags if f is not None]
            if known:
                out["map_uncommitted"] = any(known)
        return out

    # ----- changes -----

    def _live_pid(self, run: dict, d: pathlib.Path) -> int | None:
        """The pid of the search writing this run, if one is running: the dashboard-launched pid, else /proc."""
        launches = run.get("launches") or []
        if run.get("pid") and launches and procs.process_alive(run["pid"], launches[-1].get("time"), MODULE):
            return run["pid"]
        return _pid_for_out(d)

    def _is_live(self, d: pathlib.Path, run: dict) -> bool:
        return self._live_pid(run, d) is not None or d.resolve() in es_live_outs()

    def _launch(self, d: pathlib.Path, run: dict, options: dict, from_generation: int | None = None) -> None:
        """Starts the search for `options` in run directory d and records it in run.json. Call with the lock."""
        argv = [self.ctx.python, "-m", MODULE, *opts.ES.to_argv(options)]
        argv += ["--out", str(d.relative_to(self.ctx.project))]
        env = dict(os.environ)
        env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(options.get("mem_fraction", opts.MEM_FRACTION["default"]))
        proc = procs.spawn_detached(argv, self.ctx.project, env, d / self.log_name)
        launch = {"time": time.time(), "options": options, "argv": argv[1:]}
        if from_generation is not None:
            launch["from_generation"] = from_generation
        run.setdefault("launches", []).append(launch)
        run["pid"] = proc.pid
        run["exit_code"] = None
        write_json(d / "run.json", run)
        threading.Thread(target=self._wait, args=(d, proc), daemon=True).start()

    def _wait(self, d: pathlib.Path, proc: subprocess.Popen) -> None:
        code = proc.wait()
        with self.ctx.lock:
            run = read_json(d / "run.json", {}) or {}
            if run.get("pid") == proc.pid:
                run["exit_code"] = code
                write_json(d / "run.json", run)

    def start(self, experiment: str | None, options: dict, run_name: str | None) -> str:
        """Launches a new evolution search; returns the run name."""
        if not isinstance(options, dict):
            raise ValueError("options must be an object")
        options = opts.ES.clean(options, self.ctx.project)
        _check(options)
        base = check_name(run_name) if run_name else check_name(experiment or "es")
        name = f"{base}-{time.strftime('%Y%m%d-%H%M%S')}"
        with self.ctx.lock:
            d = self.ctx.root / name
            if d.exists():
                raise ValueError(f"run {name} already exists; wait a second and try again")
            d.mkdir(parents=True)
            run = {"experiment": experiment, "created": time.time(), "notes": ""}
            self._launch(d, run, options)
        return name

    def _generations(self, body) -> int:
        """The requested number of generations (the only resume option that may change). Accepts the
        trainer payload {"steps": n} (what Runs.resume and POST /api/runs/<run>/resume send), or
        {"generations": n}, or {"options": {"generations": n}}; every other submitted option is ignored."""
        if not isinstance(body, dict):
            raise ValueError("generations must be a whole number of at least 1")
        nested = body.get("options") if isinstance(body.get("options"), dict) else {}
        raw = None
        for src in (nested, body):
            for key in ("generations", "steps"):
                if key in src:
                    raw = src[key]
                    break
            if key in src:
                break
        if isinstance(raw, bool) or raw is None or raw == "":
            raise ValueError("generations must be a whole number of at least 1")
        cleaned = opts.ES.clean({"generations": raw}, self.ctx.project)
        if "generations" not in cleaned:
            raise ValueError("generations must be a whole number of at least 1")
        return cleaned["generations"]

    def resume(self, d: pathlib.Path, body: dict) -> None:
        """Continues the search in the same directory: config.json options plus the last genome file,
        with only the number of generations taken from the request."""
        generations = self._generations(body)
        rows = self._rows(d)
        from_generation = rows[-1]["generation"] + 1 if rows else 0
        with self.ctx.lock:
            run = read_json(d / "run.json", {}) or {}
            if self._is_live(d, run):
                raise ValueError("the evolution search run is still running")
            config = read_json(d / "config.json", {}) or {}
            saved = config.get("args") or {}
            if not saved:
                raise ValueError("the evolution search run has no config.json options to continue from")
            genome = next((d / f for f in ("genomes.npz", "genomes-best.npz") if (d / f).is_file()), None)
            if genome is None:
                raise ValueError("the evolution search run has no genome file to continue from")
            fields = {f["key"] for f in opts.ES.schema()}
            options = {k: v for k, v in saved.items() if k in fields and k not in ("genomes", "snapshot")}
            launches = run.get("launches") or []
            last = launches[-1].get("options", {}) if launches else {}
            if "mem_fraction" in last:
                options["mem_fraction"] = last["mem_fraction"]
            try:
                rel = str(genome.relative_to(self.ctx.project))
            except ValueError:
                rel = str(genome)
            options["genomes"], options["generations"] = rel, generations
            options = opts.ES.clean(options, self.ctx.project)
            _check(options)
            self._launch(d, run, options, from_generation=from_generation)

    def stop(self, d: pathlib.Path) -> None:
        """Asks the search to stop (SIGTERM): the search process ends."""
        run = read_json(d / "run.json", {}) or {}
        pid = self._live_pid(run, d)
        if pid is None:
            raise ValueError("the evolution search run is not running")
        os.kill(pid, signal.SIGTERM)
