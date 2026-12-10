"""Runs of the evolution search (`evolutionary_neural_networks.es`): log.jsonl (one row for each generation) and
config.json. The dashboard only reads them; it cannot start or stop them.
"""

from __future__ import annotations

import pathlib
import re

from evolutionary_neural_networks.dashboard import procs
from evolutionary_neural_networks.dashboard.files import jsonl, read_json, rewind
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

    def detail(self, d: pathlib.Path) -> dict:
        return {"ablation": _ablation(d), "random_food": self._random_food(d)}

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
        else:
            status = "stopped"
        scored = next((r for r in reversed(rows) if "skill_top" in r), None)
        try:
            mtime = (d / "log.jsonl").stat().st_mtime
        except OSError:
            mtime = None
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
            "launches": 0,
            "from_dashboard": False,
        }

    def metrics(self, d: pathlib.Path, since: float) -> list[dict]:
        return [r for r in self._rows(d) if r["step"] > since]

    def bench(self, d: pathlib.Path) -> list[dict]:
        return [r for r in self._rows(d) if "skill_top" in r]  # the validation scores every bench_every
