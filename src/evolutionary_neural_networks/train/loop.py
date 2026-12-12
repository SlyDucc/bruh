"""Headless evolution run: step the world, log metrics, save snapshots, and score each snapshot on food-v1.

A run directory holds:

- config.json: the world config, brain types and shares (written by the first start).
- metrics.jsonl: one row per chunk (means over the chunk), plus "event" rows for starts and stops.
- snapshots/stepNNNNNNNN.pkl: the whole world state, loadable with --load in the viewer, trainer and benchmark.
- bench/stepNNNNNNNN.json: full food-v1 results for that snapshot.
- bench.jsonl: one row per scored snapshot (food and skill of each group), the learning curve.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import pathlib
import signal
import time
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks import snapshot
from evolutionary_neural_networks.viewer import encode
from evolutionary_neural_networks.world import stepper
from evolutionary_neural_networks.world.cli import WorldSetup


@dataclasses.dataclass
class TrainOptions:
    steps: int  # world steps to run in this call (added to the loaded snapshot's step, if any)
    chunk: int = 256  # world steps per compiled call and per metrics row
    snapshot_every: int = 10_000  # save (and score) when the world step is a multiple of this, and at the end
    bench_seeds: int = 8  # 0 turns the benchmark off
    bench_agents: int = 8  # agents scored for each brain type
    bench_steps: int = 400
    bench_batch: int = 64

    def check(self) -> None:
        if min(self.steps, self.chunk, self.snapshot_every) < 1:
            raise ValueError("--steps, --chunk and --snapshot-every must be at least 1")
        bench = min(self.bench_agents, self.bench_steps, self.bench_batch)
        if self.bench_seeds < 0 or (self.bench_seeds > 0 and bench < 1):
            raise ValueError("--bench-seeds must be 0 or more; the other --bench-* options at least 1")


def _write_json(path: pathlib.Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, default=str))


def _curve_row(step: int, results: dict) -> dict:
    row = {"step": step, "bench_sec": results["elapsed_sec"]}
    for name, e in results["groups"].items():
        row[f"food_{name}"] = round(e["food"]["mean"], 3)
        if "food_share" in e:
            row[f"share_{name}"] = round(e["food_share"]["mean"], 5)
        row[f"skill_{name}"] = None if e["skill"] is None else round(e["skill"], 4)
    return row


class _Stop(Exception):
    pass


def _write_metrics(log, row: dict) -> None:
    log.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def _on_term(signum, frame):
    raise _Stop


def _make_scorer(setup, opts, out):
    scorer = None
    if opts.bench_seeds > 0:
        if setup.food and setup.shares:
            from evolutionary_neural_networks.bench.score import Scorer

            scorer = Scorer(
                setup.config, setup.brain_types, opts.bench_seeds, opts.bench_steps, opts.bench_agents, opts.bench_batch
            )
            out("compiling food-v1 and scoring the reference brains")
            scorer.references()  # compile errors and out-of-memory show now, not at the first snapshot
        else:
            out("benchmark off: food-v1 needs the food world with a mixed brain population")
    return scorer


def _save_snapshot(log_dir, setup, seed, scorer, snapshots, saved, out, step, world_state, score):
    path = log_dir / "snapshots" / f"step{step:08d}.pkl"
    snapshot.save(path, setup.config, setup.brain_types, world_state, {"step": step, "seed": seed}, setup.shares)
    snapshots.append(str(path))
    saved["step"] = step  # before scoring, so a stop during scoring does not save again
    msg = f"saved {path}"
    if score and scorer is not None:
        try:
            results = scorer.score(world_state, np.random.default_rng(step))
        except (KeyboardInterrupt, _Stop):
            raise
        except Exception as e:  # a failed score loses one point of the curve, not the run
            out(f"{msg}; food-v1 failed: {e!r}")
            return
        results["source"] = {"snapshot": str(path), "step": step, "agents": results["agents"]}
        _write_json(log_dir / "bench" / f"step{step:08d}.json", results)
        row = _curve_row(step, results)
        with open(log_dir / "bench.jsonl", "a") as f:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
        skills = ", ".join(
            f"{n} {row[f'skill_{n}']:.3f}" for n in setup.brain_types if row.get(f"skill_{n}") is not None
        )
        msg += f"; food-v1 skill: {skills or 'no living agents'} ({results['elapsed_sec']:.0f} s)"
    out(msg)


def _maybe_log_progress(setup, out, step, end, snapshot_every, means, t_last, steps_since, now):
    if now - t_last >= 30 or step == end or step % snapshot_every == 0:
        sps = steps_since / max(now - t_last, 1e-6)
        eta = (end - step) / sps if sps > 0 else math.inf
        counts = " ".join(f"{n_}={means[f'count_{n_}']:.0f}" for n_ in setup.brain_types if f"count_{n_}" in means)
        out(f"step {step:>9} {sps:6.1f} steps/s  agents {counts}  eta {eta / 60:5.1f} min")
        t_last, steps_since = now, 0
    return t_last, steps_since


def _run_steps(setup, opts, log, scorer, snapshots, saved, seed, log_dir, out, run_chunk, state, start, end, progress):
    step, interrupted = start, False
    progress["step"] = step  # the caller's stop row reads the real counter, even after a crash
    t_last = time.perf_counter()
    steps_since = 0
    try:
        while step < end:
            n = min(opts.chunk, end - step, opts.snapshot_every - step % opts.snapshot_every)
            new_state, means = run_chunk(state, jnp.int32(n))
            means = jax.device_get(means)
            state, step = new_state, step + n
            progress["step"] = step
            steps_since += n
            _write_metrics(log, {**encode.metrics_row(step, means), "time": round(time.time(), 1)})
            now = time.perf_counter()
            t_last, steps_since = _maybe_log_progress(
                setup, out, step, end, opts.snapshot_every, means, t_last, steps_since, now
            )
            if step % opts.snapshot_every == 0 or step == end:
                _save_snapshot(log_dir, setup, seed, scorer, snapshots, saved, out, step, state, True)
                t_last, steps_since = time.perf_counter(), 0  # scoring time is not world-stepping time
    except (KeyboardInterrupt, _Stop):
        interrupted = True
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # a second Ctrl+C or SIGTERM must not break the final save
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        out(f"stopping at step {step}")
        if saved["step"] != step:
            _save_snapshot(log_dir, setup, seed, scorer, snapshots, saved, out, step, state, False)
    return state, step, interrupted


def train(setup: WorldSetup, log_dir, opts: TrainOptions, out: Callable[[str], None] = print) -> dict:
    """Runs the evolution and returns {"start", "end", "snapshots", "interrupted"}.

    Ctrl+C or SIGTERM stops the run after the current chunk and saves a final snapshot (without scoring it).
    """
    opts.check()
    log_dir = pathlib.Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    config_path = log_dir / "config.json"
    if not config_path.exists():
        info = {"config": setup.config, "brain_types": list(setup.brain_types), "shares": setup.shares}
        _write_json(config_path, {**info, "time": time.time()})
    seed = setup.meta.get("seed", setup.config["INIT_RNG"])
    if setup.initial_state is not None:
        state = jax.device_put(setup.initial_state)
    else:
        state = stepper.make_init(setup.world)(jax.random.PRNGKey(seed))
    start = int(state.t)
    end = start + opts.steps
    scorer = _make_scorer(setup, opts, out)
    log = open(log_dir / "metrics.jsonl", "a", buffering=1)  # noqa: SIM115
    snapshots: list[str] = []
    saved = {"step": None}
    old_term = signal.signal(signal.SIGTERM, _on_term)
    old_int = signal.getsignal(signal.SIGINT)
    start_row = {"event": "start", "step": start, "end": end, "seed": seed, "pid": os.getpid(), "time": time.time()}
    _write_metrics(log, start_row)
    out(f"running steps {start} -> {end} in chunks of {opts.chunk}; logging to {log_dir}")
    t_start = time.perf_counter()
    step, interrupted = start, False
    progress = {"step": start}
    run_chunk = stepper.make_chunk(setup.world, setup.brain_types)
    try:
        state, step, interrupted = _run_steps(
            setup, opts, log, scorer, snapshots, saved, seed, log_dir, out, run_chunk, state, start, end, progress
        )
    finally:
        signal.signal(signal.SIGTERM, old_term)
        signal.signal(signal.SIGINT, old_int)
        _write_metrics(
            log, {"event": "stop", "step": progress["step"], "interrupted": interrupted, "time": time.time()}
        )
        log.close()
    out(f"done: {step - start} steps in {(time.perf_counter() - t_start) / 60:.1f} min")
    return {"start": start, "end": step, "snapshots": snapshots, "interrupted": interrupted}
