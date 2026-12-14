"""Benchmark the live sandbox simulation.

Run from the repository root with ``PYTHONPATH=src``:

    python scripts/bench_sandbox.py
    python scripts/bench_sandbox.py --breakdown
    python scripts/bench_sandbox.py --grid 12 12 12 --agents 8 --steps 50

Defaults are CPU-safe and small (8x8x8, 0 agents). ``--breakdown`` also
starts the HTTP server on the requested port, resumes the world, and
reports live-edit and pause/resume/reset control latencies alongside the
direct step timings, so a missed bar can be attributed to stepping,
editing, or control handling.

Port 8080 is the viewer's default port and is always rejected, so
benchmarks and tests use port 0 (ephemeral, the default) or any
port >= 8090 to avoid colliding with a running viewer.

Contract fields (``compile_count`` and friends) are reported when the
simulation provides them; on a pre-contract tree the same timings print
with ``n/a`` for telemetry that does not exist yet.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request

MIN_MANUAL_PORT = 8090
SACRED_PORT = 8080


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse bench arguments. Port 0 (ephemeral) or >= 8090 only; 8080 is rejected."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", nargs=3, type=int, default=[8, 8, 8], metavar=("X", "Y", "Z"))
    parser.add_argument("--agents", type=int, default=0, help="agents to spawn (reactive, homogeneous)")
    parser.add_argument("--agent-kinds", default=None, help="comma-separated kinds overriding --agents count")
    parser.add_argument("--steps", type=int, default=20, help="measured step_once calls after warm-up")
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--physics-ticks", type=int, default=4)
    parser.add_argument("--preset", default="empty")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tps", type=float, default=30.0)
    parser.add_argument("--port", type=int, default=0, help="0 = ephemeral; otherwise must be >= 8090")
    parser.add_argument("--edits", type=int, default=20, help="live edits measured with --breakdown")
    parser.add_argument("--controls", type=int, default=10, help="pause/resume pairs measured with --breakdown")
    parser.add_argument("--breakdown", action="store_true", help="also measure HTTP edit/control latencies")
    args = parser.parse_args(argv)
    if args.port == SACRED_PORT:
        parser.error("--port 8080 is the viewer's default port; use 0 (ephemeral) or >= 8090")
    if args.port != 0 and args.port < MIN_MANUAL_PORT:
        parser.error(f"--port must be 0 (ephemeral) or >= {MIN_MANUAL_PORT} (8080 is the viewer's default port)")
    if args.physics_ticks < 1 or args.physics_ticks > 16:
        parser.error("--physics-ticks must be in 1..16")
    if args.steps < 1 or args.agents < 0 or args.edits < 0 or args.controls < 0:
        parser.error("--steps must be >= 1 and counts must be >= 0")
    return args


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    rank = math.ceil(pct / 100.0 * len(ordered))
    return float(ordered[max(0, rank - 1)])


def _summarize(label: str, values_ms: list[float]) -> None:
    if not values_ms:
        print(f"{label}: no samples")
        return
    print(
        f"{label}: n={len(values_ms)} median={statistics.median(values_ms):.1f} ms "
        f"p95={_percentile(values_ms, 95):.1f} ms max={max(values_ms):.1f} ms"
    )


# The bench server is loopback-only; never route it through an ambient http_proxy.
_LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _post_control(base: str, cmd: dict) -> tuple[int, dict, float]:
    request = urllib.request.Request(
        base + "/api/control",
        data=json.dumps(cmd).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    try:
        with _LOOPBACK_OPENER.open(request) as response:
            return response.status, json.loads(response.read() or b"{}"), (time.perf_counter() - started) * 1000.0
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read() or b"{}"), (time.perf_counter() - started) * 1000.0


def _get_json(base: str, path: str) -> dict:
    with _LOOPBACK_OPENER.open(base + path) as response:
        return json.loads(response.read() or b"{}")


def _wait_until(predicate, what: str, timeout_s: float = 120.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise RuntimeError(f"timed out waiting for {what}")


def _spawn_agents(sim, args: argparse.Namespace, rng: random.Random) -> None:
    if args.agent_kinds:
        kinds = [kind.strip() for kind in args.agent_kinds.split(",") if kind.strip()]
    else:
        kinds = ["reactive"] * args.agents
    size_x, size_y, size_z = (int(v) for v in args.grid)
    for kind in kinds:
        x = rng.randrange(1, max(2, size_x - 1))
        y = max(1, size_y // 2)
        z = rng.randrange(1, max(2, size_z - 1))
        sim.control({"action": "spawn_agent", "x": x, "y": y, "z": z, "kind": kind, "facing": 0})


def _telemetry(status: dict, key: str) -> str:
    return str(status[key]) if key in status else "n/a"


def _run_breakdown(sim, args: argparse.Namespace, rng: random.Random) -> None:
    """Measure HTTP edit/control latencies against a running sim on the bench port."""
    from evolutionary_neural_networks.viewer.server import ViewerServer

    server = ViewerServer(("127.0.0.1", int(args.port)), sim, page="matter_viewer.html")
    base = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print(f"server: {base}")
    try:
        code, body, _ = _post_control(base, {"action": "resume"})
        if code != 200:
            print(f"resume failed: http={code} {body}")
            return
        _wait_until(lambda: int(_get_json(base, "/api/status").get("step", 0)) >= 1, "first running step")

        names = sim.info()["palette"]["names"]
        soil = int(names.index("soil")) if "soil" in names else 0
        size_x, size_y, size_z = (int(v) for v in args.grid)
        undo_before = int(_get_json(base, "/api/status").get("undo_depth", 0))
        edit_ms: list[float] = []
        for _ in range(args.edits):
            edit = {
                "op": "paint",
                "x": rng.randrange(1, max(2, size_x - 1)),
                "y": max(1, size_y - 2),
                "z": rng.randrange(1, max(2, size_z - 1)),
                "material": soil,
            }
            code, _, elapsed = _post_control(base, {"action": "edit", "edit": edit})
            if code == 200:
                edit_ms.append(elapsed)
            else:
                print(f"edit failed: http={code}")
        undo_after = int(_get_json(base, "/api/status").get("undo_depth", 0))
        _summarize("http edit", edit_ms)
        print(f"http edit dropped: {args.edits - len(edit_ms)} (undo_depth delta {undo_after - undo_before})")

        pause_ms: list[float] = []
        resume_ms: list[float] = []
        for _ in range(args.controls):
            for action, bucket in (("pause", pause_ms), ("resume", resume_ms)):
                code, _, elapsed = _post_control(base, {"action": action})
                if code == 200:
                    bucket.append(elapsed)
        _summarize("http pause", pause_ms)
        _summarize("http resume", resume_ms)

        reset_ms: list[float] = []
        _post_control(base, {"action": "pause"})
        for _ in range(min(10, max(1, args.controls))):
            code, _, elapsed = _post_control(base, {"action": "reset", "seed": args.seed})
            if code == 200:
                reset_ms.append(elapsed)
        _summarize("http reset", reset_ms)
    finally:
        server.shutdown()
        server.server_close()


def _build_sim(args: argparse.Namespace):
    """Build the SandboxSimulation for bench args (imports deferred so --help stays clean)."""
    from evolutionary_neural_networks.viewer.sandbox.sim import SandboxSimConfig, SandboxSimulation

    config_kwargs: dict = {}
    if "warmup" in SandboxSimConfig.__dataclass_fields__:
        config_kwargs["warmup"] = False
    return SandboxSimulation(
        SandboxSimConfig(
            size_x=int(args.grid[0]),
            size_y=int(args.grid[1]),
            size_z=int(args.grid[2]),
            num_agents=max(int(args.agents), 8),
            seed=int(args.seed),
            physics_ticks=int(args.physics_ticks),
            max_tps=float(args.max_tps),
            preset=args.preset,
            **config_kwargs,
        )
    )


def _prepare_sim(sim, args: argparse.Namespace, rng: random.Random) -> None:
    """Apply physics_ticks, spawn agents, and run the warm-up steps."""
    try:
        sim.control({"action": "set", "physics_ticks": int(args.physics_ticks)})
    except ValueError:
        print("note: set physics_ticks unsupported on this tree; config value used")
    _spawn_agents(sim, args, rng)
    for _ in range(int(args.warmup_steps)):
        sim.step_once()


def _measure_steps(sim, args: argparse.Namespace) -> list[float]:
    """Time the measured step_once calls after warm-up."""
    step_ms: list[float] = []
    for _ in range(int(args.steps)):
        tick = time.perf_counter()
        sim.step_once()
        step_ms.append((time.perf_counter() - tick) * 1000.0)
    return step_ms


def _print_benchmark_summary(args: argparse.Namespace, status_before: dict, status_after: dict, step_ms) -> None:
    """Print grid/telemetry/compile-delta/step timing lines."""
    print(f"grid={list(args.grid)} agents={args.agents} preset={args.preset} physics_ticks={args.physics_ticks}")
    print(
        f"device={_telemetry(status_after, 'device')} "
        f"compile_state={_telemetry(status_after, 'compile_state')} "
        f"compile_label={_telemetry(status_after, 'compile_label')!r} "
        f"compile_elapsed_s={_telemetry(status_after, 'compile_elapsed_s')} "
        f"last_step_ms={_telemetry(status_after, 'last_step_ms')}"
    )
    compile_before = status_before.get("compile_count")
    if isinstance(compile_before, int) and isinstance(status_after.get("compile_count"), int):
        print(
            f"compile_count: {compile_before} -> {status_after['compile_count']} (delta "
            f"{status_after['compile_count'] - compile_before} over {args.steps} measured steps)"
        )
    else:
        print("compile_count: n/a (pre-contract status)")
    _summarize("step_once", step_ms)


def main(argv: list[str] | None = None) -> int:
    """Build the sim, warm it, measure steps, and optionally break out HTTP latencies."""
    args = parse_args(argv)
    sim = _build_sim(args)
    started_here = False
    try:
        rng = random.Random(int(args.seed) + 777)
        _prepare_sim(sim, args, rng)
        status_before = sim.status()
        step_ms = _measure_steps(sim, args)
        status_after = sim.status()
        _print_benchmark_summary(args, status_before, status_after, step_ms)
        if args.breakdown:
            sim.start()
            started_here = True
            _run_breakdown(sim, args, rng)
        return 0
    finally:
        # The loop thread is only joined when this process started it.
        if started_here:
            try:
                sim.stop(timeout=5)
            except Exception:
                pass


if __name__ == "__main__":
    sys.exit(main())
