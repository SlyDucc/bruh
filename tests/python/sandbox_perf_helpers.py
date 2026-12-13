"""Shared helpers for the sandbox perf/recompile test files (no tests live here)."""

import dataclasses
import json
import math
import random
import threading
import time
import urllib.error
import urllib.request

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.bodies import Bodies
from evolutionary_neural_networks.matter.cells import Cells
from evolutionary_neural_networks.matter.step import DEFAULT_PASSES, run_ticks
from evolutionary_neural_networks.viewer.sandbox_sim import SandboxSimConfig, SandboxSimulation
from evolutionary_neural_networks.viewer.server import ViewerServer

SMALL = (8, 8, 8)
MEDIUM = (12, 12, 12)
LARGE = (32, 16, 32)
SEED = 42
MIXED_KINDS = (
    "random",
    "reactive",
    "wait_near_water",
    "chain",
    "fixed",
    "adaptive",
    "dam_builder",
    "step_builder",
)


def _expected_device() -> str:
    return "gpu" if jax.default_backend() in ("gpu", "cuda", "rocm") else "cpu"


def _make_sim(
    size=SMALL,
    *,
    seed: int = SEED,
    preset: str | None = "empty",
    num_agents: int = 8,
    physics_ticks: int = 4,
    max_tps: float = 10.0,
    warmup: bool | None = None,
) -> SandboxSimulation:
    """Build a SandboxSimulation; `warmup=None` leaves the contract default in place."""
    kwargs: dict = {}
    if warmup is not None:
        kwargs["warmup"] = warmup
    return SandboxSimulation(
        SandboxSimConfig(
            size_x=size[0],
            size_y=size[1],
            size_z=size[2],
            num_agents=num_agents,
            seed=seed,
            physics_ticks=physics_ticks,
            max_tps=max_tps,
            preset=preset,
            **kwargs,
        )
    )


def _assert_status_contract(status: dict, *, device: str | None = None) -> None:
    """Assert every telemetry field brief 273 section 1.2 adds to `status()`."""
    expected = _expected_device() if device is None else device
    assert status.get("device") == expected, f"status device missing/wrong: {status.get('device')!r}"
    physics_ticks = status.get("physics_ticks")
    assert isinstance(physics_ticks, int) and not isinstance(physics_ticks, bool)
    assert 1 <= physics_ticks <= 16, f"physics_ticks out of range: {physics_ticks!r}"
    assert status.get("compile_state") in ("idle", "warming", "compiling", "ready"), status.get("compile_state")
    assert isinstance(status.get("compile_label"), str)
    elapsed = status.get("compile_elapsed_s")
    assert isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool) and elapsed >= 0
    if status["compile_state"] in ("idle", "ready"):
        assert float(elapsed) == 0.0, "compile_elapsed_s must be 0.0 when idle/ready"
    compile_count = status.get("compile_count")
    assert isinstance(compile_count, int) and not isinstance(compile_count, bool) and compile_count >= 0
    last_step = status.get("last_step_ms")
    assert isinstance(last_step, (int, float)) and not isinstance(last_step, bool) and last_step >= 0
    assert round(float(last_step), 1) == float(last_step), "last_step_ms must be rounded to 1 decimal"


def _compile_count(sim) -> int:
    status = sim.status()
    assert "compile_count" in status, "status() missing compile_count (brief 273 section 1.2)"
    return int(status["compile_count"])


def _p95_ms(values: list[float]) -> float:
    """Nearest-rank p95 of millisecond samples."""
    assert values, "no latency samples"
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return float(ordered[max(0, rank - 1)])


def _positions(rng: random.Random, size, count: int) -> list[tuple[int, int, int]]:
    """Seeded distinct interior spawn cells."""
    xs = list(range(1, size[0] - 1))
    zs = list(range(1, size[2] - 1))
    cells = [(rng.choice(xs), max(1, size[1] // 2), rng.choice(zs)) for _ in range(count * 4)]
    seen: list[tuple[int, int, int]] = []
    for cell in cells:
        if cell not in seen:
            seen.append(cell)
        if len(seen) == count:
            return seen
    raise AssertionError("could not draw enough distinct spawn cells")


def _soil_id(sim) -> int:
    names = sim.info()["palette"]["names"]
    assert "soil" in names, "catalog palette has no soil material"
    return int(names.index("soil"))


def _spawn(sim, kinds: list[str], size, rng: random.Random) -> None:
    for kind, (x, y, z) in zip(kinds, _positions(rng, size, len(kinds)), strict=True):
        status = sim.control({"action": "spawn_agent", "x": x, "y": y, "z": z, "kind": kind, "facing": 0})
        assert isinstance(status, dict)


def _reset(sim, seed: int = SEED) -> None:
    """Synchronous direct reset for unstarted sims (the loop thread owns HTTP reset)."""
    sim.reset_state(seed)


def _bits(arr) -> np.ndarray:
    """Raw bits of a field array so bfloat16 values compare bit-for-bit."""
    values = np.asarray(arr)
    try:
        return values.view(np.uint16)
    except (TypeError, ValueError):
        return np.asarray(values, dtype=np.float32).view(np.uint32)


def _assert_cells_equal(first: Cells, second: Cells) -> None:
    for field in dataclasses.fields(Cells):
        np.testing.assert_array_equal(
            _bits(getattr(first, field.name)), _bits(getattr(second, field.name)), err_msg=field.name
        )


def _assert_bodies_equal(first: Bodies, second: Bodies) -> None:
    # `grounded` is recomputed by the full agent path's body effects; the
    # zero-agent fast path deliberately never calls those effects, so the
    # parity contract covers every other body field.
    for field in dataclasses.fields(Bodies):
        if field.name == "grounded":
            continue
        first_value, second_value = getattr(first, field.name), getattr(second, field.name)
        if first_value is None:
            continue
        np.testing.assert_array_equal(_bits(first_value), _bits(second_value), err_msg=field.name)


_REFERENCE_JIT: dict = {}


def _reference_jit(chem, passes, rates, n_ticks: int, cells):
    """Return one cached jitted ``run_ticks`` for this catalog, passes, rates, and grid shape."""
    key = (chem.names, tuple(p.__name__ for p in passes), rates, n_ticks, cells.material.shape)
    fn = _REFERENCE_JIT.get(key)
    if fn is None:

        def run(cells_in, key_in, tick_in):
            return run_ticks(cells_in, chem, key_in, tick_in, n_ticks, passes=passes, rates=rates)

        fn = jax.jit(run)
        _REFERENCE_JIT[key] = fn
    return fn


def _manual_reference(sim, steps: int):
    """Cells/key/tick after `steps` zero-agent steps, computed with `run_ticks` only.

    Mirrors the contract rng discipline: each step splits ``rng`` into 3 and
    physics consumes the third key for ``physics_ticks`` ticks from the
    current tick, with the sim's enabled passes and rates taken from its
    public ``status()``. Returns ``(cells, rng_key, tick)``; the caller must
    not step the sim between capturing this reference's inputs and calling.
    The reference runs through one cached jit, which is bit-identical to the
    eager ``run_ticks`` path it replaces.
    """
    status = sim.status()
    passes = tuple(p for p, on in zip(DEFAULT_PASSES, status["pass_enabled"], strict=False) if on)
    enabled_rates = tuple(r for r, on in zip(status["pass_rates"], status["pass_enabled"], strict=False) if on)
    rates = None if all(r == 1 for r in enabled_rates) else enabled_rates
    cells, key, tick = sim._cells, sim._rng_key, int(status["tick"])
    n_ticks = int(status["physics_ticks"])
    run = _reference_jit(sim._chem, passes, rates, n_ticks, cells)
    for _ in range(steps):
        key, _, phys_key = jax.random.split(key, 3)
        cells = run(cells, phys_key, jnp.asarray(tick, jnp.int32))
        tick += n_ticks
    return cells, key, tick


def _start_server(sim):
    srv = ViewerServer(("127.0.0.1", 0), sim, page="matter_viewer.html")
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def _stop_server(srv, sim, started: bool) -> None:
    srv.shutdown()
    srv.server_close()
    if started and hasattr(sim, "stop"):
        sim.stop(timeout=5)


# Loopback test servers must never go through an ambient http_proxy.
_LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _get_json(base: str, path: str) -> tuple[int, dict]:
    with _LOOPBACK_OPENER.open(base + path) as response:
        return response.status, json.loads(response.read() or b"{}")


def _post_control(base: str, cmd: dict) -> tuple[int, dict, float]:
    """POST /api/control; returns (http status, json body, elapsed ms)."""
    request = urllib.request.Request(
        base + "/api/control",
        data=json.dumps(cmd).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    try:
        with _LOOPBACK_OPENER.open(request) as response:
            body = json.loads(response.read() or b"{}")
            return response.status, body, (time.perf_counter() - started) * 1000.0
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read() or b"{}"), (time.perf_counter() - started) * 1000.0


def _wait_until(predicate, what: str, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {what}")
