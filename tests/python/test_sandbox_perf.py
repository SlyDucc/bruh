"""Perf, recompile, and control-latency contract tests for the live sandbox (brief 273, sections 1.2/3.2).

These tests pin the post-implementation contract of ``viewer.sandbox_sim``:

- ``status()``/``info()`` report ``device``, ``physics_ticks``, ``compile_state``,
  ``compile_label``, ``compile_elapsed_s``, ``compile_count``, and ``last_step_ms``.
- ``control("pause"/"resume")`` returns a consistent ``status`` string immediately.
- ``control("reset")`` runs synchronously: the response already shows
  ``step == 0``, ``tick == 0``, and an incremented ``epoch``, and one
  ``GET /api/state?v=-1`` returns the cleared world.
- ``control("set")`` accepts ``physics_ticks`` in ``1..16`` (bool rejected).
- Changing tick counts, spawning or killing agents, and live edits add zero
  recompiles (``compile_count`` delta is 0 after warm-up).
- The zero-agent fast path and the single-tick physics loop are bit-for-bit
  identical to ``matter.step.run_ticks`` references.
- Live-edit and pause/resume latencies stay under the brief 3.2 bars.

All servers bind port 0 (ephemeral). Port 8080 is never touched.
"""

import dataclasses
import json
import math
import random
import statistics
import threading
import time
import urllib.error
import urllib.request

import jax
import numpy as np
import pytest

from evolutionary_neural_networks.matter.bodies import Bodies
from evolutionary_neural_networks.matter.cells import Cells
from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES, DEFAULT_PASSES, run_ticks
from evolutionary_neural_networks.viewer import sandbox_sim as sandbox_sim_module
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


def _manual_reference(sim, steps: int):
    """Cells/key/tick after `steps` zero-agent steps, computed with `run_ticks` only.

    Mirrors the contract rng discipline: each step splits ``rng`` into 3 and
    physics consumes the third key for ``physics_ticks`` ticks from the
    current tick, with the sim's enabled passes and rates taken from its
    public ``status()``. Returns ``(cells, rng_key, tick)``; the caller must
    not step the sim between capturing this reference's inputs and calling.
    """
    status = sim.status()
    passes = tuple(p for p, on in zip(DEFAULT_PASSES, status["pass_enabled"], strict=False) if on)
    enabled_rates = tuple(r for r, on in zip(status["pass_rates"], status["pass_enabled"], strict=False) if on)
    rates = None if all(r == 1 for r in enabled_rates) else enabled_rates
    cells, key, tick = sim._cells, sim._rng_key, int(status["tick"])
    n_ticks = int(status["physics_ticks"])
    for _ in range(steps):
        key, _, phys_key = jax.random.split(key, 3)
        cells = run_ticks(cells, sim._chem, phys_key, tick, n_ticks, passes=passes, rates=rates)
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


@pytest.fixture(scope="module")
def sim8():
    """One shared 8x8x8 sim for the direct recompile tests; each test resets it.

    Sharing pays each per-instance JAX compile once and keeps the fast suite
    inside its ~10 s budget when implemented. The sim is never started, so
    `step_once`/`control` run synchronously on the test thread.
    """
    sim = _make_sim(SMALL)
    yield sim


def _warm_and_count(sim, warm_steps: int = 2) -> int:
    _compile_count(sim)  # fail fast on a pre-contract tree, before paying compile time
    for _ in range(warm_steps):
        sim.step_once()
    return _compile_count(sim)


def _assert_zero_recompiles(sim, measured_steps: int, between=None, count_before: int | None = None) -> None:
    before = _compile_count(sim) if count_before is None else count_before
    for index in range(measured_steps):
        if between is not None:
            between(index)
        sim.step_once()
    delta = _compile_count(sim) - before
    assert delta == 0, f"expected 0 recompiles over {measured_steps} measured steps, got delta={delta}"


def test_zero_recompiles_0_agents_50_steps(sim8) -> None:
    _reset(sim8)
    assert _compile_count(sim8) >= 0
    before = _warm_and_count(sim8)
    _assert_zero_recompiles(sim8, 50, count_before=before)
    _assert_status_contract(sim8.status())
    assert sim8.info().get("device") == _expected_device()


def test_zero_recompiles_8_homogeneous_agents_50_steps(sim8) -> None:
    _reset(sim8)
    _spawn(sim8, ["reactive"] * 8, SMALL, random.Random(101))
    before = _warm_and_count(sim8)
    _assert_zero_recompiles(sim8, 50, count_before=before)


def test_zero_recompiles_8_mixed_agents_50_steps(sim8) -> None:
    _reset(sim8)
    _spawn(sim8, list(MIXED_KINDS), SMALL, random.Random(202))
    before = _warm_and_count(sim8)
    _assert_zero_recompiles(sim8, 50, count_before=before)


def test_zero_recompiles_with_interleaved_live_edits_50_steps(sim8) -> None:
    _reset(sim8)
    rng = random.Random(303)
    _spawn(sim8, ["reactive"] * 4, SMALL, rng)
    soil = _soil_id(sim8)
    before = _warm_and_count(sim8)

    def edit_every_tenth(index: int) -> None:
        if index % 10 == 9:
            x, y, z = rng.randrange(1, SMALL[0] - 1), SMALL[1] - 2, rng.randrange(1, SMALL[2] - 1)
            sim8.control({"action": "edit", "edit": {"op": "paint", "x": x, "y": y, "z": z, "material": soil}})

    _assert_zero_recompiles(sim8, 50, between=edit_every_tenth, count_before=before)


def test_zero_recompiles_across_manual_tick_counts(sim8) -> None:
    _reset(sim8)
    sim8.control({"action": "set", "physics_ticks": 1})
    before = _warm_and_count(sim8)
    for ticks in (1, 4, 16, 7):
        body = sim8.control({"action": "set", "physics_ticks": ticks})
        assert body.get("physics_ticks") == ticks, (
            f"set physics_ticks={ticks} not reflected: {body.get('physics_ticks')!r}"
        )
        _assert_zero_recompiles(sim8, 3, count_before=_compile_count(sim8))
    assert _compile_count(sim8) == before, "changing physics_ticks must not recompile the physics JIT"


def test_zero_agent_fast_path_matches_full_path_bit_for_bit() -> None:
    """0-agent steps match a `run_ticks`-only reference on cells, bodies, and rng key.

    Uses `preset=None` so the default pass-rates contract (brief 273 section
    1.2 item 1) is exercised too: rates must be `DEFAULT_PASS_RATES`.
    """
    sim = _make_sim(SMALL, preset=None, num_agents=8)
    try:
        status = sim.status()
        assert status.get("pass_rates") == list(DEFAULT_PASS_RATES), (
            f"preset=None must default pass_rates to DEFAULT_PASS_RATES, got {status.get('pass_rates')!r}"
        )
        assert [bool(v) for v in status.get("pass_enabled", [])] == [True] * len(DEFAULT_PASS_RATES)
        _assert_status_contract(status)
        bodies_before = sim._bodies
        expected_cells, expected_key, expected_tick = _manual_reference(sim, steps=3)
        before = _warm_and_count(sim, warm_steps=0)
        for _ in range(3):
            sim.step_once()
        _assert_cells_equal(expected_cells, sim._cells)
        _assert_bodies_equal(bodies_before, sim._bodies)
        np.testing.assert_array_equal(np.asarray(expected_key), np.asarray(sim._rng_key))
        assert sim.status()["tick"] == expected_tick
        assert _compile_count(sim) - before >= 0  # field exists; delta pinned by recompile tests
    finally:
        if hasattr(sim, "stop"):
            try:
                sim.stop(timeout=1)
            except Exception:
                pass


def test_single_tick_loop_matches_run_ticks_bit_for_bit(sim8) -> None:
    """Stepping at `physics_ticks=4` matches `run_ticks(..., 4)` bit-for-bit.

    The reference is computed eagerly with `run_ticks` from the warmed state;
    the sim reaches the same state through its single-tick JIT loop.
    """
    _reset(sim8)
    sim8.control({"action": "set", "physics_ticks": 4})
    sim8.step_once()  # warm-up compiles; parity is measured from this state
    bodies_before = sim8._bodies
    expected_cells, expected_key, expected_tick = _manual_reference(sim8, steps=2)
    before = _compile_count(sim8)
    for _ in range(2):
        sim8.step_once()
    _assert_cells_equal(expected_cells, sim8._cells)
    _assert_bodies_equal(bodies_before, sim8._bodies)
    np.testing.assert_array_equal(np.asarray(expected_key), np.asarray(sim8._rng_key))
    status = sim8.status()
    assert status["tick"] == expected_tick and status["physics_ticks"] == 4
    assert _compile_count(sim8) == before, "single-tick loop must not recompile across steps"


def test_control_responses_return_consistent_status_and_sync_reset() -> None:
    """HTTP pause/resume/reset on port 0 return consistent status immediately (273 3.2)."""
    sim = _make_sim(SMALL, num_agents=0)
    srv, base = _start_server(sim)
    started = False
    try:
        sim.start()
        started = True
        _, info = _get_json(base, "/api/info")
        assert info.get("device") == _expected_device(), f"info() device missing/wrong: {info.get('device')!r}"
        http_status, status = _get_json(base, "/api/status")
        assert http_status == 200
        _assert_status_contract(status)

        code, body, _ = _post_control(base, {"action": "resume"})
        assert code == 200, body
        assert body.get("paused") is False
        assert body.get("status") in ("running", "compiling"), f"resume status inconsistent: {body.get('status')!r}"
        _assert_status_contract(body)
        _wait_until(
            lambda: _get_json(base, "/api/status")[1].get("status") in ("running", "compiling"),
            "running/compiling status after resume",
        )
        _wait_until(lambda: _get_json(base, "/api/status")[1].get("step", 0) >= 1, "first step after resume")

        code, body, _ = _post_control(base, {"action": "pause"})
        assert code == 200, body
        assert body.get("status") == "paused", (
            f"pause must return status paused immediately, got {body.get('status')!r}"
        )
        assert body.get("paused") is True
        _assert_status_contract(body)

        code, body, _ = _post_control(base, {"action": "resume"})
        assert code == 200, body
        assert body.get("status") in ("running", "compiling"), f"resume status inconsistent: {body.get('status')!r}"
        assert body.get("paused") is False
        _wait_until(lambda: _get_json(base, "/api/status")[1].get("step", 0) >= 1, "step counter at least 1")

        # Pause first so the loop cannot step between the reset reply and the
        # one-round-trip state read below.
        code, body, _ = _post_control(base, {"action": "pause"})
        assert code == 200 and body.get("status") == "paused" and body.get("paused") is True, body
        epoch_before = int(_get_json(base, "/api/status")[1]["epoch"])
        code, body, _ = _post_control(base, {"action": "reset", "seed": 7})
        assert code == 200, body
        assert body.get("step") == 0 and body.get("tick") == 0, (
            f"reset not synchronous: step/tick {body.get('step')}/{body.get('tick')}"
        )
        assert int(body.get("epoch", -1)) == epoch_before + 1, "reset must increment epoch before replying"
        _assert_status_contract(body)

        # One round trip: the cleared world is already published.
        with _LOOPBACK_OPENER.open(base + "/api/state?v=-1") as response:
            assert response.status == 200
            assert response.headers.get("X-Version") is not None
            state = json.loads(response.read() or b"{}")
        assert state.get("step") == 0 and state.get("tick") == 0, "state after reset must be the cleared world"
    finally:
        _stop_server(srv, sim, started)


def test_edit_and_control_latency_while_running_cpu_small() -> None:
    """12x12x12 live at max_tps=30: edit p95 < 100 ms, pause/resume p95 < 20 ms (273 3.2)."""
    sim = _make_sim(MEDIUM, num_agents=0, max_tps=30.0)
    srv, base = _start_server(sim)
    started = False
    try:
        sim.start()
        started = True
        code, body, _ = _post_control(base, {"action": "resume"})
        assert code == 200 and body.get("paused") is False, body
        assert body.get("status") in ("running", "compiling"), body.get("status")
        _assert_status_contract(body)
        _wait_until(lambda: _get_json(base, "/api/status")[1].get("step", 0) >= 1, "first step while running")

        soil = _soil_id(sim)
        rng = random.Random(404)
        undo_before = int(_get_json(base, "/api/status")[1]["undo_depth"])
        edit_ms: list[float] = []
        for _ in range(20):
            x = rng.randrange(1, MEDIUM[0] - 1)
            z = rng.randrange(1, MEDIUM[2] - 1)
            edit = {"op": "paint", "x": x, "y": MEDIUM[1] - 2, "z": z, "material": soil}
            code, body, elapsed = _post_control(base, {"action": "edit", "edit": edit})
            assert code == 200, body
            edit_ms.append(elapsed)
        undo_after = int(_get_json(base, "/api/status")[1]["undo_depth"])
        assert undo_after - undo_before == 20, f"dropped edits: undo_depth delta {undo_after - undo_before} != 20"
        assert _p95_ms(edit_ms) < 100.0, f"edit p95 {_p95_ms(edit_ms):.1f} ms >= 100 ms"

        control_ms: list[float] = []
        for index in range(10):
            action = "pause" if index % 2 == 0 else "resume"
            code, body, elapsed = _post_control(base, {"action": action})
            assert code == 200, body
            if action == "pause":
                assert body.get("status") == "paused" and body.get("paused") is True, body
            else:
                assert body.get("status") in ("running", "compiling") and body.get("paused") is False, body
            control_ms.append(elapsed)
        assert _p95_ms(control_ms) < 20.0, f"pause/resume p95 {_p95_ms(control_ms):.1f} ms >= 20 ms"
    finally:
        _stop_server(srv, sim, started)


def test_background_warmup_nonblocking_and_zero_extra_compiles() -> None:
    """warmup=True compiles in the background without mutating or blocking edits (273 3.2)."""
    fields = SandboxSimConfig.__dataclass_fields__
    assert "warmup" in fields, "SandboxSimConfig missing warmup field (brief 273 section 1.2)"
    sim = _make_sim(SMALL, num_agents=0, warmup=True)
    try:
        soil = _soil_id(sim)
        started = time.perf_counter()
        sim.control({"action": "edit", "edit": {"op": "paint", "x": 2, "y": 5, "z": 2, "material": soil}})
        edit_ms = (time.perf_counter() - started) * 1000.0
        assert edit_ms < 50.0, f"edit during warmup took {edit_ms:.1f} ms >= 50 ms"

        def warmed() -> bool:
            status = sim.status()
            return status.get("compile_state") in ("ready", "idle") and int(status.get("compile_count", 0)) >= 1

        _wait_until(warmed, "background warmup to finish")
        status = sim.status()
        _assert_status_contract(status)
        assert status["step"] == 0 and status["tick"] == 0, "warmup must not mutate step/tick"
        before = _compile_count(sim)
        sim.step_once()  # first 0-agent step reuses the warmed physics compile
        assert _compile_count(sim) == before, "first step after warmup must add 0 compiles"
        _assert_status_contract(sim.status())
    finally:
        if hasattr(sim, "stop"):
            try:
                sim.stop(timeout=1)
            except Exception:
                pass


def test_set_physics_ticks_control_and_validation(sim8) -> None:
    """`set` accepts physics_ticks 1..16, reflects it in status, and rejects bad values."""
    max_ticks = getattr(sandbox_sim_module, "MAX_PHYSICS_TICKS", None)
    assert max_ticks == 16, f"MAX_PHYSICS_TICKS must be 16, got {max_ticks!r}"
    _reset(sim8)
    for ticks in (1, 4, 16, 7, 16):
        body = sim8.control({"action": "set", "physics_ticks": ticks})
        assert body.get("physics_ticks") == ticks, (
            f"set physics_ticks={ticks} reflected as {body.get('physics_ticks')!r}"
        )
    body = sim8.control({"action": "set", "physics_ticks": 3, "steps_per_tick": 2, "max_tps": 15.0})
    assert body.get("physics_ticks") == 3 and body.get("steps_per_tick") == 2
    assert float(body.get("max_tps")) == 15.0
    for bad in (0, 17, -1, True, False, 1.5, "4", None):
        with pytest.raises(ValueError):
            sim8.control({"action": "set", "physics_ticks": bad})
    assert sim8.status()["physics_ticks"] == 3, "rejected set must not change physics_ticks"


def _measure_steps(sim, count: int) -> list[float]:
    samples: list[float] = []
    for _ in range(count):
        started = time.perf_counter()
        sim.step_once()
        samples.append((time.perf_counter() - started) * 1000.0)
    return samples


@pytest.mark.slow
def test_gpu_step_and_control_bars_with_8_agents() -> None:
    """GPU 32x16x32 bars from brief 273 section 3.2; skips unless JAX sees a GPU."""
    if jax.default_backend() != "gpu":
        pytest.skip(f"GPU bars need a gpu backend, got {jax.default_backend()!r}")
    rng = random.Random(505)
    configs = (["reactive"] * 8, list(MIXED_KINDS))
    homo_sim = None
    for kinds in configs:
        sim = _make_sim(LARGE, preset="water_cycle", num_agents=8, physics_ticks=4)
        try:
            body = sim.control({"action": "set", "physics_ticks": 4})
            assert body.get("physics_ticks") == 4
            _spawn(sim, kinds, LARGE, rng)
            sim.step_once()
            sim.step_once()
            before = _compile_count(sim)
            samples = _measure_steps(sim, 50)
            assert _compile_count(sim) == before, "GPU stepping must not recompile"
            median = statistics.median(samples)
            assert median < 60.0, f"GPU median step {median:.1f} ms >= 60 ms"
            assert _p95_ms(samples) < 75.0, f"GPU step p95 {_p95_ms(samples):.1f} ms >= 75 ms"
            if kinds == ["reactive"] * 8:
                homo_sim = sim
        finally:
            if sim is not homo_sim and hasattr(sim, "stop"):
                try:
                    sim.stop(timeout=1)
                except Exception:
                    pass
    assert homo_sim is not None
    sim = homo_sim
    srv, base = _start_server(sim)
    started = False
    try:
        sim.control({"action": "set", "max_tps": 10.0})
        sim.start()
        started = True
        _wait_until(lambda: _get_json(base, "/api/status")[1].get("step", 0) >= 1, "GPU first step")
        soil = _soil_id(sim)
        undo_before = int(_get_json(base, "/api/status")[1]["undo_depth"])
        edit_ms: list[float] = []
        for _ in range(20):
            x = rng.randrange(1, LARGE[0] - 1)
            z = rng.randrange(1, LARGE[2] - 1)
            edit = {"op": "paint", "x": x, "y": LARGE[1] - 2, "z": z, "material": soil}
            code, body, elapsed = _post_control(base, {"action": "edit", "edit": edit})
            assert code == 200, body
            edit_ms.append(elapsed)
        undo_after = int(_get_json(base, "/api/status")[1]["undo_depth"])
        assert undo_after - undo_before == 20, "GPU live edits dropped"
        assert _p95_ms(edit_ms) < 100.0, f"GPU edit p95 {_p95_ms(edit_ms):.1f} ms >= 100 ms"

        pause_ms: list[float] = []
        resume_ms: list[float] = []
        for index in range(20):
            action = "pause" if index % 2 == 0 else "resume"
            code, body, elapsed = _post_control(base, {"action": action})
            assert code == 200, body
            (pause_ms if action == "pause" else resume_ms).append(elapsed)
        assert _p95_ms(pause_ms) < 20.0, f"GPU pause p95 {_p95_ms(pause_ms):.1f} ms >= 20 ms"
        assert _p95_ms(resume_ms) < 20.0, f"GPU resume p95 {_p95_ms(resume_ms):.1f} ms >= 20 ms"

        reset_ms: list[float] = []
        for _ in range(10):
            epoch_before = int(_get_json(base, "/api/status")[1]["epoch"])
            code, body, elapsed = _post_control(base, {"action": "reset"})
            assert code == 200, body
            assert body.get("step") == 0 and body.get("tick") == 0, body
            assert int(body.get("epoch", -1)) == epoch_before + 1, body
            reset_ms.append(elapsed)
        assert _p95_ms(reset_ms) < 20.0, f"GPU reset p95 {_p95_ms(reset_ms):.1f} ms >= 20 ms"
    finally:
        _stop_server(srv, sim, started)


@pytest.mark.slow
def test_cpu_32x16x32_step_and_edit_latency_bars() -> None:
    """CPU 32x16x32 bars from brief 273 section 3.2 with DEFAULT_PASS_RATES."""
    sim = _make_sim(LARGE, preset=None, num_agents=0, physics_ticks=1)
    srv = None
    started = False
    try:
        status = sim.status()
        assert status.get("pass_rates") == list(DEFAULT_PASS_RATES), status.get("pass_rates")
        _assert_status_contract(status)
        sim.control({"action": "set", "physics_ticks": 1})
        sim.step_once()
        sim.step_once()
        before = _compile_count(sim)
        samples1 = _measure_steps(sim, 20)
        assert _compile_count(sim) == before, "CPU 1-tick stepping must not recompile"
        median1 = statistics.median(samples1)
        assert median1 < 120.0, f"CPU 1-tick median {median1:.1f} ms >= 120 ms"

        sim.control({"action": "set", "physics_ticks": 4})
        sim.step_once()
        before = _compile_count(sim)
        samples4 = _measure_steps(sim, 10)
        assert _compile_count(sim) == before, "CPU 4-tick stepping must not recompile"
        median4 = statistics.median(samples4)
        assert median4 < 400.0, f"CPU 4-tick median {median4:.1f} ms >= 400 ms"

        srv, base = _start_server(sim)
        sim.start()
        started = True
        code, body, _ = _post_control(base, {"action": "resume"})
        assert code == 200 and body.get("paused") is False, body
        _wait_until(lambda: _get_json(base, "/api/status")[1].get("step", 3) >= 3, "CPU loop stepping")
        soil = _soil_id(sim)
        rng = random.Random(606)
        undo_before = int(_get_json(base, "/api/status")[1]["undo_depth"])
        edit_ms: list[float] = []
        for _ in range(15):
            x = rng.randrange(1, LARGE[0] - 1)
            z = rng.randrange(1, LARGE[2] - 1)
            edit = {"op": "paint", "x": x, "y": LARGE[1] - 2, "z": z, "material": soil}
            code, body, elapsed = _post_control(base, {"action": "edit", "edit": edit})
            assert code == 200, body
            edit_ms.append(elapsed)
        undo_after = int(_get_json(base, "/api/status")[1]["undo_depth"])
        assert undo_after - undo_before == 15, "CPU live edits dropped"
        assert _p95_ms(edit_ms) < 150.0, f"CPU edit p95 {_p95_ms(edit_ms):.1f} ms >= 150 ms"
    finally:
        if srv is not None:
            _stop_server(srv, sim, started)
        elif hasattr(sim, "stop"):
            try:
                sim.stop(timeout=1)
            except Exception:
                pass
