"""Contract tests for the PR 73 live-sandbox review fixes."""

import dataclasses
import json
import subprocess
import threading
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

import numpy as np
import pytest

from evolutionary_neural_networks.viewer import device as device_mod
from evolutionary_neural_networks.viewer.device import is_gpu_free, probe_gpu_status, select_viewer_device
from evolutionary_neural_networks.viewer.matter_sim import MatterSimConfig, MatterSimulation
from evolutionary_neural_networks.viewer.sandbox.sim import SandboxSimConfig, SandboxSimulation
from evolutionary_neural_networks.viewer.server import ViewerServer

pytestmark = pytest.mark.xdist_group("world")

SMALL = (8, 8, 8)

# Loopback test servers must never go through an ambient http_proxy.
_LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _make_sim(*, num_agents: int = 0, physics_ticks: int = 4, warmup: bool = False) -> SandboxSimulation:
    """Build a small empty-preset sandbox simulation on CPU rules (no thread started)."""
    return SandboxSimulation(
        SandboxSimConfig(
            size_x=SMALL[0],
            size_y=SMALL[1],
            size_z=SMALL[2],
            num_agents=num_agents,
            seed=42,
            physics_ticks=physics_ticks,
            preset="empty",
            warmup=warmup,
        )
    )


def _soil_id(sim) -> int:
    """Return the catalog id of soil from the sim palette names."""
    return int(sim.info()["palette"]["names"].index("soil"))


def _spawn_random(sim) -> None:
    """Spawn one random agent at the centre of the small grid."""
    sim.control({"action": "spawn_agent", "kind": "random", "x": 4, "y": 4, "z": 4, "facing": 0})


def _assert_fields_bit_equal(left, right) -> None:
    """Assert every dataclass field of `left` and `right` is bit-equal (NaN-aware)."""
    for field in dataclasses.fields(left):
        a_value, b_value = getattr(left, field.name), getattr(right, field.name)
        if a_value is None or b_value is None:
            assert a_value is None and b_value is None, field.name
            continue
        a_array, b_array = np.asarray(a_value), np.asarray(b_value)
        assert a_array.shape == b_array.shape and a_array.dtype == b_array.dtype, field.name
        assert np.array_equal(a_array, b_array, equal_nan=True), field.name


def _install_physics_yield_hook(sim, fired: list) -> None:
    """Wrap the physics getter so the first physics run marks one edit waiting (a yield before physics)."""
    real_getter = sim._state.runner._get_physics_fn

    def wrapped(shape):
        if not fired:
            fired.append(True)
            with sim._state._wake:
                sim._state._edits_waiting += 1
        return real_getter(shape)

    sim._state.runner._get_physics_fn = wrapped


def _release_yielded_edit(sim, fired: list) -> None:
    """Drop the synthetic waiting edit once the step thread yields the step lock to it."""
    while not fired:
        time.sleep(0.001)
    sim._state._step_lock.acquire()
    try:
        with sim._state._wake:
            sim._state._edits_waiting -= 1
            sim._state._wake.notify_all()
    finally:
        sim._state._step_lock.release()


@pytest.fixture(scope="module")
def sim_warmed(canonical_sandbox_sim):
    """The session canonical sim with physics and brain compiles paid in setup.

    Setup spawns the random agent and steps once, so the yield test's
    control and yielded steps run on cached fns. The shared sim is reset
    here because earlier session tests may have dirtied it; the yield
    test resets again before measuring (measured 6.5 s cold, 41 compiles, 1.9 s warm — each extra reset rebuilds the
    preset scene with eager jnp ops, so setup pays exactly one).
    """
    sim = canonical_sandbox_sim
    sim.reset_state(42)
    _spawn_random(sim)
    sim.step_once()
    yield sim


def test_bodies_match_control_when_edit_yields_before_physics(sim_warmed) -> None:
    """An edit forcing a yield at the physics boundary must not lose the step's agent actions.

    Uses the smallest grid that still yields (8 cubed, centre
    spawn) with the fewest physics ticks that can yield (2), and
    one sim reused for the control run. The warmed
    module fixture pays the compiles in setup; the grid, spawn, tick
    count, and bit-equality asserts are unchanged. Measured:
    6.5 s cold, 41 compiles, 1.9 s warm — under the 3 s default cap once
    the fixture's redundant final reset is gone.
    """
    sim = sim_warmed
    sim.reset_state(42)
    # build_preset_scene/_apply_scene_locked reset physics_ticks to 4 in init.
    sim.control({"action": "set", "physics_ticks": 2})
    _spawn_random(sim)
    assert sim.status()["physics_ticks"] == 2
    spawn_pos = np.asarray(sim._state._bodies.pos)[0].copy()
    sim.step_once()
    # The control run must actually act, or the comparison below would be vacuous.
    assert not np.array_equal(np.asarray(sim._state._bodies.pos)[0], spawn_pos)
    control_bodies, control_cells = sim._state._bodies, sim._state._cells
    sim.reset_state(42)
    # reset_state rebuilds the preset scene, which again resets physics_ticks to 4.
    sim.control({"action": "set", "physics_ticks": 2})
    assert sim.status()["physics_ticks"] == 2
    _spawn_random(sim)
    fired: list = []
    original_getter = sim._state.runner._get_physics_fn
    _install_physics_yield_hook(sim, fired)
    releaser = threading.Thread(target=_release_yielded_edit, args=(sim, fired), daemon=True)
    try:
        releaser.start()
        sim.step_once()
        releaser.join(timeout=30)
    finally:
        # The session sim is shared: never leak the yield hook to later tests.
        sim._state.runner._get_physics_fn = original_getter
    assert fired and not releaser.is_alive()
    assert bool(np.asarray(sim._state._bodies.alive)[0]) and bool(np.asarray(control_bodies.alive)[0])
    _assert_fields_bit_equal(control_bodies, sim._state._bodies)
    _assert_fields_bit_equal(control_cells, sim._state._cells)


def _post_control(base: str, cmd: dict) -> tuple[int, dict]:
    """POST one control command and return (HTTP status, JSON body)."""
    req = urllib.request.Request(
        base + "/api/control", data=json.dumps(cmd).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with _LOOPBACK_OPENER.open(req) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read() or b"{}")


def _paint(sim, x: int, y: int, z: int, material: int, **extra) -> dict:
    """Build one paint control command, with optional epoch placement fields."""
    return {"action": "edit", **extra, "edit": {"op": "paint", "x": x, "y": y, "z": z, "material": material}}


def test_epoch_tagged_edit_rejected_after_reset_over_http(canonical_sandbox_sim) -> None:
    """A stale-epoch edit replayed after a reset is rejected and leaves the world unchanged.

    Uses the shared session sim, reset first; the sim is never started
    here, so serving it for one test cannot poison later tests.
    """
    sim = canonical_sandbox_sim
    sim.reset_state(42)
    srv = ViewerServer(("127.0.0.1", 0), sim, page="matter_viewer.html")
    thread = threading.Thread(target=lambda: srv.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        soil = _soil_id(sim)
        epoch0 = int(sim.status()["epoch"])
        code, body = _post_control(base, _paint(sim, 2, 5, 2, soil, epoch=epoch0))
        assert code == 200, body
        assert sim.inspect_cell(2, 5, 2)["material"] == soil
        code, body = _post_control(base, {"action": "reset", "seed": 42})
        assert code == 200 and int(body["epoch"]) == epoch0 + 1, body
        undo_before = int(sim.status()["undo_depth"])
        target_before = dict(sim.inspect_cell(3, 5, 3))
        stale = _paint(sim, 3, 5, 3, soil, epoch=epoch0)
        stale["edit"]["epoch"] = epoch0
        code, body = _post_control(base, stale)
        assert code == 400 and "stale epoch" in body.get("error", ""), body
        assert sim.inspect_cell(3, 5, 3) == target_before
        assert int(sim.status()["undo_depth"]) == undo_before
        # Edits without an epoch key stay accepted, as do current-epoch edits.
        code, body = _post_control(base, _paint(sim, 4, 5, 4, soil))
        assert code == 200, body
        code, body = _post_control(base, _paint(sim, 5, 5, 5, soil, epoch=epoch0 + 1))
        assert code == 200, body
        assert sim.inspect_cell(5, 5, 5)["material"] == soil
    finally:
        srv.shutdown()
        srv.server_close()


def test_jax_platforms_gpu_gets_memory_cap() -> None:
    """A GPU derived from `JAX_PLATFORMS` gets the 0.20 cap unless the env already sets it."""
    device, _, updates = select_viewer_device(sandbox=True, gpu=False, cpu=False, env={"JAX_PLATFORMS": "gpu"})
    assert device == "gpu" and updates == {"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.20"}
    device, _, updates = select_viewer_device(sandbox=False, gpu=False, cpu=False, env={"JAX_PLATFORMS": "cuda"})
    assert device == "gpu" and updates == {"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.20"}
    env = {"JAX_PLATFORMS": "gpu", "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.50"}
    device, _, updates = select_viewer_device(sandbox=True, gpu=False, cpu=False, env=env)
    assert device == "gpu" and updates == {}
    device, _, updates = select_viewer_device(sandbox=True, gpu=False, cpu=False, env={"JAX_PLATFORMS": "cpu"})
    assert device == "cpu" and updates == {}


def _fake_smi(monkeypatch, runner) -> None:
    """Point the device probe at a fake `nvidia-smi` runner."""
    monkeypatch.setattr(device_mod.shutil, "which", lambda _name: "nvidia-smi")
    monkeypatch.setattr(device_mod.subprocess, "run", runner)


def test_probe_gpu_status_times_out_to_none(monkeypatch) -> None:
    """A hanging `nvidia-smi` probe falls back to None instead of blocking."""

    def hanging(*_args, **_kwargs):
        raise subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=5)

    _fake_smi(monkeypatch, hanging)
    assert probe_gpu_status(env={}) is None


def test_probe_gpu_status_honours_cuda_visible_devices(monkeypatch) -> None:
    """Empty `CUDA_VISIBLE_DEVICES` hides all GPUs; listed ids restrict the probe to those GPUs."""
    calls: list = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        stdout = "GPU-A, 100, 12000, 5\nGPU-B, 9000, 12000, 90\n"
        return SimpleNamespace(returncode=0, stdout=stdout)

    _fake_smi(monkeypatch, fake_run)
    assert probe_gpu_status(env={"CUDA_VISIBLE_DEVICES": ""}) is None
    assert calls == []
    status = probe_gpu_status(env={"CUDA_VISIBLE_DEVICES": "1, 3"})
    assert calls[0][0][-2:] == ["-i", "1,3"]
    assert calls[0][1].get("timeout") == 5
    # The worst visible GPU (least free memory, highest utilization) decides freeness.
    assert status is not None and status["memory_used_mb"] == 9000 and status["utilization"] == 90
    assert is_gpu_free(status) is False


def test_history_row_survives_stale_snapshot_publish(canonical_sandbox_sim) -> None:
    """A step publish superseded by an edit publish still contributes its history row."""
    sim = canonical_sandbox_sim
    sim.reset_state(42)
    soil = _soil_id(sim)
    with sim._state._step_lock:
        metrics = sim._state.runner._agent_step_locked()
        stale = sim._state.publisher._capture_publish(metrics)
    assert metrics is not None
    sim.control({"action": "edit", "edit": {"op": "paint", "x": 2, "y": 5, "z": 2, "material": soil}})
    _, snapshot_before = sim.state(-1)
    sim._state.publisher._publish_captured(stale)
    assert [row["step"] for row in sim.history(-1)] == [1]
    _, snapshot_after = sim.state(-1)
    assert snapshot_after == snapshot_before
    sim._state.publisher._publish_captured(stale)
    assert [row["step"] for row in sim.history(-1)] == [1]


def _wait_until(predicate, what: str) -> None:
    """Poll `predicate` until it holds, failing after 30 seconds."""
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


def test_warmup_starts_on_start_not_init_and_stop_joins() -> None:
    """Warmup starts in `start()` (after a scene import) and `stop()` joins the warmup thread."""
    sim = _make_sim(warmup=True)
    assert sim._state._warmup_thread is None
    assert sim.status()["compile_state"] == "idle"
    sim.import_scene_bytes(sim.export_scene_bytes())
    assert sim._state._warmup_thread is None
    sim.start()
    warmup_thread = sim._state._warmup_thread
    try:
        assert warmup_thread is not None

        def warmed() -> bool:
            status = sim.status()
            return status["compile_count"] >= 1 and status["compile_state"] in ("ready", "idle")

        _wait_until(warmed, "background warmup to finish")
    finally:
        sim.stop(timeout=10)
    assert not warmup_thread.is_alive()


def test_matter_control_status_contract() -> None:
    """`MatterSimulation.control` reports paused/running/compiling like the sandbox sim."""
    sim = MatterSimulation(MatterSimConfig(size_x=8, size_y=8, size_z=8, num_agents=2, seed=42))
    paused = sim.control({"action": "pause"})
    assert paused["status"] == "paused" and paused["paused"] is True
    resumed = sim.control({"action": "resume"})
    assert resumed["status"] == "compiling" and resumed["paused"] is False
    stepped = sim.control({"action": "step"})
    assert stepped["paused"] is True and stepped["status"] == "compiling"
    sim.control({"action": "reset", "seed": 7})
    assert sim._reset_seed == 7
    assert sim.status()["paused"] is True
