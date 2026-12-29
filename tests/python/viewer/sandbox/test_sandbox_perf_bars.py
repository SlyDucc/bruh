"""Slow GPU/CPU step and HTTP latency bars for the live sandbox."""

import random
import statistics
import time

import pytest
import torch
from _sandbox_perf_helpers import (
    LARGE,
    MIXED_KINDS,
    _assert_status_contract,
    _get_json,
    _make_sim,
    _p95_ms,
    _post_control,
    _soil_id,
    _spawn,
    _wait_until,
)
from _sandbox_server_helpers import _start_server, _stop_server

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.io import BrainObs, matter_brain_config
from evolutionary_neural_networks.scenarios.world.brain_io import brain_step
from evolutionary_neural_networks.sim_adapter.agents import BodyConfig
from evolutionary_neural_networks.sim_adapter.native import cuda_available
from evolutionary_neural_networks.sim_adapter.step import pass_rates_for_ticks
from evolutionary_neural_networks.tensors import tree_leaves
from evolutionary_neural_networks.viewer.sandbox.agent_kinds import make_sandbox_agent
from evolutionary_neural_networks.viewer.sandbox.brain_runner import _capture_script


@pytest.fixture
def cuda_device():
    if not cuda_available():
        pytest.skip("GPU sandbox checks require CUDA builds of PyTorch and Sim")
    with torch.device("cuda"):
        yield


@pytest.mark.slow
@pytest.mark.parametrize("kind", MIXED_KINDS)
def test_replay_keeps_separate_slot_memory(cuda_device, kind):
    brain, params = make_sandbox_agent(kind)
    apply = brain_step(brain, BodyConfig())
    obs = BrainObs.zeros(matter_brain_config())
    first = params, brain.initialize_carry(randomness.key(2)), obs
    second = params, brain.initialize_carry(randomness.key(9)), obs.replace(scalar=torch.ones_like(obs.scalar))
    replay = _capture_script(apply, first)
    actual = replay(first), replay(second)
    expected = apply(*first), apply(*second)
    for value, reference in zip(tree_leaves(actual), tree_leaves(expected), strict=True):
        assert torch.equal(value, reference)


def _measure_steps(sim, count: int) -> list[float]:
    samples: list[float] = []
    for _ in range(count):
        started = time.perf_counter()
        sim.step_once()
        samples.append((time.perf_counter() - started) * 1000.0)
    return samples


def _measure_gpu_step_bars(sim, kinds, rng) -> None:
    body = sim.control({"action": "set", "physics_ticks": 4})
    assert body.get("physics_ticks") == 4
    _spawn(sim, kinds, LARGE, rng)
    sim.step_once()
    sim.step_once()
    samples = _measure_steps(sim, 50)
    median = statistics.median(samples)
    assert median < 60.0, f"GPU median step {median:.1f} ms >= 60 ms"
    assert _p95_ms(samples) < 75.0, f"GPU step p95 {_p95_ms(samples):.1f} ms >= 75 ms"


def _run_gpu_http_latency_bars(sim, rng) -> None:
    srv, base = _start_server(sim)
    started = False
    try:
        sim.control({"action": "set", "max_tps": 10.0})
        sim.start()
        started = True
        _post_control(base, {"action": "resume"})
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
def test_gpu_step_and_control_bars_with_8_agents(cuda_device) -> None:
    rng = random.Random(505)
    homo_sim = _make_sim(LARGE, preset="water_cycle", num_agents=8, physics_ticks=4)
    try:
        _measure_gpu_step_bars(homo_sim, ["reactive"] * 8, rng)
        mixed_sim = _make_sim(LARGE, preset="water_cycle", num_agents=8, physics_ticks=4)
        try:
            _measure_gpu_step_bars(mixed_sim, list(MIXED_KINDS), rng)
        finally:
            if hasattr(mixed_sim, "stop"):
                try:
                    mixed_sim.stop(timeout=1)
                except Exception:
                    pass
        _run_gpu_http_latency_bars(homo_sim, rng)
    finally:
        if hasattr(homo_sim, "stop"):
            try:
                homo_sim.stop(timeout=1)
            except Exception:
                pass


@pytest.mark.slow
def test_cpu_32x16x32_step_and_edit_latency_bars() -> None:
    sim = _make_sim(LARGE, preset=None, num_agents=0, physics_ticks=1)
    srv = None
    started = False
    try:
        status = sim.status()
        assert status.get("pass_rates") == list(pass_rates_for_ticks(1)), status.get("pass_rates")
        _assert_status_contract(status)
        sim.control({"action": "set", "physics_ticks": 1})
        sim.step_once()
        sim.step_once()
        samples1 = _measure_steps(sim, 20)
        median1 = statistics.median(samples1)
        assert median1 < 120.0, f"CPU 1-tick median {median1:.1f} ms >= 120 ms"

        sim.control({"action": "set", "physics_ticks": 4})
        sim.step_once()
        samples4 = _measure_steps(sim, 10)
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
