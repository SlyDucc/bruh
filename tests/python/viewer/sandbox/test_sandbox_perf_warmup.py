"""Background-warmup contract tests for the live sandbox."""

import time

import pytest
from _sandbox_perf_helpers import (
    SMALL,
    _assert_status_contract,
    _compile_count,
    _make_sim,
    _soil_id,
    _wait_until,
)

from evolutionary_neural_networks.viewer.sandbox.sim import SandboxSimConfig


def _paint_ms(sim) -> float:
    """Paint one soil cell and return the time in ms."""
    soil = _soil_id(sim)
    started = time.perf_counter()
    sim.control({"action": "edit", "edit": {"op": "paint", "x": 2, "y": 5, "z": 2, "material": soil}})
    return (time.perf_counter() - started) * 1000.0


def _exercise_background_warmup(chem=None) -> tuple[float, float]:
    """Start warmup via start(), edit during it, then check the zero-mutation contract.

    Edits repeat until the warmup ends. Returns the time of the slowest edit and of the whole warmup, in ms.
    Stage-1 fix 8 moved warmup thread startup from __init__ into SandboxSimulation.start(), and stop() joins it.
    The session catalog is passed in when available (measured
    warmup_nonblocking 1.1 s cold and warm, so execution plus the fresh
    sim's catalog build dominated; the background physics compile itself
    is the contract under test and stays).
    """
    sim = _make_sim(SMALL, num_agents=0, warmup=True, chem=chem)
    try:
        started = time.perf_counter()
        sim.start()
        edits = [_paint_ms(sim)]
        while sim.status().get("compile_state") not in ("ready", "idle"):
            edits.append(_paint_ms(sim))
            time.sleep(0.05)
        warmup_ms = (time.perf_counter() - started) * 1000.0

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
        return max(edits), warmup_ms
    finally:
        if hasattr(sim, "stop"):
            try:
                sim.stop(timeout=1)
            except Exception:
                pass


def test_background_warmup_nonblocking_and_zero_extra_compiles(chem) -> None:
    """warmup=True compiles in the background without mutating or blocking edits."""
    fields = SandboxSimConfig.__dataclass_fields__
    assert "warmup" in fields, "SandboxSimConfig missing warmup field"
    _exercise_background_warmup(chem=chem)  # the latency bar lives in the slow twin below


@pytest.mark.slow
def test_background_warmup_nonblocking_and_zero_extra_compiles_slow_bars(chem) -> None:
    """Slow twin: no edit waits for the warmup.

    The bar follows the warmup time, because the tracing at its start slows edits by up to 300 ms on a small machine.
    """
    edit_ms, warmup_ms = _exercise_background_warmup(chem=chem)
    assert edit_ms < warmup_ms / 2, f"an edit took {edit_ms:.0f} ms of a warmup of {warmup_ms:.0f} ms"
