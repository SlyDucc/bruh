"""Background-warmup contract tests for the live sandbox (brief 273 section 3.2)."""

import time

import pytest
from sandbox_perf_helpers import (
    SMALL,
    _assert_status_contract,
    _compile_count,
    _make_sim,
    _soil_id,
    _wait_until,
)

from evolutionary_neural_networks.viewer.sandbox_sim import SandboxSimConfig

pytestmark = pytest.mark.xdist_group("world")


def _exercise_background_warmup(chem=None) -> float:
    """Start warmup via start(), edit during it, then check the zero-mutation contract.

    Returns the edit latency in ms. Stage-1 fix 8 moved warmup thread startup
    from __init__ into SandboxSimulation.start(), and stop() joins it.
    The session catalog is passed in when available (round3-over1s row:
    warmup_nonblocking 1.1 s cold and warm, so execution plus the fresh
    sim's catalog build dominated; the background physics compile itself
    is the contract under test and stays).
    """
    sim = _make_sim(SMALL, num_agents=0, warmup=True, chem=chem)
    try:
        sim.start()
        soil = _soil_id(sim)
        started = time.perf_counter()
        sim.control({"action": "edit", "edit": {"op": "paint", "x": 2, "y": 5, "z": 2, "material": soil}})
        edit_ms = (time.perf_counter() - started) * 1000.0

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
        return edit_ms
    finally:
        if hasattr(sim, "stop"):
            try:
                sim.stop(timeout=1)
            except Exception:
                pass


def test_background_warmup_nonblocking_and_zero_extra_compiles(chem) -> None:
    """warmup=True compiles in the background without mutating or blocking edits (273 3.2)."""
    fields = SandboxSimConfig.__dataclass_fields__
    assert "warmup" in fields, "SandboxSimConfig missing warmup field (brief 273 section 1.2)"
    edit_ms = _exercise_background_warmup(chem=chem)
    assert edit_ms >= 0.0  # the <50 ms bar lives in the slow twin below (mail 291)


@pytest.mark.slow
def test_background_warmup_nonblocking_and_zero_extra_compiles_slow_bars(chem) -> None:
    """Slow twin (mail 291): the edit-during-warmup < 50 ms wall-clock bar."""
    edit_ms = _exercise_background_warmup(chem=chem)
    assert edit_ms < 50.0, f"edit during warmup took {edit_ms:.1f} ms >= 50 ms"
