"""HTTP control-contract and edit/control latency tests for the live sandbox."""

import json
import random

import pytest
from sandbox_perf_helpers import (
    _LOOPBACK_OPENER,
    MEDIUM,
    SMALL,
    _assert_status_contract,
    _expected_device,
    _get_json,
    _make_sim,
    _p95_ms,
    _post_control,
    _soil_id,
    _start_server,
    _stop_server,
    _wait_until,
)

pytestmark = pytest.mark.xdist_group("world")


def _start_running_sim(size=SMALL, chem=None):
    """Fresh sim of `size` under HTTP, started and resumed; caller stops it via _stop_server.

    Fresh on purpose: `SandboxSimulation.start()` starts its loop thread
    exactly once and `stop()` is permanent, so a started sim cannot be
    the shared session sim (mail 380 config/lifecycle rule). Size is the
    canonical SMALL here; only the slow twin below uses MEDIUM. The
    session catalog is passed in when available (round3-over1s rows:
    control_responses 1.4 s, latency_small 3.2 s cold) so the fresh sim
    does not rebuild it with eager jnp ops.
    """
    sim = _make_sim(size, num_agents=0, max_tps=30.0, chem=chem)
    srv, base = _start_server(sim)
    sim.start()
    code, body, _ = _post_control(base, {"action": "resume"})
    assert code == 200 and body.get("paused") is False, body
    assert body.get("status") in ("running", "compiling"), body.get("status")
    _assert_status_contract(body)
    _wait_until(lambda: _get_json(base, "/api/status")[1].get("step", 0) >= 1, "first step while running")
    return sim, srv, base


def _exercise_edits_and_controls(base: str, soil: int, size=SMALL, edits: int = 20, actions: int = 10):
    """`edits` live edits then `actions` pause/resume controls; returns (edit_ms, control_ms)."""
    rng = random.Random(404)
    undo_before = int(_get_json(base, "/api/status")[1]["undo_depth"])
    edit_ms: list[float] = []
    for _ in range(edits):
        x = rng.randrange(1, size[0] - 1)
        z = rng.randrange(1, size[2] - 1)
        edit = {"op": "paint", "x": x, "y": size[1] - 2, "z": z, "material": soil}
        code, body, elapsed = _post_control(base, {"action": "edit", "edit": edit})
        assert code == 200, body
        edit_ms.append(elapsed)
    undo_after = int(_get_json(base, "/api/status")[1]["undo_depth"])
    assert undo_after - undo_before == edits, f"dropped edits: undo_depth delta {undo_after - undo_before} != {edits}"
    control_ms: list[float] = []
    for index in range(actions):
        action = "pause" if index % 2 == 0 else "resume"
        code, body, elapsed = _post_control(base, {"action": action})
        assert code == 200, body
        if action == "pause":
            assert body.get("status") == "paused" and body.get("paused") is True, body
        else:
            assert body.get("status") in ("running", "compiling") and body.get("paused") is False, body
        control_ms.append(elapsed)
    return edit_ms, control_ms


def test_control_responses_return_consistent_status_and_sync_reset(chem) -> None:
    """HTTP pause/resume/reset status contract (273 3.2; round3 row 1.4 s, session chem)."""
    sim = _make_sim(SMALL, num_agents=0, chem=chem)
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


def test_edit_and_control_latency_while_running_cpu_small(chem) -> None:
    """Deterministic checks only (mail 291): edits land, nothing drops, order holds.

    Round3-over1s row: 3.2 s cold, 2.7 s warm (execution, 1 compile).
    Shrunk further: the SMALL (canonical 8-cubed) grid with 3 edits and
    2 controls (one pause/resume pair) still proves landing, undo depth,
    and order; the MEDIUM 20-edit/10-control run with the p95 bars stays
    in the slow twin. The fresh started sim takes the session catalog.
    """
    sim, srv, base = _start_running_sim(SMALL, chem=chem)
    try:
        _exercise_edits_and_controls(base, _soil_id(sim), size=SMALL, edits=3, actions=2)
    finally:
        _stop_server(srv, sim, True)


@pytest.mark.slow
def test_edit_and_control_latency_while_running_cpu_small_slow_bars(chem) -> None:
    """Slow twin (mail 291): edit p95 < 100 ms, pause/resume p95 < 20 ms (273 3.2)."""
    sim, srv, base = _start_running_sim(MEDIUM, chem=chem)
    try:
        edit_ms, control_ms = _exercise_edits_and_controls(base, _soil_id(sim))
        assert _p95_ms(edit_ms) < 100.0, f"edit p95 {_p95_ms(edit_ms):.1f} ms >= 100 ms"
        assert _p95_ms(control_ms) < 20.0, f"pause/resume p95 {_p95_ms(control_ms):.1f} ms >= 20 ms"
    finally:
        _stop_server(srv, sim, True)
