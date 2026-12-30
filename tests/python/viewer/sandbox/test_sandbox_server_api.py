"""Contract tests for the sandbox HTTP physics roundtrip, scene reload, and state publishing."""

import urllib.request

import numpy as np
import pytest
from _sandbox_server_helpers import (
    _cell,
    _get,
    _get_json,
    _post_control,
    _post_scene,
    _wait_material,
    _wait_status,
    _wait_until,
    running_sandbox,
)
from _scene_assertions import assert_record_equal

SENSES_KEYS = {"slot", "alive", "pos", "facing", "aim_pos", "visible_cells", "touch_cells", "scalar"}


def _state(base: str, version: int) -> tuple[int, str | None]:
    """GET /api/state?v=VERSION; return (status, X-Version header)."""
    with urllib.request.urlopen(base + f"/api/state?v={version}") as r:
        r.read()
        return r.status, r.headers.get("X-Version")


def _published_version(base: str, since: int) -> int:
    """Wait until /api/state publishes a version newer than ``since``."""
    found: dict[str, int] = {}

    def check() -> bool:
        status, header = _state(base, since)
        if status != 200 or header is None:
            return False
        found["v"] = int(header)
        return since < 0 or found["v"] > since

    _wait_until(check, timeout=10.0, what=f"snapshot version > {since}")
    return found["v"]


@pytest.mark.slow
def test_sandbox_http_api_roundtrip(sandbox_server, chem) -> None:
    """Physics HTTP scenario; slow tier."""
    sim, base = sandbox_server

    status, _ = _post_control(base, {"action": "pause"})
    assert status == 200

    info = _get_json(base, "/api/info")

    # Manual ticks and steps advance the counters while paused.
    tick_before = _get_json(base, "/api/status")["tick"]
    status, _ = _post_control(base, {"action": "tick", "n": 2})
    assert status == 200
    _wait_until(lambda: _get_json(base, "/api/status")["tick"] >= tick_before + 2, 30.0, "tick +2")

    kind = "random" if "random" in info["agent_kinds"] else info["agent_kinds"][0]
    status, _ = _post_control(base, {"action": "spawn_agent", "x": 4, "y": 4, "z": 4, "kind": kind, "facing": 0})
    assert status == 200

    senses = _get_json(base, "/api/agent_senses?slot=0")
    assert set(senses) >= SENSES_KEYS
    assert senses["slot"] == 0 and senses["alive"] is True

    step_before = _get_json(base, "/api/status")["step"]
    status, _ = _post_control(base, {"action": "step"})
    assert status == 200
    _wait_until(lambda: _get_json(base, "/api/status")["step"] >= step_before + 1, 30.0, "step +1")

    # Scene bytes reload bit-for-bit into a fresh simulation.
    status, content_type, scene_bytes = _get(base + "/api/scene")
    assert status == 200 and content_type == "application/octet-stream" and scene_bytes

    with running_sandbox(chem) as (fresh_sim, fresh_base):
        assert _post_control(fresh_base, {"action": "pause"})[0] == 200
        assert _post_scene(fresh_base, scene_bytes) == 200
        assert_record_equal(sim._state._cells, fresh_sim._state._cells)


def test_paused_undo_publishes_new_state_version(sandbox_server) -> None:
    """Paused edit, then undo: /api/state must publish a new version.

    A client holding the post-edit version must get a 200 snapshot with a
    higher X-Version after undo, not a 204, and the cell must be air again.
    Snapshot posts must also show up as has_snapshot in /api/status.
    """
    _, base = sandbox_server
    assert _post_control(base, {"action": "pause"})[0] == 200

    info = _get_json(base, "/api/info")
    names = info["palette"]["names"]
    soil_id = names.index("soil")
    air_id = names.index("air") if "air" in names else int(np.argmax(info["palette"]["empty"]))

    v0 = _published_version(base, -1)

    status, _ = _post_control(
        base,
        {"action": "edit", "edit": {"op": "paint", "x": 2, "y": 4, "z": 2, "material": soil_id}},
    )
    assert status == 200
    _wait_material(base, 2, 4, 2, soil_id)
    v1 = _published_version(base, v0)
    assert v1 > v0

    status, _ = _post_control(base, {"action": "undo"})
    assert status == 200
    _wait_material(base, 2, 4, 2, air_id)
    v2 = _published_version(base, v1)
    assert v2 > v1
    status, header = _state(base, v1)
    assert status == 200, "undo while paused must publish a fresh snapshot, not 204"
    assert header is not None and int(header) > v1
    assert _cell(base, 2, 4, 2)["material"] == air_id

    status, _ = _post_control(base, {"action": "snapshot"})
    assert status == 200
    _wait_status(base, "has_snapshot", True)
