"""Contract tests for the sandbox HTTP physics roundtrip, scene reload, and state publishing."""

import urllib.request

import numpy as np
import pytest
from test_sandbox_server import (
    CELL_KEYS,
    SENSES_KEYS,
    _cell,
    _get,
    _get_json,
    _make_sim,
    _post_control,
    _post_scene,
    _start_server,
    _stop_server,
    _wait_material,
    _wait_status,
    _wait_until,
)


def _sim_cells(sim):
    """Return the sim's current Cells via any known attribute path, else None."""
    for name in ("_cells", "cells"):
        cells = getattr(sim, name, None)
        if cells is not None and hasattr(cells, "material"):
            return cells
    for name in ("_state", "state", "_scene", "scene", "_world_state"):
        holder = getattr(sim, name, None)
        cells = getattr(holder, "cells", None) if holder is not None else None
        if cells is not None and hasattr(cells, "material"):
            return cells
    return None


def _bits(arr) -> np.ndarray:
    """Raw bits of a field array so bfloat16 values compare bit-for-bit."""
    values = np.asarray(arr)
    try:
        return values.view(np.uint16)
    except (TypeError, ValueError):
        return np.asarray(values, dtype=np.float32).view(np.uint32)


def _assert_same_cells(first_sim, second_sim, first_base: str, second_base: str) -> None:
    first_cells, second_cells = _sim_cells(first_sim), _sim_cells(second_sim)
    if first_cells is not None and second_cells is not None:
        for field in ("material", "temp", "charge", "burn", "age", "light", "odor", "sound"):
            np.testing.assert_array_equal(
                _bits(getattr(first_cells, field)), _bits(getattr(second_cells, field)), err_msg=field
            )
        return
    # Fall back to the public inspector over shell, floor, painted, and air cells.
    for x, y, z in ((0, 0, 0), (2, 2, 2), (3, 2, 2), (1, 1, 1), (4, 4, 4)):
        before, after = _cell(first_base, x, y, z), _cell(second_base, x, y, z)
        for key in CELL_KEYS - {"reactions"}:
            assert after[key] == before[key], f"cell ({x},{y},{z}) field {key}"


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


@pytest.fixture
def sandbox_server(chem):
    sim = _make_sim(chem=chem)
    srv, base = _start_server(sim)
    started = False
    try:
        if hasattr(sim, "start"):
            sim.start()
            started = True
        yield sim, base
    finally:
        _stop_server(srv, sim, started)


@pytest.mark.slow
def test_sandbox_http_api_roundtrip(sandbox_server, chem) -> None:
    """Physics HTTP scenario (round3 row 9.6 s/235); slow tier, fast sibling above."""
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

    fresh_sim = _make_sim(chem=chem)
    fresh_srv, fresh_base = _start_server(fresh_sim)
    fresh_started = False
    try:
        if hasattr(fresh_sim, "start"):
            fresh_sim.start()
            fresh_started = True
        assert _post_control(fresh_base, {"action": "pause"})[0] == 200
        assert _post_scene(fresh_base, scene_bytes) == 200
        _assert_same_cells(sim, fresh_sim, base, fresh_base)
    finally:
        _stop_server(fresh_srv, fresh_sim, fresh_started)


def test_paused_undo_publishes_new_state_version(sandbox_server) -> None:
    """Paused edit, then undo: /api/state must publish a new version (mail 241).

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
