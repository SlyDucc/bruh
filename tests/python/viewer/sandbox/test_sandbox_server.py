"""Contract tests for the sandbox HTTP server, simulation, and CLI.
Pinned shapes:

- ``viewer.sandbox.sim.SandboxSimulation`` boots a small CPU grid, serves through
  ``ViewerServer`` untouched, and exposes ``info()``, ``status()``, ``control(cmd)``,
  ``start()``/``stop()`` like ``MatterSimulation``.
- ``GET /api/info``: standard matter keys plus ``"sandbox": True``, ``"palette"``
  (``render.palette_info`` keys), ``"pass_names"``, ``"presets"``, ``"agent_kinds"``, and ``"has_genome"``.
- ``GET /api/status``: standard keys plus ``"pass_enabled"``, ``"pass_rates"``, ``"undo_depth"``, ``"redo_depth"``,
  ``"has_snapshot"``, ``"preset"``, and ``"agent_kinds"``.
- ``POST /api/control`` commands: existing ``pause``/``resume``/``step``/``reset``/``set`` plus
  ``edit`` (``{"action": "edit", "edit": {...}}`` via ``viewer.sandbox.scene_io.apply_edit``), ``undo``,
  ``redo``, ``snapshot``, ``restore``, ``passes`` (``enabled``/``rates`` as positional lists
  aligned with ``pass_names``), ``tick`` (``{"action": "tick", "n": int}``), ``spawn_agent``
  (``x``/``y``/``z``/``kind``, optional ``facing``/``slot``), and ``preset`` (``{"action": "preset", "name": str}``).
- ``GET /api/cell?x=&y=&z=``: cell fields plus a ``reactions`` list.
- ``GET /api/agent_senses?slot=``: the ``agent_vision_mask`` dict keys.
- ``GET``/``POST /api/scene``: ``application/octet-stream`` bytes, POST capped at ``MAX_SCENE_BODY``.
- CLI: ``--sandbox``, ``--grid X Y Z`` (overrides ``--size``), ``--preset NAME``, ``--scene FILE``
  (implies ``--sandbox``); ``--sandbox`` alone resolves the preset to ``"empty"``.
"""

import json
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from evolutionary_neural_networks.viewer import matter as matter_cli
from evolutionary_neural_networks.viewer.server import ViewerServer

GRID = (6, 6, 6)  # smallest with soil floor (y<=2) + interior spawn; shape pinned, started sims unshared
PASS_NAMES = ("move", "support", "react", "heat", "fire", "charge", "life", "fields", "moisture")
CELL_KEYS = {
    "x",
    "y",
    "z",
    "material",
    "material_name",
    "state",
    "temp",
    "charge",
    "burn",
    "age",
    "light",
    "odor",
    "sound",
    "reactions",
}
REACTION_KEYS = {
    "dir",
    "nx",
    "ny",
    "nz",
    "neighbor_material",
    "neighbor_name",
    "prod_self",
    "prod_neighbor",
    "chance",
    "temp_lo",
    "temp_hi",
    "eligible_now",
}
SENSES_KEYS = {"slot", "alive", "pos", "facing", "aim_pos", "visible_cells", "touch_cells", "scalar"}


def _make_sim(grid=GRID, seed: int = 42, preset: str = "empty", chem=None):
    """Build a SandboxSimulation on a small grid.

    The pinned primary form mirrors ``MatterSimulation``: a
    ``SandboxSimConfig`` dataclass passed positionally. Later attempts are
    fallbacks for equivalent spellings; a ``TypeError`` from an unmatched
    signature moves to the next attempt, any other error propagates.
    """
    from evolutionary_neural_networks.sim_adapter.cells import Config
    from evolutionary_neural_networks.viewer.sandbox.sim import SandboxSimulation

    try:
        from evolutionary_neural_networks.viewer.sandbox.sim import SandboxSimConfig
    except ImportError:
        SandboxSimConfig = None
    cfg = Config(*grid)

    def attempts():
        if SandboxSimConfig is not None:
            sim_cfg = SandboxSimConfig(
                size_x=grid[0], size_y=grid[1], size_z=grid[2], num_agents=0, seed=seed, preset=preset
            )
            yield lambda: SandboxSimulation(sim_cfg, chem=chem)
            yield lambda: SandboxSimulation(
                SandboxSimConfig(size_x=grid[0], size_y=grid[1], size_z=grid[2], seed=seed, preset=preset)
            )
            yield lambda: SandboxSimulation(SandboxSimConfig(grid=cfg, seed=seed, preset=preset))
        yield lambda: SandboxSimulation(grid=cfg, seed=seed, preset=preset)
        yield lambda: SandboxSimulation(cfg, seed=seed, preset=preset)

    last_error: TypeError | None = None
    for attempt in attempts():
        try:
            return attempt()
        except TypeError as e:
            last_error = e
    raise AssertionError(f"no SandboxSimulation constructor form matched: {last_error}") from last_error


def _start_server(sim):
    srv = ViewerServer(("127.0.0.1", 0), sim, page="matter_viewer.html")
    thread = threading.Thread(target=lambda: srv.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def _stop_server(srv, sim, started: bool) -> None:
    srv.shutdown()
    srv.server_close()
    if started and hasattr(sim, "stop"):
        sim.stop(timeout=5)


def _get(url: str):
    with urllib.request.urlopen(url) as r:
        return r.status, r.headers.get_content_type(), r.read()


def _get_json(base: str, path: str) -> dict:
    status, _, body = _get(base + path)
    assert status == 200
    return json.loads(body)


def _post_control(base: str, cmd: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        base + "/api/control",
        data=json.dumps(cmd).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def _post_scene(base: str, raw: bytes) -> int:
    req = urllib.request.Request(base + "/api/scene", data=raw, headers={"Content-Type": "application/octet-stream"})
    try:
        with urllib.request.urlopen(req) as r:
            r.read()
            return r.status
    except urllib.error.HTTPError as e:
        e.read()
        return e.code


def _wait_until(predicate, timeout: float = 30.0, what: str = "condition") -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


def _cell(base: str, x: int, y: int, z: int) -> dict:
    return _get_json(base, f"/api/cell?x={x}&y={y}&z={z}")


def _wait_material(base: str, x: int, y: int, z: int, material: int) -> dict:
    found = {}

    def check() -> bool:
        found.clear()
        found.update(_cell(base, x, y, z))
        return found.get("material") == material

    _wait_until(check, timeout=10.0, what=f"cell ({x},{y},{z}) material={material}")
    return found


def _wait_status(base: str, key: str, expected, timeout: float = 10.0) -> dict:
    found = {}

    def check() -> bool:
        found.clear()
        found.update(_get_json(base, "/api/status"))
        return found.get(key) == expected

    _wait_until(check, timeout=timeout, what=f"status[{key!r}]=={expected!r}")
    return found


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


def test_sandbox_http_roundtrip_fast(sandbox_server) -> None:
    """Fast non-physics HTTP checks; physics stays slow below."""
    _, base = sandbox_server
    assert _post_control(base, {"action": "pause"})[0] == 200
    info = _get_json(base, "/api/info")
    assert info["sandbox"] is True and info["shape"] == list(GRID)
    assert set(info["palette"]) >= {"names", "colors", "states", "empty"}
    assert info["pass_names"] == list(PASS_NAMES)
    assert "empty" in info["presets"] and "random" in info["agent_kinds"] and "has_genome" in info
    names = info["palette"]["names"]
    soil_id = names.index("soil")
    sand_id = names.index("sand") if "sand" in names else names.index("stone")
    air_id = names.index("air") if "air" in names else int(np.argmax(info["palette"]["empty"]))
    _wait_status(base, "undo_depth", 0)
    assert _wait_status(base, "redo_depth", 0)["has_snapshot"] is False
    # Paint at y=4: the empty-preset floor is soil to y=2, so undo restores air, not soil.
    paint = {"action": "edit", "edit": {"op": "paint", "x": 2, "y": 4, "z": 2, "material": soil_id}}
    assert _post_control(base, paint)[0] == 200
    assert _wait_material(base, 2, 4, 2, soil_id)["material_name"] == "soil"
    _wait_status(base, "undo_depth", 1)
    assert _post_control(base, {"action": "undo"})[0] == 200
    _wait_material(base, 2, 4, 2, air_id)
    _wait_status(base, "redo_depth", 1)
    assert _post_control(base, {"action": "redo"})[0] == 200
    _wait_material(base, 2, 4, 2, soil_id)
    _wait_status(base, "undo_depth", 1)
    assert _post_control(base, {"action": "snapshot"})[0] == 200
    _wait_status(base, "has_snapshot", True)
    paint2 = {"action": "edit", "edit": {"op": "paint", "x": 3, "y": 4, "z": 2, "material": sand_id}}
    assert _post_control(base, paint2)[0] == 200
    _wait_material(base, 3, 4, 2, sand_id)
    epoch = _get_json(base, "/api/status")["epoch"]
    assert _post_control(base, {"action": "restore"})[0] == 200
    _wait_status(base, "epoch", epoch + 1)  # The page then drops its selection, because the slots can change.
    _wait_material(base, 2, 4, 2, soil_id)
    _wait_material(base, 3, 4, 2, air_id)
    enabled = [True] * len(PASS_NAMES)
    enabled[0] = False
    rates = [1] * len(PASS_NAMES)
    rates[0] = 2
    status, body = _post_control(base, {"action": "passes", "enabled": enabled, "rates": rates})
    assert status == 200 and isinstance(body, dict)
    pass_status = _get_json(base, "/api/status")
    assert pass_status["pass_enabled"] == enabled
    assert pass_status["pass_rates"] == rates
    assert pass_status["agent_kinds"] == info["agent_kinds"]
    cell = _cell(base, 2, 2, 2)
    assert set(cell) >= CELL_KEYS
    assert (cell["x"], cell["y"], cell["z"]) == (2, 2, 2)
    assert cell["material"] == soil_id and cell["material_name"] == "soil"
    assert isinstance(cell["reactions"], list)
    for reaction in cell["reactions"]:
        assert set(reaction) >= REACTION_KEYS
    status, content_type, scene_bytes = _get(base + "/api/scene")
    assert status == 200 and content_type == "application/octet-stream" and scene_bytes
    from evolutionary_neural_networks.viewer.server import MAX_SCENE_BODY

    assert _post_scene(base, b"\x00" * (MAX_SCENE_BODY + 1)) == 413
    assert _post_control(base, {"action": "preset", "name": "empty", "seed": 7})[0] == 200
    _wait_status(base, "preset", "empty")
    assert _get_json(base, "/api/info")["shape"] == list(GRID)


def test_cli_parse_sandbox_flags() -> None:
    defaults = matter_cli.parse_args([])
    assert defaults.sandbox is False
    assert defaults.preset is None and defaults.scene is None and defaults.grid is None
    # Existing flags stay backward-compatible.
    assert defaults.host == "127.0.0.1" and defaults.port == 8080
    assert defaults.size == [32, 16, 32]
    assert defaults.agents == 4 and defaults.seed == 42
    assert defaults.steps_per_tick == 1 and defaults.max_tps == 30.0
    assert defaults.start_paused is False and defaults.gpu is False

    # --sandbox alone starts paused-ready on the empty preset.
    sandbox = matter_cli.parse_args(["--sandbox"])
    assert sandbox.sandbox is True
    assert sandbox.preset == "empty"
    assert sandbox.scene is None

    # An explicit preset wins over the sandbox default.
    for name in ("ecosystem", "groves", "valleys", "washes"):
        preset = matter_cli.parse_args(["--sandbox", "--preset", name])
        assert preset.sandbox is True and preset.preset == name

    # --scene implies --sandbox and carries no preset default.
    scene = matter_cli.parse_args(["--scene", "saved.npz"])
    assert scene.sandbox is True
    assert scene.scene is not None and str(scene.scene).endswith("saved.npz")
    assert scene.preset is None

    # --grid parses as X Y Z and overrides --size when both are given.
    grid_only = matter_cli.parse_args(["--sandbox", "--grid", "12", "12", "12"])
    assert list(grid_only.grid) == [12, 12, 12]
    both = matter_cli.parse_args(["--sandbox", "--size", "8", "8", "8", "--grid", "12", "10", "12"])
    assert list(both.grid) == [12, 10, 12]
    assert list(both.size) == [12, 10, 12]

    # Existing flags still parse alongside the sandbox flags.
    mixed = matter_cli.parse_args(
        ["--sandbox", "--port", "9090", "--agents", "2", "--seed", "7", "--start-paused", "--preset", "empty"]
    )
    assert mixed.port == 9090 and mixed.agents == 2 and mixed.seed == 7
    assert mixed.start_paused is True and mixed.preset == "empty"
