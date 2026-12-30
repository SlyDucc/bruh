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

import numpy as np
from _sandbox_server_helpers import (
    GRID,
    _cell,
    _get,
    _get_json,
    _post_control,
    _post_scene,
    _wait_material,
    _wait_status,
)

from evolutionary_neural_networks.viewer import matter as matter_cli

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


def test_sandbox_http_roundtrip_fast(sandbox_server) -> None:
    """Fast non-physics HTTP checks; the slow HTTP test also runs physics."""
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
