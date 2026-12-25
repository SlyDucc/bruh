"""Fast tests for the matter viewer adapter: static routes, demo terrain, control, and one tiny step.

No simulation thread is started and no browser runs. The HTTP tests use a
`FakeSim` on an ephemeral port, like `test_viewer.py`.
"""

import json
import math
import threading
import urllib.error
import urllib.request

import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.io import BrainAction
from evolutionary_neural_networks.matter import render
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.viewer import matter as matter_cli
from evolutionary_neural_networks.viewer.matter_sim import (
    MAX_SEED,
    MatterSimConfig,
    MatterSimulation,
    build_demo_cells,
)
from evolutionary_neural_networks.viewer.server import ViewerServer


class FakeSim:
    def info(self) -> dict:
        return {"kind": "matter"}

    def status(self) -> dict:
        return {"status": "running", "step": 0}

    def state(self, since: int):
        return (0, b"{}")

    def history(self, since: int) -> list[dict]:
        return []

    def control(self, cmd: dict) -> dict:
        return {"status": "ok"}


@pytest.fixture(scope="module")
def server():
    # FakeSim is stateless, so one module-scoped server serves every test.
    srv = ViewerServer(("127.0.0.1", 0), FakeSim(), page="matter_viewer.html")
    thread = threading.Thread(target=lambda: srv.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def _get(url: str):
    with urllib.request.urlopen(url) as r:
        return r.status, r.headers.get_content_type(), r.read()


def _get_status(url: str) -> int:
    try:
        return _get(url)[0]
    except urllib.error.HTTPError as e:
        return e.code


def test_static_routes_serve_page_and_web_assets(server) -> None:
    status, content_type, body = _get(server + "/")
    assert status == 200 and content_type == "text/html" and b"<canvas" in body
    status, content_type, _ = _get(server + "/css/tokens.css")
    assert status == 200 and content_type == "text/css"
    status, content_type, _ = _get(server + "/matter/main.js")
    assert status == 200 and content_type == "text/javascript"


@pytest.mark.parametrize(
    "path",
    ["/../__init__.py", "/%2e%2e/viewer/server.py", "/viewer/server.py", "/nope.txt", "/api/nope"],
)
def test_static_routes_reject_traversal_and_other_files(server, path) -> None:
    assert _get_status(server + path) == 404


def test_demo_cells_deterministic_and_seed_sensitive(chem) -> None:
    grid = Config(16, 10, 16)
    first, _ = build_demo_cells(grid, chem, 7)
    again, _ = build_demo_cells(grid, chem, 7)
    other, _ = build_demo_cells(grid, chem, 8)
    np.testing.assert_array_equal(np.asarray(first.material), np.asarray(again.material))
    assert not np.array_equal(np.asarray(first.material), np.asarray(other.material))


def test_demo_cells_contents_and_spawns(chem) -> None:
    cells, spawns = build_demo_cells(Config(16, 10, 16), chem, 3)
    material = np.asarray(cells.material)
    for name in ("soil", "water", "sand", "plant", "fire"):
        assert (material == chem.names.index(name)).any(), name
    assert spawns is not None and spawns.shape[1] == 3 and spawns.dtype == np.int32
    state = np.asarray(chem.state)
    for x, y, z in spawns:
        here = int(material[x, y, z])
        assert here not in (chem.names.index("fire"), chem.names.index("water"))
        assert state[here] in (2, 3)  # passable liquid or gas states
        below = int(material[x, y - 1, z])
        assert below not in (chem.names.index("fire"), chem.names.index("water"))
        assert state[below] in (0, 1)  # solid or powder floor


@pytest.mark.parametrize("shape", [(16, 10, 16), (32, 16, 32)])
def test_demo_pond_carved_into_thick_floor(chem, shape) -> None:
    cells, _ = build_demo_cells(Config(*shape), chem, 42)
    material = np.asarray(cells.material)
    water = chem.names.index("water")
    soil = chem.names.index("soil")
    assert (material == water).any()
    # The floor is 3 cells of soil thick away from the pond and the rock ridge.
    assert (material[1, 1:4, 5] == soil).all()
    empty = np.asarray(chem.empty, dtype=bool)
    state = np.asarray(chem.state)
    liquid = render.STATE_NAMES.index("liquid")
    above = material[:, 1:, :]
    capped = (material[:, :-1, :] == water) & ~empty[above] & (state[above] != liquid)
    assert not capped.any()


def test_info_schema() -> None:
    sim = MatterSimulation(MatterSimConfig())
    info = sim.info()
    assert set(info) == {
        "kind",
        "shape",
        "layout",
        "top_layout",
        "cell_size_m",
        "tick_s",
        "physics_ticks",
        "num_agents",
        "seed",
        "max_steps_per_tick",
        "max_tps",
        "overlays",
        "state_names",
        "palette",
    }
    assert info["kind"] == "matter"
    assert info["shape"] == [32, 16, 32]
    assert info["layout"] == "zyx" and info["top_layout"] == "zx"
    assert info["overlays"] == list(render.OVERLAY_NAMES)
    assert info["state_names"] == list(render.STATE_NAMES)
    assert set(info["palette"]) == {"names", "colors", "states", "empty"}
    assert sim._thread.is_alive() is False


def test_control_happy_paths() -> None:
    sim = MatterSimulation(MatterSimConfig())
    assert sim.control({"action": "pause"})["paused"] is True
    assert sim.control({"action": "resume"})["paused"] is False
    stepped = sim.control({"action": "step"})
    assert stepped["paused"] is True and sim._pending_steps == 1
    sim.control({"action": "reset", "seed": 7})
    assert sim._reset_seed == 7
    assert sim.status()["seed"] == 42  # the thread applies a queued reset
    assert sim.control({"action": "set", "steps_per_tick": 5})["steps_per_tick"] == 5
    assert sim.control({"action": "set", "max_tps": 5})["max_tps"] == 5.0
    both = sim.control({"action": "set", "steps_per_tick": 2, "max_tps": 3.5})
    assert both["steps_per_tick"] == 2 and both["max_tps"] == 3.5
    assert set(both) == {
        "status",
        "paused",
        "step",
        "tick",
        "epoch",
        "seed",
        "steps_per_tick",
        "max_tps",
        "steps_per_sec",
        "error",
    }
    assert sim._thread.is_alive() is False


@pytest.fixture(scope="module")
def reject_sim(chem):
    return MatterSimulation(MatterSimConfig(), chem=chem)


@pytest.mark.parametrize(
    "cmd",
    [
        {},
        {"action": "explode"},
        {"action": "reset", "seed": -1},
        {"action": "reset", "seed": MAX_SEED + 1},
        {"action": "reset", "seed": True},
        {"action": "reset", "seed": 1.5},
        {"action": "reset", "seed": "7"},
        {"action": "set"},
        {"action": "set", "foo": 1},
        {"action": "set", "steps_per_tick": 0},
        {"action": "set", "steps_per_tick": 65},
        {"action": "set", "steps_per_tick": True},
        {"action": "set", "steps_per_tick": 1.5},
        {"action": "set", "max_tps": True},
        {"action": "set", "max_tps": math.nan},
        {"action": "set", "max_tps": math.inf},
        {"action": "set", "max_tps": 0.4},
        {"action": "set", "max_tps": 61.0},
        {"action": "set", "max_tps": "10"},
        {"action": "set", "steps_per_tick": 0, "max_tps": 5.0},
    ],
)
def test_control_rejects_bad_commands(reject_sim, cmd) -> None:
    sim = reject_sim
    before = sim.status()
    with pytest.raises(ValueError):
        sim.control(cmd)
    assert sim.status() == before
    assert sim._thread.is_alive() is False


class StubBrain:
    """Minimal brain for one tiny step: zero carry, zero logits, no genome init."""

    def initialize_carry(self, rng, input_shape):
        return jnp.zeros(())

    def apply(self, genome, carry, obs):
        return BrainAction(jnp.zeros((13,))), carry


@pytest.mark.parametrize("private_config", [None, {"hidden": 16}])
def test_reset_with_unhashable_brain(chem, private_config):
    class CustomBrain(StubBrain):
        __hash__ = None
        config = private_config

        def init(self, key, carry, obs):
            return key

    config = MatterSimConfig(size_x=8, size_y=8, size_z=8, num_agents=2)
    sim = MatterSimulation(config, chem=chem, brain=CustomBrain())
    sim.reset_state(7)
    assert sim._genomes.shape == (2, 2)
    assert sim.info()["seed"] == sim.status()["seed"] == 7


def test_a_command_ends_the_batch_and_each_step_click_runs_one_batch(chem, monkeypatch) -> None:
    sim = MatterSimulation(MatterSimConfig(steps_per_tick=3), chem=chem, brain=StubBrain())
    queued = []

    def step_once():
        queued.append(sim._pending_steps)
        if len(queued) == 1:  # Two clicks while the first batch of the running world is not complete.
            sim.control({"action": "step"})
            sim.control({"action": "step"})
        sim._stop = len(queued) == 7

    monkeypatch.setattr(sim, "reset_state", lambda seed: None)
    monkeypatch.setattr(sim, "step_once", step_once)
    sim.start()
    sim._thread.join(10)
    assert not sim._thread.is_alive() and queued == [0, 1, 1, 1, 0, 0, 0]


@pytest.mark.slow  # the first jitted world step compiles for over 10 s on CPU
def test_step_once_tiny_grid_with_stub_brain(chem) -> None:
    config = MatterSimConfig(size_x=4, size_y=4, size_z=4, num_agents=2, physics_ticks=2, seed=3)
    sim = MatterSimulation(config, chem=chem, brain=StubBrain())
    sim.reset_state()
    sim.step_once()
    status = sim.status()
    assert status["step"] == 1 and status["tick"] == 2
    version, raw = sim.state(-1)
    assert raw is not None
    payload = json.loads(raw)
    json.dumps(payload, allow_nan=False)
    assert payload["step"] == 1 and payload["tick"] == 2 and payload["shape"] == [4, 4, 4]
    rows = sim.history(-1)
    assert len(rows) == 1 and rows[0]["step"] == 1 and rows[0]["tick"] == 2
    assert sim.state(version) == (version, None)
    assert sim._thread.is_alive() is False


def test_parse_args_defaults() -> None:
    args = matter_cli.parse_args([])
    assert args.host == "127.0.0.1" and args.port == 8080
    assert args.size == [32, 16, 32]
    assert args.agents == 4 and args.seed == 42
    assert args.steps_per_tick == 1 and args.max_tps == 30.0
    assert args.start_paused is False and args.gpu is False
