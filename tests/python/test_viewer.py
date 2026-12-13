"""Viewer encoding, snapshot payload, and control-route tests."""

import base64
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from evolutionary_neural_networks.viewer import encode
from evolutionary_neural_networks.viewer.server import ViewerServer


def test_encode_layer_transposes_and_quantizes() -> None:
    arr = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 8.0]])  # indexed [x, y]: 2 wide, 3 high
    out = encode.encode_layer(arr)
    q = np.frombuffer(base64.b64decode(out["data"]), dtype=np.uint8).reshape(out["h"], out["w"])
    assert (out["w"], out["h"], out["lo"], out["hi"]) == (2, 3, 0.0, 8.0)
    assert q[0, 0] == 0 and q[2, 1] == 255  # [y][x]
    assert q[1, 1] == round(4 / 8 * 255)


def test_encode_layer_handles_flat_and_nan() -> None:
    out = encode.encode_layer(np.full((2, 2), np.nan))
    assert out["lo"] == out["hi"] == 0.0
    out = encode.encode_layer(np.ones((2, 2)))
    assert set(base64.b64decode(out["data"])) == {0}


def _host(n_agents: int = 3) -> dict:
    return {
        "t": 7,
        "alive": np.array([True, False, True][:n_agents]),
        "agent_x": np.array([1.0, 2.0, 3.0]),
        "agent_y": np.array([4.0, 5.0, 6.0]),
        "energy": np.array([10.0, 0.0, np.nan]),
        "age": np.array([1.0, 2.0, 3.0]),
        "last_action": np.zeros((3, len(encode.ACTION_NAMES))),
        "bot_alive": np.array([True]),
        "bot_x": np.array([9.0]),
        "bot_y": np.array([9.0]),
        "bot_energy": np.array([64.0]),
        "terrain": {name: np.zeros((4, 4)) for name in encode.LAYERS},
        "brain_type": np.array([0, 1, 1]),
    }


def test_snapshot_payload_keeps_alive_agents_and_is_strict_json() -> None:
    payload = encode.snapshot_payload(_host())
    assert payload["step"] == 7
    assert payload["agents"]["x"] == [1.0, 3.0]
    assert payload["agents"]["energy"] == [10.0, 0.0]  # NaN becomes 0
    assert payload["agents"]["type"] == [0, 1]
    assert payload["agents"]["slot"] == [0, 2]
    json.dumps(payload, allow_nan=False)


def test_metrics_row_turns_nan_into_none() -> None:
    assert encode.metrics_row(5, {"a": np.float32(1.5), "b": np.nan}) == {"step": 5, "a": 1.5, "b": None}


class FakeSim:
    def __init__(self) -> None:
        self.commands: list[dict] = []

    def info(self) -> dict:
        return {"world_size": 32}

    def status(self) -> dict:
        return {"status": "running", "step": 3}

    def state(self, since: int):
        return (2, None) if since == 2 else (2, b'{"step":3}')

    def history(self, since: int) -> list[dict]:
        return [row for row in ({"step": 1}, {"step": 3}) if row["step"] > since]

    def control(self, cmd: dict) -> dict:
        if cmd.get("action") not in ("pause", "resume"):
            raise ValueError("unknown action")
        self.commands.append(cmd)
        return {"status": "paused"}


@pytest.fixture
def server():
    srv = ViewerServer(("127.0.0.1", 0), FakeSim())
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv, f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def _get(url: str):
    with urllib.request.urlopen(url) as r:
        return r.status, r.headers, r.read()


def test_server_routes(server) -> None:
    srv, base = server
    status, _, body = _get(base + "/")
    assert status == 200 and b"<canvas" in body
    assert json.loads(_get(base + "/api/info")[2]) == {"world_size": 32}
    status, headers, body = _get(base + "/api/state?v=-1")
    assert status == 200 and headers["X-Version"] == "2" and json.loads(body) == {"step": 3}
    assert _get(base + "/api/state?v=2")[0] == 204
    assert json.loads(_get(base + "/api/history?since=1")[2]) == [{"step": 3}]
    with pytest.raises(urllib.error.HTTPError) as e:
        _get(base + "/nope")
    assert e.value.code == 404


def test_server_control(server) -> None:
    srv, base = server

    def post(body: bytes):
        req = urllib.request.Request(base + "/api/control", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())

    assert post(b'{"action":"pause"}') == (200, {"status": "paused"})
    assert srv.sim.commands == [{"action": "pause"}]
    for bad in (b'{"action":"explode"}', b"not json", b"[1]"):
        with pytest.raises(urllib.error.HTTPError) as e:
            post(bad)
        assert e.value.code == 400


def test_server_rejects_foreign_host_and_non_json_control(server) -> None:
    srv, base = server
    req = urllib.request.Request(base + "/api/status", headers={"Host": "evil.example:80"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req)
    assert e.value.code == 403
    req = urllib.request.Request(
        base + "/api/control", data=b'{"action":"pause"}', headers={"Content-Type": "text/plain"}
    )
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req)
    assert e.value.code == 415
    assert srv.sim.commands == []


@pytest.fixture
def stub_sim(monkeypatch):
    """A Simulation whose JaxLife World is a stub; the thread is never started."""
    import sys
    import types

    from evolutionary_neural_networks.viewer import sim as sim_mod

    module = types.ModuleType("world.world")
    module.World = lambda config: object()
    monkeypatch.setitem(sys.modules, "world", types.ModuleType("world"))
    monkeypatch.setitem(sys.modules, "world.world", module)
    return sim_mod.Simulation(sim_mod.jaxlife_config(num_agents=8, map_size=8))


@pytest.mark.parametrize(
    "cmd",
    [
        {"action": "reset", "seed": 2**32},
        {"action": "reset", "seed": -1},
        {"action": "reset", "seed": True},
        {"action": "reset", "seed": "7"},
        {"action": "set", "steps_per_tick": 0},
        {"action": "set", "steps_per_tick": 1.5},
        {"action": "explode"},
    ],
)
def test_control_rejects_bad_commands(stub_sim, cmd) -> None:
    with pytest.raises(ValueError):
        stub_sim.control(cmd)


def test_control_state_machine(stub_sim) -> None:
    assert stub_sim.control({"action": "step"})["paused"] is True
    stub_sim.control({"action": "step"})
    assert stub_sim._pending_steps == 2
    status = stub_sim.control({"action": "resume"})
    assert status["paused"] is False and stub_sim._pending_steps == 0
    assert stub_sim.control({"action": "set", "steps_per_tick": 64})["steps_per_tick"] == 64
    stub_sim.control({"action": "reset", "seed": 7})
    assert stub_sim._reset_seed == 7
    assert stub_sim.status()["seed"] == 42  # changes when the thread applies the reset
