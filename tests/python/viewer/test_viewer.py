"""Viewer server HTTP route and control tests."""

import json
import threading
import urllib.error
import urllib.request

import pytest
import torch

from evolutionary_neural_networks.viewer import server as viewer_server
from evolutionary_neural_networks.viewer.server import ViewerServer


class FakeSim:
    def __init__(self) -> None:
        self.commands: list[dict] = []

    def info(self) -> dict:
        return {"world_size": 32, "device": torch.empty(0).device.type}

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


@pytest.fixture(scope="module")
def server():
    # A non-CPU default detects missing device propagation to a request thread, even on a CPU host.
    with torch.device("meta"):
        srv = ViewerServer(("127.0.0.1", 0), FakeSim())
    thread = threading.Thread(target=lambda: srv.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    yield srv, f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


@pytest.fixture(autouse=True)
def _clear_commands(server):
    """Reset the shared FakeSim's command log so tests stay order-independent."""
    server[0].sim.commands.clear()


def _status(request) -> int:
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(request)
    return e.value.code


def _get(url: str):
    with urllib.request.urlopen(url) as r:
        return r.status, r.headers, r.read()


def test_server_routes(server) -> None:
    srv, base = server
    status, _, body = _get(base + "/")
    assert status == 200 and b"<canvas" in body
    assert json.loads(_get(base + "/api/info")[2]) == {"world_size": 32, "device": "meta"}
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


def test_server_takes_a_scene_only_from_its_own_page(server, monkeypatch) -> None:
    """A page of another site can post plain text here without a check by the browser, but not an octet stream."""
    srv, base = server
    scenes = []
    monkeypatch.setattr(srv.sim, "import_scene_bytes", scenes.append, raising=False)

    def post(content_type, data=b"scene"):
        return urllib.request.Request(base + "/api/scene", data=data, headers={"Content-Type": content_type})

    # A large body gives the answer too, not a broken connection.
    assert _status(post("text/plain", bytes(4 << 20))) == 415 and scenes == []
    with urllib.request.urlopen(post("Application/Octet-Stream")) as answer:
        assert answer.status == 200 and scenes == [b"scene"]
    monkeypatch.setattr(viewer_server, "MAX_SCENE_BODY", 4)
    assert _status(post("application/octet-stream")) == 413 and len(scenes) == 1


def test_server_keeps_files_outside_the_page_folder_private(server, monkeypatch, tmp_path) -> None:
    (tmp_path / "web").mkdir()
    for path in ("private.css", "web/page.css"):
        (tmp_path / path).write_text("x")
    monkeypatch.setattr(viewer_server, "STATIC_DIR", tmp_path / "web")
    assert _get(server[1] + "/page.css")[0] == 200
    assert _status(server[1] + "/../private.css") == 404
