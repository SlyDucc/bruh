"""Dashboard world-viewer process and static-file serving tests."""

import stat
import sys
import threading

import pytest
from dashboard_helpers import _get_raw, _make_project, _request, _wait, _write_es_run

from evolutionary_neural_networks.dashboard import server as server_module
from evolutionary_neural_networks.dashboard.experiments import Experiments
from evolutionary_neural_networks.dashboard.runs import Runs
from evolutionary_neural_networks.dashboard.server import DashboardServer


@pytest.fixture
def project(tmp_path):
    return _make_project(tmp_path)


FAKE_VIEWER = """#!{python}
import socket, sys, time
port = int(sys.argv[sys.argv.index("--port") + 1])
s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(("127.0.0.1", port)); s.listen()
paused = "paused" if "--start-paused" in sys.argv else ""
print("viewer for", sys.argv[sys.argv.index("--load") + 1], paused, flush=True)
time.sleep(60)
"""


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_world_viewer_process(project) -> None:
    from evolutionary_neural_networks.dashboard.viewer_proc import ViewerProcess

    fake = project / "fake-viewer"
    fake.write_text(FAKE_VIEWER.format(python=sys.executable))
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    snaps = project / "runs" / "r1" / "snapshots"
    snaps.mkdir(parents=True)
    (snaps / "step00000010.pkl").write_bytes(b"x")
    (snaps / "step00000020.pkl").write_bytes(b"x")
    (project / "outside.pkl").write_bytes(b"x")

    viewer = ViewerProcess(project, project / "runs", _free_port(), python=str(fake))
    for bad in ("outside.pkl", "runs/r1/snapshots/nope.pkl", "runs/../outside.pkl", "runs/r1/run.json", None):
        with pytest.raises(ValueError):
            viewer.start(bad)
    try:
        viewer.start("runs/r1/snapshots/step00000010.pkl")
        assert _wait(lambda: viewer.status()["ready"])
        assert viewer.status()["snapshot"] == "runs/r1/snapshots/step00000010.pkl"
        assert "paused" in viewer.log_tail()
        viewer.start("runs/r1/snapshots/step00000020.pkl")  # switching stops the first viewer
        assert _wait(lambda: viewer.status()["ready"])
        assert viewer.status()["snapshot"].endswith("step00000020.pkl")
    finally:
        viewer.stop()
    s = viewer.status()
    assert not s["alive"] and s["snapshot"] is None


def test_world_viewer_shows_an_arena_of_a_genome_file(project) -> None:
    from evolutionary_neural_networks.dashboard.viewer_proc import ViewerProcess

    fake = project / "fake-viewer"
    fake.write_text(FAKE_VIEWER.replace('"--load"', '"--arena"').format(python=sys.executable))
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    d = _write_es_run(project, "es-a", 1, [{"generation": 0, "sec": 1.0}])
    (d / "genomes-best.npz").write_bytes(b"x")
    assert Runs(project / "runs", project).detail("es-a")["genome_files"] == ["runs/es-a/genomes-best.npz"]

    viewer = ViewerProcess(project, project / "runs", _free_port(), python=str(fake))
    for bad in ({"rank": -1}, {"rank": "1"}, {"seed": True}, {"seed": 1.5}):
        with pytest.raises(ValueError):
            viewer.start("runs/es-a/genomes-best.npz", **bad)
    try:
        viewer.start("runs/es-a/genomes-best.npz", rank=2, seed=7)
        assert _wait(lambda: viewer.status()["ready"])
        s = viewer.status()
        assert s["snapshot"] == "runs/es-a/genomes-best.npz" and s["arena"] == {"rank": 2, "seed": 7}
        assert "viewer for runs/es-a/genomes-best.npz" in viewer.log_tail()
    finally:
        viewer.stop()
    assert "arena" not in viewer.status()


def test_api_without_a_viewer(project) -> None:
    server = DashboardServer(("127.0.0.1", 0), project, Runs(project / "runs", project), Experiments(project / "e"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        assert _request(port, "/api/viewer") == (200, None)
        assert _request(port, "/api/viewer/start", {"snapshot": "runs/x.pkl"})[0] == 400
    finally:
        server.shutdown()
        server.server_close()


def test_static_files_are_served_from_the_static_dir_only(project, tmp_path, monkeypatch) -> None:
    static = tmp_path / "static"
    (static / "js" / "kinds").mkdir(parents=True)
    (static / "css").mkdir()
    (static / "index.html").write_text("<title>t</title>")
    (static / "css" / "a.css").write_text("body {}")
    (static / "js" / "kinds" / "train.js").write_text("export const x = 1;")
    (static / "notes.txt").write_text("secret")
    monkeypatch.setattr(server_module, "STATIC_DIR", static)
    server = DashboardServer(("127.0.0.1", 0), project, Runs(project / "runs", project), Experiments(project / "e"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        assert _get_raw(port, "/")[::2] == (200, b"<title>t</title>")
        assert _get_raw(port, "/index.html")[0] == 200
        assert _get_raw(port, "/css/a.css")[:2] == (200, "text/css; charset=utf-8")
        status, content_type, body = _get_raw(port, "/js/kinds/train.js")
        assert (status, content_type, body) == (200, "text/javascript; charset=utf-8", b"export const x = 1;")
        for bad in ("/notes.txt", "/js", "/js/nope.js", "/../server.py", "/%2e%2e/server.py", "/js/../../server.py"):
            assert _get_raw(port, bad)[0] == 404, bad
        assert _get_raw(port, "/api/nope")[0] == 404
        assert _request(port, "/css/a.css", host="evil.example")[0] == 403
    finally:
        server.shutdown()
        server.server_close()
