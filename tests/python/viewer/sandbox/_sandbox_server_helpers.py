"""Run isolated loopback sandbox servers and exercise their HTTP endpoints."""

import json
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager

from evolutionary_neural_networks.viewer.sandbox.sim import SandboxSimConfig, SandboxSimulation
from evolutionary_neural_networks.viewer.server import ViewerServer

GRID = (6, 6, 6)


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


@contextmanager
def running_sandbox(chem):
    sim = SandboxSimulation(SandboxSimConfig(*GRID, num_agents=0, seed=42, preset="empty"), chem=chem)
    srv, base = _start_server(sim)
    started = False
    try:
        sim.start()
        started = True
        yield sim, base
    finally:
        _stop_server(srv, sim, started)
