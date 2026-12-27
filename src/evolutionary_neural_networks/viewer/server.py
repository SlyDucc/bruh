"""HTTP server for the viewer: the page, JSON endpoints, and a control endpoint.

Endpoints:
    GET  /                      the page (web/matter_viewer.html)
    GET  /api/info              fixed facts about the world (map size, layer and action names)
    GET  /api/status            simulation status (running, paused, step, speed, error)
    GET  /api/state?v=N         latest snapshot; 204 if the caller already has version N
    GET  /api/history?since=S   metrics rows with step > S
    POST /api/control           {"action": "pause" | "resume" | "step" | "reset" | "set", ...}
    GET  /api/cell?x=&y=&z=     sandbox only: one cell and its reactions (404 otherwise)
    GET  /api/agent_senses?slot=  sandbox only: one agent vision mask (404 otherwise)
    GET  /api/scene             sandbox only: scene .npz bytes (404 otherwise)
    POST /api/scene             sandbox only: load scene .npz bytes (404 otherwise)
"""

from __future__ import annotations

import json
import pathlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import torch

STATIC_DIR = pathlib.Path(__file__).resolve().parents[1] / "web"  # the one frontend folder (ADR 0009)
STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
}
MAX_BODY = 128 * 1024  # A batch of 512 brush edits, the largest that the page sends, is about 70 KiB.
MAX_SCENE_BODY = 8 * 1024 * 1024
LOOPBACK = ("127.0.0.1", "localhost", "::1")


class ViewerServer(ThreadingHTTPServer):
    """Serves one simulation. `sim` needs info(), status(), state(v), history(since), and control(cmd).

    On a loopback address the server accepts only requests whose Host header names localhost, so a page on
    another site cannot read the API through DNS rebinding. Control requests must be JSON, which makes a
    browser send a CORS preflight that this server never approves.
    """

    daemon_threads = True

    def __init__(self, address: tuple[str, int], sim, page: str = "matter_viewer.html"):
        super().__init__(address, _Handler)
        self._device = torch.get_default_device()
        self.sim = sim
        self.page = page
        port = self.server_address[1]
        self.allowed_hosts = None
        if address[0] in LOOPBACK:
            self.allowed_hosts = {f"{h}:{port}" for h in ("127.0.0.1", "localhost", "[::1]")}

    def finish_request(self, request, client_address):
        # Request threads need the viewer's device when a control loads a scene or opens a replay.
        with self._device:
            super().finish_request(request, client_address)


def _int_param(query: dict, name: str, default: int) -> int:
    try:
        return int(query.get(name, [default])[0])
    except ValueError:
        return default


class _Handler(BaseHTTPRequestHandler):
    server: ViewerServer  # ty: ignore[incompatible-mutable-override]

    def log_message(self, format, *args):  # noqa: A002 - signature from BaseHTTPRequestHandler
        pass

    def _send(self, status: int, body: bytes = b"", content_type: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _send_json(self, obj, status: int = HTTPStatus.OK) -> None:
        self._send(status, json.dumps(obj, separators=(",", ":"), allow_nan=False).encode())

    def _host_ok(self) -> bool:
        allowed = self.server.allowed_hosts
        if allowed is None or self.headers.get("Host") in allowed:
            return True
        self._send_json({"error": "forbidden host"}, HTTPStatus.FORBIDDEN)
        return False

    def _content_type_ok(self, expected: str, body: int = 0) -> bool:
        """Refuse other types, after `body` bytes of the request are read.

        A page of another site can post plain types here, but not this one.
        """
        if self.headers.get("Content-Type", "").split(";")[0].strip().lower() == expected:
            return True
        self._drain(body)
        self._send_json({"error": f"Content-Type must be {expected}"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
        return False

    def do_GET(self):  # noqa: N802 - name from BaseHTTPRequestHandler
        if not self._host_ok():
            return
        url = urlparse(self.path)
        query = parse_qs(url.query)
        sim = self.server.sim
        if url.path in ("/", "/index.html"):
            self._send(HTTPStatus.OK, (STATIC_DIR / self.server.page).read_bytes(), "text/html; charset=utf-8")
        elif url.path == "/api/info":
            self._send_json(sim.info())
        elif url.path == "/api/status":
            self._send_json(sim.status())
        elif url.path == "/api/state":
            version, data = sim.state(_int_param(query, "v", -1))
            if data is None:
                self.send_response(HTTPStatus.NO_CONTENT)
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Version", str(version))
                self.end_headers()
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Version", str(version))
            self.end_headers()
            self.wfile.write(data)
        elif url.path == "/api/history":
            self._send_json(sim.history(_int_param(query, "since", -1)))
        elif url.path == "/api/cell":
            self._sandbox_cell(sim, query)
        elif url.path == "/api/agent_senses":
            self._sandbox_senses(sim, query)
        elif url.path == "/api/scene":
            self._sandbox_scene_get(sim)
        elif not url.path.startswith("/api/"):
            self._serve_static(url.path)
        else:
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def _sandbox_cell(self, sim, query) -> None:
        if not hasattr(sim, "inspect_cell"):
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        try:
            coords = [int(query[name][0]) for name in ("x", "y", "z")]
        except (KeyError, ValueError, IndexError):
            self._send_json({"error": "x, y, and z parameters are required"}, HTTPStatus.BAD_REQUEST)
            return
        try:
            self._send_json(sim.inspect_cell(*coords))
        except ValueError as e:
            self._send_json({"error": str(e)}, HTTPStatus.BAD_REQUEST)

    def _sandbox_senses(self, sim, query) -> None:
        if not hasattr(sim, "agent_senses"):
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        try:
            self._send_json(sim.agent_senses(_int_param(query, "slot", 0)))
        except ValueError as e:
            self._send_json({"error": str(e)}, HTTPStatus.BAD_REQUEST)

    def _drain(self, remaining: int) -> None:
        """Read the rest of a refused body, because a client that still sends does not see the answer."""
        while remaining > 0:
            chunk = self.rfile.read(min(remaining, 65536))
            if not chunk:
                break
            remaining -= len(chunk)

    def _sandbox_scene_get(self, sim) -> None:
        if not hasattr(sim, "export_scene_bytes"):
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        try:
            self._send(HTTPStatus.OK, sim.export_scene_bytes(), "application/octet-stream")
        except ValueError as e:
            self._send_json({"error": str(e)}, HTTPStatus.BAD_REQUEST)

    def _sandbox_scene_post(self, sim) -> None:
        if not hasattr(sim, "import_scene_bytes"):
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = -1
        if length < 0:
            self._send_json({"error": "bad body length"}, HTTPStatus.BAD_REQUEST)
            return
        if not self._content_type_ok("application/octet-stream", length):
            return
        if length > MAX_SCENE_BODY:
            self._drain(length)
            self._send_json({"error": "scene body too large"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return
        try:
            sim.import_scene_bytes(self.rfile.read(length) if length else b"")
            self._send_json(sim.status() if hasattr(sim, "status") else {"ok": True})
        except ValueError as e:
            self._send_json({"error": str(e)}, HTTPStatus.BAD_REQUEST)

    def _serve_static(self, url_path: str) -> None:
        resolved = (STATIC_DIR / url_path.lstrip("/")).resolve()
        content_type = STATIC_TYPES.get(resolved.suffix)
        if content_type is None or not resolved.is_relative_to(STATIC_DIR.resolve()) or not resolved.is_file():
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        self._send(HTTPStatus.OK, resolved.read_bytes(), content_type)

    def do_POST(self):  # noqa: N802 - name from BaseHTTPRequestHandler
        if not self._host_ok():
            return
        if urlparse(self.path).path == "/api/scene":
            self._sandbox_scene_post(self.server.sim)
            return
        if urlparse(self.path).path != "/api/control":
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        if not self._content_type_ok("application/json"):
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = -1
        if not 0 < length <= MAX_BODY:
            self._send_json({"error": "bad body length"}, HTTPStatus.BAD_REQUEST)
            return
        try:
            cmd = json.loads(self.rfile.read(length))
            if not isinstance(cmd, dict):
                raise ValueError("body must be a JSON object")
            self._send_json(self.server.sim.control(cmd))
        except ValueError as e:  # json.JSONDecodeError is a ValueError
            self._send_json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
