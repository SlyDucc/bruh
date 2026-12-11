"""HTTP server for the viewer: the page, JSON endpoints, and a control endpoint. Standard library only.

Endpoints:
    GET  /                      the page (web/viewer.html)
    GET  /api/info              fixed facts about the world (map size, layer and action names)
    GET  /api/status            simulation status (running, paused, step, speed, error)
    GET  /api/state?v=N         latest snapshot; 204 if the caller already has version N
    GET  /api/history?since=S   metrics rows with step > S
    POST /api/control           {"action": "pause" | "resume" | "step" | "reset" | "set", ...}
"""

from __future__ import annotations

import json
import pathlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

STATIC_DIR = pathlib.Path(__file__).resolve().parents[1] / "web"  # the one frontend folder (ADR 0009)
STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
}
MAX_BODY = 4096
LOOPBACK = ("127.0.0.1", "localhost", "::1")


class ViewerServer(ThreadingHTTPServer):
    """Serves one simulation. `sim` needs info(), status(), state(v), history(since), and control(cmd).

    On a loopback address the server accepts only requests whose Host header names localhost, so a page on
    another site cannot read the API through DNS rebinding. Control requests must be JSON, which makes a
    browser send a CORS preflight that this server never approves.
    """

    daemon_threads = True

    def __init__(self, address: tuple[str, int], sim, page: str = "viewer.html"):
        super().__init__(address, _Handler)
        self.sim = sim
        self.page = page
        port = self.server_address[1]
        self.allowed_hosts = None
        if address[0] in LOOPBACK:
            self.allowed_hosts = {f"{h}:{port}" for h in ("127.0.0.1", "localhost", "[::1]")}


def _int_param(query: dict, name: str, default: int) -> int:
    try:
        return int(query.get(name, [default])[0])
    except ValueError:
        return default


class _Handler(BaseHTTPRequestHandler):
    server: ViewerServer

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
        elif not url.path.startswith("/api/"):
            self._serve_static(url.path)
        else:
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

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
        if urlparse(self.path).path != "/api/control":
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
            self._send_json({"error": "Content-Type must be application/json"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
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
