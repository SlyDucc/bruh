"""HTTP server for the dashboard: transport, guards, and static files. Standard library only; it never imports JAX.

The endpoints are in routes.py. Any GET outside /api/ is a file of static/ (the page, its CSS and its JavaScript
modules).

The dashboard starts processes and has no login, so it serves only a loopback address (use an SSH tunnel
from another computer). It accepts only a Host header that names localhost (no DNS rebinding), and a POST
must be JSON (a browser then sends a CORS preflight, which this server never approves) and must not come
from another origin.
"""

from __future__ import annotations

import json
import pathlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from evolutionary_neural_networks.dashboard import routes
from evolutionary_neural_networks.dashboard.experiments import Experiments
from evolutionary_neural_networks.dashboard.replays import RawBody, ReplayJobs, Replays
from evolutionary_neural_networks.dashboard.runs import Runs

STATIC_DIR = pathlib.Path(__file__).resolve().parents[1] / "web"  # the one frontend folder (ADR 0009)
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
}
MAX_BODY = 64 * 1024
LOOPBACK = ("127.0.0.1", "localhost", "::1")


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        project: pathlib.Path,
        runs: Runs,
        experiments: Experiments,
        viewer=None,
        replays=None,
    ):
        if address[0] not in LOOPBACK:
            raise ValueError("the dashboard starts processes and has no login, so it serves only localhost")
        super().__init__(address, _Handler)
        self.project = project
        self.runs = runs
        self.experiments = experiments
        self.viewer = viewer  # ViewerProcess, or None (no world view)
        # replays= may carry either manager: ReplayJobs (section 5 recording) or Replays (section 6 branches).
        # Keep both attributes so both route sets work whichever one the caller passed.
        if isinstance(replays, ReplayJobs):
            self.replay_jobs = replays
            self.replays = Replays(runs.root, project)
        elif isinstance(replays, Replays):
            self.replays = replays
            self.replay_jobs = ReplayJobs(project, runs.root)
        elif replays is not None:  # a duck-typed stand-in: serve both route sets from it
            self.replay_jobs = replays
            self.replays = replays
        else:
            self.replay_jobs = ReplayJobs(project, runs.root)
            self.replays = Replays(runs.root, project)
        port = self.server_address[1]
        self.allowed_hosts = {f"{h}:{port}" for h in ("127.0.0.1", "localhost", "[::1]")}


class _Handler(BaseHTTPRequestHandler):
    server: DashboardServer

    def log_message(self, format, *args):  # noqa: A002 - signature from BaseHTTPRequestHandler
        pass

    def _send(
        self, status: int, body: bytes = b"", content_type: str = "application/json", filename: str | None = None
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _json(self, obj, status: int = HTTPStatus.OK) -> None:
        self._send(status, json.dumps(obj, separators=(",", ":"), allow_nan=False, default=str).encode())

    def _error(self, status: int, message: str) -> None:
        self._json({"error": message}, status)

    def _host_ok(self) -> bool:
        if self.headers.get("Host") in self.server.allowed_hosts:
            return True
        self._error(HTTPStatus.FORBIDDEN, "forbidden host")
        return False

    def _route(self) -> tuple[list[str], dict]:
        url = urlparse(self.path)
        parts = [unquote(p) for p in url.path.split("/") if p]
        return parts, parse_qs(url.query)

    def _static(self) -> None:
        """Serves a file of web/ (only .html, .css and .js files inside it)."""
        path = unquote(urlparse(self.path).path)
        if path in ("/", "/index.html"):
            path = "/index.html"
        try:
            root = STATIC_DIR.resolve()
            file = (root / path.lstrip("/")).resolve()
            content_type = CONTENT_TYPES.get(file.suffix)
            if content_type and file.is_relative_to(root) and file.is_file():
                self._send(HTTPStatus.OK, file.read_bytes(), content_type)
                return
        except (OSError, ValueError):
            pass
        self._error(HTTPStatus.NOT_FOUND, "not found")

    def _dispatch(self, method: str, body: dict | None) -> None:
        parts, query = self._route()
        found = routes.match(method, parts)
        if found is None:
            if method == "POST":
                raise KeyError("/".join(parts))
            self._error(HTTPStatus.NOT_FOUND, "not found")
            return
        handler, params = found
        result = handler(self.server, params, query, body)
        if isinstance(result, RawBody):
            self._send(HTTPStatus.OK, result.body, result.content_type, filename=result.filename)
        elif isinstance(result, tuple):  # (status, JSON object), for a job that starts with 202
            self._json(result[1], result[0])
        else:
            self._json(result)

    def _guarded(self, method: str, body: dict | None) -> None:
        try:
            self._dispatch(method, body)
        except KeyError:
            self._error(HTTPStatus.NOT_FOUND, "no such run or experiment")
        except ValueError as e:
            self._error(HTTPStatus.BAD_REQUEST, str(e))
        except OSError as e:
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(e).__name__}: {e}")

    def do_GET(self):  # noqa: N802 - name from BaseHTTPRequestHandler
        if not self._host_ok():
            return
        if not urlparse(self.path).path.startswith("/api/"):
            self._static()
            return
        self._guarded("GET", None)

    def do_POST(self):  # noqa: N802
        if not self._host_ok():
            return
        origin = self.headers.get("Origin")
        if origin and urlparse(origin).netloc != self.headers.get("Host"):
            self._error(HTTPStatus.FORBIDDEN, "forbidden origin")
            return
        if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
            self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send application/json")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = -1
        if not 0 <= length <= MAX_BODY:
            self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "body too large")
            return
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("send a JSON object")
            if not isinstance(body.get("options", {}), dict):
                raise ValueError("options must be an object")
        except ValueError as e:
            self._error(HTTPStatus.BAD_REQUEST, str(e))
            return
        except OSError as e:
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(e).__name__}: {e}")
            return
        self._guarded("POST", body)
