"""HTTP server for the dashboard. Standard library only; it never imports JAX.

    GET  /                                  the page
    GET  /api/options                       the trainer's options as form fields
    GET  /api/experiments                   saved experiments
    POST /api/experiments/save              {"name", "description", "options", "old_name"?}
    POST /api/experiments/delete            {"name"}
    GET  /api/runs                          run summaries, newest first
    GET  /api/gpu                           GPU memory and load (nvidia-smi), or null
    GET  /api/runs/<run>                    run details (launches, config, snapshots)
    GET  /api/runs/<run>/metrics?since=S    metrics rows with step > S
    GET  /api/runs/<run>/bench              food-v1 rows (the learning curve)
    GET  /api/runs/<run>/log?lines=N        the end of train.log
    POST /api/runs/start                    {"experiment"?, "options", "name"?}
    POST /api/runs/<run>/stop               {}
    POST /api/runs/<run>/resume             {"steps"}
    POST /api/runs/<run>/notes              {"notes"}
    GET  /api/viewer                        the world viewer: snapshot, port, alive, ready
    POST /api/viewer/start                  {"snapshot", "rank"?, "seed"?}: show this snapshot, or the arena of
                                            a genome file (.npz) (stops the previous viewer)
    POST /api/viewer/stop                   {}

The dashboard starts processes and has no login, so it serves only a loopback address (use an SSH tunnel
from another computer). It accepts only a Host header that names localhost (no DNS rebinding), and a POST
must be JSON (a browser then sends a CORS preflight, which this server never approves) and must not come
from another origin.
"""

from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from evolutionary_neural_networks.dashboard import options as opts
from evolutionary_neural_networks.dashboard.store import Experiments, Runs

STATIC_DIR = pathlib.Path(__file__).parent / "static"
MAX_BODY = 64 * 1024
LOOPBACK = ("127.0.0.1", "localhost", "::1")
GPU_FIELDS = "name,memory.used,memory.total,utilization.gpu"


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self, address: tuple[str, int], project: pathlib.Path, runs: Runs, experiments: Experiments, viewer=None
    ):
        if address[0] not in LOOPBACK:
            raise ValueError("the dashboard starts processes and has no login, so it serves only localhost")
        super().__init__(address, _Handler)
        self.project = project
        self.runs = runs
        self.experiments = experiments
        self.viewer = viewer  # ViewerProcess, or None (no world view)
        port = self.server_address[1]
        self.allowed_hosts = {f"{h}:{port}" for h in ("127.0.0.1", "localhost", "[::1]")}


def gpu_status() -> dict | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={GPU_FIELDS}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        name, used, total, util = (x.strip() for x in out.splitlines()[0].split(","))
        return {"name": name, "memory_used_mb": int(used), "memory_total_mb": int(total), "utilization": int(util)}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


class _Handler(BaseHTTPRequestHandler):
    server: DashboardServer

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

    def do_GET(self):  # noqa: N802 - name from BaseHTTPRequestHandler
        if not self._host_ok():
            return
        parts, query = self._route()
        s = self.server
        try:
            if not parts or parts == ["index.html"]:
                self._send(HTTPStatus.OK, (STATIC_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif parts == ["api", "options"]:
                self._json(opts.schema())
            elif parts == ["api", "experiments"]:
                self._json(s.experiments.list())
            elif parts == ["api", "runs"]:
                self._json(s.runs.list())
            elif parts == ["api", "gpu"]:
                self._json(gpu_status())
            elif parts == ["api", "viewer"]:
                self._json(s.viewer.status() if s.viewer else None)
            elif len(parts) == 3 and parts[:2] == ["api", "runs"]:
                self._json(s.runs.detail(parts[2]))
            elif len(parts) == 4 and parts[:2] == ["api", "runs"]:
                name, what = parts[2], parts[3]
                if what == "metrics":
                    self._json(s.runs.metrics(name, float(query.get("since", ["-1"])[0])))
                elif what == "bench":
                    self._json(s.runs.bench(name))
                elif what == "log":
                    lines = max(1, min(2000, int(query.get("lines", ["200"])[0])))
                    self._json({"log": s.runs.log(name, lines)})
                else:
                    self._error(HTTPStatus.NOT_FOUND, "not found")
            else:
                self._error(HTTPStatus.NOT_FOUND, "not found")
        except KeyError:
            self._error(HTTPStatus.NOT_FOUND, "no such run or experiment")
        except ValueError as e:
            self._error(HTTPStatus.BAD_REQUEST, str(e))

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
            self._json(self._post(*self._route(), body))
        except KeyError:
            self._error(HTTPStatus.NOT_FOUND, "no such run or experiment")
        except ValueError as e:
            self._error(HTTPStatus.BAD_REQUEST, str(e))
        except OSError as e:
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(e).__name__}: {e}")

    def _post(self, parts: list[str], query: dict, body: dict):
        s = self.server
        options = body.get("options", {})
        if not isinstance(options, dict):
            raise ValueError("options must be an object")
        if parts == ["api", "experiments", "save"]:
            return s.experiments.save(
                body.get("name"), body.get("description", ""), options, s.project, body.get("old_name")
            )
        if parts == ["api", "experiments", "delete"]:
            s.experiments.delete(body.get("name"))
            return {"ok": True}
        if parts[:2] == ["api", "viewer"] and s.viewer is None:
            raise ValueError("this dashboard has no world viewer")
        if parts == ["api", "viewer", "start"]:
            return s.viewer.start(body.get("snapshot"), body.get("rank"), body.get("seed"))
        if parts == ["api", "viewer", "stop"]:
            s.viewer.stop()
            return {"ok": True}
        if parts == ["api", "runs", "start"]:
            return {"run": s.runs.start(body.get("experiment"), options, body.get("name"))}
        if len(parts) == 4 and parts[:2] == ["api", "runs"]:
            name, action = parts[2], parts[3]
            if action == "stop":
                s.runs.stop(name)
            elif action == "resume":
                s.runs.resume(name, body.get("steps"))
            elif action == "notes":
                s.runs.set_notes(name, body.get("notes", ""))
            else:
                raise KeyError(action)
            return {"ok": True}
        raise KeyError("/".join(parts))
