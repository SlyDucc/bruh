"""Shared project builder and HTTP helpers for the dashboard test modules."""

import json
import stat
import sys
import time
import urllib.error
import urllib.request

FAKE_TRAINER = """#!{python}
import json, os, pathlib, signal, sys, time
args = sys.argv[3:]  # after "-m evolutionary_neural_networks.train"
opt = dict(zip(args[::2], args[1::2]))
d = pathlib.Path(opt["--log-dir"])
(d / "snapshots").mkdir(parents=True, exist_ok=True)
start = 10 if "--load" in opt else 0
end = start + int(opt.get("--steps", "100"))
log = open(d / "metrics.jsonl", "a", buffering=1)
log.write(json.dumps({{"event": "start", "step": start, "end": end}}) + "\\n")
print("args", args, "mem", os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION"), flush=True)
def stop(*_):
    log.write(json.dumps({{"event": "stop", "step": start + 10, "interrupted": True}}) + "\\n")
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
log.write(json.dumps({{"step": start + 10, "count_lstm": 5.0, "time": time.time()}}) + "\\n")
(d / "snapshots" / f"step{{start + 10:08d}}.pkl").write_bytes(b"x")
(d / "bench.jsonl").open("a").write(json.dumps({{"step": start + 10, "skill_lstm": 0.1}}) + "\\n")
if opt.get("--steps") == "1":
    log.write(json.dumps({{"event": "stop", "step": start + 10, "interrupted": False}}) + "\\n")
    sys.exit(0)
time.sleep(60)
"""


def _make_project(tmp_path):
    (tmp_path / "pyproject.toml").write_text("")
    (tmp_path / "runs").mkdir()
    fake = tmp_path / "fake-python"
    fake.write_text(FAKE_TRAINER.format(python=sys.executable))
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    return tmp_path


def _wait(cond, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def _request(port, path, body=None, host=None, content_type="application/json", origin=None):
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data)
    if body is not None:
        req.add_header("Content-Type", content_type)
    if host:
        req.add_header("Host", host)
    if origin:
        req.add_header("Origin", origin)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"null")


def _get_raw(port, path):
    """GET without letting the client tidy the path: (status, content type, body)."""
    import http.client

    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", path, headers={"Host": f"127.0.0.1:{port}"})
        r = conn.getresponse()
        return r.status, r.getheader("Content-Type"), r.read()
    finally:
        conn.close()


def _write_run(project, name, rows, run=None):
    d = project / "runs" / name
    d.mkdir(parents=True)
    (d / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if run is not None:
        (d / "run.json").write_text(json.dumps(run))
    return d


def _write_es_run(project, name, generations, rows):
    d = project / "runs" / name
    d.mkdir(parents=True)
    args = {"brain": "growing", "benchmark": "scout-pred-v1", "generations": generations, "out": str(d)}
    (d / "config.json").write_text(json.dumps({"args": args, "source": {"fresh": "growing"}, "config": {}}))
    (d / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return d
