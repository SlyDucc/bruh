"""Dashboard replay job queue and HTTP route tests."""

import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.3")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")


from replay_helpers import _genome_file


def test_replay_job_passes_run_config_args(tmp_path, monkeypatch) -> None:
    """ReplayJobs.start passes the run config.json benchmark/group_mode/steps to the recorder child."""
    from evolutionary_neural_networks.dashboard import replays as replay_jobs

    run_dir = tmp_path / "es-run"
    run_dir.mkdir(parents=True)
    (run_dir / "genomes.npz").write_bytes(b"x")
    (run_dir / "config.json").write_text(
        json.dumps({"args": {"benchmark": "recruit-v1,food-v1", "group_mode": "mixed", "steps": 222}})
    )
    seen = {}

    class FakeProc:
        pid = 4242

        def __init__(self, argv, **kwargs):
            seen["argv"] = argv

        def wait(self):
            return 0

    monkeypatch.setattr(replay_jobs.subprocess, "Popen", FakeProc)
    jobs = replay_jobs.ReplayJobs(tmp_path, tmp_path, gpu_check=lambda: None)
    jobs.start("es-run", "genomes.npz", rank=0, seed=0)
    argv = seen["argv"]
    assert argv[argv.index("--benchmark") + 1] == "recruit-v1"
    assert argv[argv.index("--group-mode") + 1] == "mixed"
    assert argv[argv.index("--steps") + 1] == "222"


def test_replay_jobs_lazy_creation_is_thread_safe(tmp_path) -> None:
    """Concurrent first uses of the lazy ReplayJobs manager create exactly one instance."""
    from types import SimpleNamespace

    from evolutionary_neural_networks.dashboard.routes import _replays

    server = SimpleNamespace(project=tmp_path, runs=SimpleNamespace(root=tmp_path / "runs"))
    made = []
    threads = [threading.Thread(target=lambda: made.append(_replays(server))) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len({id(j) for j in made}) == 1


def test_gpu_free_memory_check() -> None:
    from evolutionary_neural_networks.dashboard.replays import check_gpu_free

    assert check_gpu_free(None) is None  # no GPU: the child runs on CPU
    ok = {"name": "x", "memory_used_mb": 100, "memory_total_mb": 12_000, "utilization": 0}
    assert check_gpu_free(ok) is ok
    busy = {"name": "x", "memory_used_mb": 11_500, "memory_total_mb": 12_000, "utilization": 90}
    with pytest.raises(ValueError, match="free GPU memory"):
        check_gpu_free(busy)


def _wait(cond, timeout=120.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.1)
    return False


def _replay_project(tmp_path):
    import stat

    from evolutionary_neural_networks.dashboard.replays import ReplayJobs

    (tmp_path / "pyproject.toml").write_text("")
    (tmp_path / "runs").mkdir()
    genome_path, _, _ = _genome_file(tmp_path, "lstm", run="es1")
    # Move the genome file under the fake project runs/ (the helper made it in tmp_path/es1).
    import shutil

    (tmp_path / "runs" / "es1").mkdir(parents=True)
    shutil.copy(genome_path, tmp_path / "runs" / "es1" / "genomes.npz")
    (tmp_path / "runs" / "es1" / "config.json").write_text(json.dumps({"args": {"benchmark": "food-v1"}}))
    (tmp_path / "runs" / "es1" / "log.jsonl").write_text('{"generation": 0, "sec": 1.0}\n')

    slow = tmp_path / "slow-python"
    slow.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(60)\n")
    slow.chmod(slow.stat().st_mode | stat.S_IEXEC)
    busy_jobs = ReplayJobs(tmp_path, tmp_path / "runs", python=str(slow), gpu_check=lambda: None)
    job = busy_jobs.start("es1", "genomes.npz", rank=0, seed=0)
    try:
        with pytest.raises(ValueError, match="already"):
            busy_jobs.start("es1", "genomes.npz", rank=0, seed=1)
        with pytest.raises(ValueError, match="genome file"):
            busy_jobs.start("es1", "nope.npz", rank=0, seed=0)
        with pytest.raises(KeyError):
            busy_jobs.start("no-run", "genomes.npz", rank=0, seed=0)
    finally:
        os.kill(job["pid"], 9)

    jobs = ReplayJobs(tmp_path, tmp_path / "runs", gpu_check=lambda: None)
    with pytest.raises(ValueError, match="rank"):
        jobs.start("es1", "genomes.npz", rank=True, seed=0)
    return jobs


def _http_request(port, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data)
    if body is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _check_replay_data_payload(body) -> None:
    payload = json.loads(body)
    assert payload["meta"] == {
        "steps": 5,
        "agents": 1,
        "map": [32, 32],
        "channels": 16,
        "hear_range": 0.0,
        "vision_range": 0,
        "scout_vision_range": 0,
        "scout_agent": None,
        "selected_agent": 0,
        "activity_agents": [0],
        "activity_included": True,
        "flags": {"FOOD_CUES": False, "FOOD_PATCHES": False, "PREDATORS": False},
        "rules": {"food_spawn_rate": 1, "food_decay": 0.0, "message_cost": 0.0},
        "patch_centers": [],
        "brain": None,
    }
    arrays = payload["arrays"]
    assert set(arrays) == {
        "positions",
        "energy",
        "alive",
        "actions",
        "sent",
        "heard",
        "food",
        "predators",
        "activity",
        "food_eaten",
        "age",
    }
    assert len(arrays["positions"]) == 5 and len(arrays["positions"][0][0]) == 2
    assert len(arrays["food"]) == 5 and len(arrays["food"][0]) == 1024
    assert arrays["alive"][0] == [True]
    assert arrays["positions"][0][0] == [round(v, 4) for v in arrays["positions"][0][0]]


def _check_replay_routes(port, tmp_path, jobs) -> None:
    status, body = _http_request(
        port, "/api/runs/es1/replays", {"genome": "genomes.npz", "rank": 0, "seed": 1, "steps": 5}
    )
    assert status == 202, body
    started = json.loads(body)
    assert started["id"] and started["name"] == "genomes-r0-s1.npz" and started["status"] in ("queued", "running")
    assert _wait(lambda: jobs.list("es1")["jobs"][-1]["status"] == "done"), jobs.list("es1")

    listing = json.loads(_http_request(port, "/api/runs/es1/replays")[1])
    assert [f["name"] for f in listing["files"]] == ["genomes-r0-s1.npz"]
    assert listing["jobs"][-1]["status"] == "done"

    status, body = _http_request(port, "/api/runs/es1/replays/genomes-r0-s1.npz")
    assert status == 200 and body[:2] == b"PK"  # the .npz zip bytes
    with np.load(tmp_path / "runs" / "es1" / "replays" / "genomes-r0-s1.npz") as z:
        assert z["positions"].shape == (5, 1, 2)

    status, body = _http_request(port, "/api/runs/es1/replays/genomes-r0-s1.npz/data")
    assert status == 200
    _check_replay_data_payload(body)
    assert _http_request(port, "/api/runs/es1/replays/nope.npz")[0] == 404
    assert _http_request(port, "/api/runs/es1/replays", {"genome": "nope.npz"})[0] == 400


def test_replay_jobs_one_at_a_time_and_http_routes(tmp_path) -> None:
    from evolutionary_neural_networks.dashboard.experiments import Experiments
    from evolutionary_neural_networks.dashboard.runs import Runs
    from evolutionary_neural_networks.dashboard.server import DashboardServer

    jobs = _replay_project(tmp_path)
    runs = Runs(tmp_path / "runs", tmp_path)
    server = DashboardServer(("127.0.0.1", 0), tmp_path, runs, Experiments(tmp_path / "experiments"), replays=jobs)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        _check_replay_routes(port, tmp_path, jobs)
    finally:
        server.shutdown()
        server.server_close()
