"""Replay recording (bench/replay.record_episode) and the dashboard replay routes (ADR 0008 section 5).

The recorded episode must be the benchmark episode: its food total for the same genome and seed matches
Arena scoring. Recording tests run on CPU with tiny maps.
"""

import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.3")

import jax  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")

from evolutionary_neural_networks import snapshot  # noqa: E402
from evolutionary_neural_networks.bench.arena import Arena  # noqa: E402
from evolutionary_neural_networks.bench.replay import record_episode  # noqa: E402
from evolutionary_neural_networks.world.config import food_world_config  # noqa: E402


def _config():
    return food_world_config(num_agents=16, map_size=16)


def _genome_file(tmp_path, brain, benchmark="food-v1", copies=3, run="es-run"):
    """A genome file in tmp_path/<run>/genomes.npz whose rows are copies of one template genome."""
    import jax.numpy as jnp

    d = tmp_path / run
    d.mkdir(parents=True, exist_ok=True)
    arena = Arena(_config(), (brain,), steps=10, benchmark=benchmark)
    template = arena.template(jax.random.PRNGKey(0))
    params = template["params"][brain]
    stacked = jax.tree.map(lambda x: jnp.stack([x] * copies), params)
    rows = {"params": {brain: stacked}, "type": np.zeros(copies, np.int32)}
    agents = [{"slot": i, "type": brain, "food": 0.0} for i in range(copies)]
    path = snapshot.save_genomes(d / "genomes.npz", _config(), [brain], rows, agents, meta={"benchmark": benchmark})
    return path, template, params


def test_recorded_episode_matches_the_bench_score(tmp_path) -> None:
    """The LSTM template genome eats on seed 1; the recording's food total is the benchmark food."""
    path, template, params = _genome_file(tmp_path, "lstm")
    rec = record_episode(path, rank=0, seed=1, steps=150)
    assert rec.path == path.parent / "replays" / "genomes-r0-s1.npz" and rec.path.is_file()

    arena = Arena(_config(), ("lstm",), steps=150, benchmark="food-v1")
    res = arena.run([arena.genome("lstm", template, {"lstm": params})], seeds=[1], batch=1)
    assert res.food[0] > 0  # the comparison below is not both-zero
    np.testing.assert_allclose(rec.food_per_agent[0], res.food[0], rtol=1e-5)

    z = np.load(rec.path)
    assert z["positions"].shape == (150, 1, 2) and z["energy"].shape == (150, 1) and z["age"].shape == (150, 1)
    assert z["alive"].shape == (150, 1) and z["last_action"].shape == (150, 1, 11)
    assert z["sent_msgs"].shape == (150, 1, 16) and z["heard_msgs"].shape == (150, 1, 16)
    assert z["food_per_cell"].shape == (
        150,
        1024,
    )  # the 32x32 arena map and z["predator_positions"].shape == (150, 0, 2)
    assert z["brain_activity"].shape == (150, 1, rec.info["activity_width"])
    np.testing.assert_allclose(z["food_eaten"].sum(), res.food[0], rtol=1e-5)
    np.testing.assert_allclose(z["energy"][-1, 0], res.final_energy[0], rtol=1e-5)
    assert int(z["alive"].sum()) == int(res.steps_alive[0])
    info = json.loads(str(z["info"]))
    assert info["benchmark"] == "food-v1" and info["seed"] == 1 and info["map"] == [32, 32]


def test_recording_matches_run_config_benchmark_score(tmp_path) -> None:
    """Recording uses the run's config.json args (benchmark recruit-v1), not the genome file's meta
    benchmark (recruit-v1-ctrl, a solo arena): the recorded clonal 4-agent food equals Arena exactly."""
    import jax.numpy as jnp

    from evolutionary_neural_networks.dashboard.replays import ReplayJobs

    path, template, params = _genome_file(tmp_path, "growing", benchmark="recruit-v1", copies=2, run="es-recruit")
    # Rewrite the genome file with a misleading meta benchmark; shapes are the recruit-v1 shapes.
    stacked = jax.tree.map(lambda x: jnp.stack([x] * 2), params)
    rows = {"params": {"growing": stacked}, "type": np.zeros(2, np.int32)}
    agents = [{"slot": i, "type": "growing", "food": 0.0} for i in range(2)]
    snapshot.save_genomes(path, _config(), ["growing"], rows, agents, meta={"benchmark": "recruit-v1-ctrl"})
    (path.parent / "config.json").write_text(
        json.dumps(
            {
                "args": {
                    "benchmark": "recruit-v1",
                    "group_mode": "clonal",
                    "steps": 150,
                    "brain": "growing",
                    "grow_hidden_max": 64,
                }
            }
        )
    )

    arena = Arena(_config(), ("growing",), steps=150, benchmark="recruit-v1")
    genome = arena.genome("growing", template, {"growing": params})
    expected = arena.run_group([[genome] * arena.num_alive], seeds=[5], batch=1).food[0]
    assert expected.sum() > 0  # seed 5 eats in recruit-v1; the comparison is not both-zero

    rec = record_episode(path, rank=0, seed=5)
    assert rec.agents == 4 and rec.info["benchmark"] == "recruit-v1"
    np.testing.assert_allclose(rec.food_per_agent, expected, rtol=1e-5, atol=1e-4)

    z = np.load(rec.path)
    assert z["age"].shape == (150, 4)
    payload = ReplayJobs(tmp_path, tmp_path, gpu_check=lambda: None).data("es-recruit", rec.path.name)
    assert np.array(payload["arrays"]["age"]).shape == (150, 4)
    np.testing.assert_allclose(np.array(payload["arrays"]["age"]), z["age"], rtol=1e-5)


def test_recording_matches_real_run_config_bench_score(tmp_path) -> None:
    """Recording from the real es-grow-recruit-v1-dense-s1 config values equals the Arena bench food.

    The run's config.json scores genomes in recruit-v1, clonal groups of 4, 400 steps. The genome file's
    meta names the solo control arena (recruit-v1-ctrl), so the recording must take benchmark, group mode,
    and steps from the run config, as the dashboard replay child does. Seed 100001 (a val seed) is
    the seed found by probing the untrained template genome under this config (seeds 0-9, 100000, 100001:
    only seed 7 at 6.24 and seed 100001 at 515.36 group food eat on the bench), while seed 0 eats 0 too.
    Steps stay at the run's 400, because same-seed probes showed benchmark, steps, and group mode all pass
    through correctly; shortening the
    episode would weaken the bench contract this test guards.
    """
    import jax.numpy as jnp

    # The run's saved config is food_world_config(64, 64) with these values: the only keys where it
    # differs from that default (verified against the run's config.json when this test was written).
    real_config = {
        **food_world_config(num_agents=64, map_size=64),
        "AGENT_NUM_VIEW_AGENTS": 3,
        "DEATH_PENALTY": 8.0,
        "GROW_COST_NEURON": 0.002,
        "GROW_COST_SYNAPSE": 0.0002,
        "GROW_INIT_CONNS": 64,
        "GROW_SOCIAL": True,
        "HEAR_RANGE": 32.0,
        "MESSAGE_COST": 0.02,
        "SCOUT_VISION_RANGE": 4,
        "VISION_RANGE": 1,
    }
    real_args = {
        "benchmark": "recruit-v1",
        "group_mode": "clonal",
        "steps": 400,
        "brain": "growing",
        "bench_top": 8,
        "grow_hidden_max": 64,
        "grow_init_conns": 64,
        "grow_cost_synapse": 0.0002,
        "grow_cost_neuron": 0.002,
    }
    run_dir = tmp_path / "es-grow-recruit-v1-dense-s1"
    run_dir.mkdir(parents=True)
    arena = Arena(real_config, ("growing",), steps=400, benchmark="recruit-v1")
    template = arena.template(jax.random.PRNGKey(0))
    params = template["params"]["growing"]
    stacked = jax.tree.map(lambda x: jnp.stack([x] * 2), params)
    rows = {"params": {"growing": stacked}, "type": np.zeros(2, np.int32)}
    agents = [{"slot": i, "type": "growing", "food": 0.0} for i in range(2)]
    path = snapshot.save_genomes(
        run_dir / "genomes-best.npz", real_config, ["growing"], rows, agents, meta={"benchmark": "recruit-v1-ctrl"}
    )
    (run_dir / "config.json").write_text(json.dumps({"args": real_args}))

    genome = arena.genome("growing", template, {"growing": params})
    expected = arena.run_group([[genome] * arena.num_alive], seeds=[100001], batch=1).food[0]
    assert expected.sum() > 0  # the template genome eats on seed 100001 under the real config

    rec = record_episode(path, rank=0, seed=100001)
    assert rec.agents == 4 and rec.steps == 400 and rec.info["benchmark"] == "recruit-v1"
    np.testing.assert_allclose(rec.food_per_agent, expected, rtol=1e-5, atol=1e-4)
    assert rec.food_per_agent.sum() > 0


def test_predator_replay_matches_the_group_score(tmp_path) -> None:
    """A clonal predator episode (4 agents, 3 predators) scores per agent like Arena.run_group."""
    path, template, params = _genome_file(tmp_path, "growing", benchmark="pred-v1", copies=2)
    rec = record_episode(path, rank=1, seed=3, steps=10)
    assert rec.agents == 4 and rec.path.name == "genomes-r1-s3.npz"

    arena = Arena(_config(), ("growing",), steps=10, benchmark="pred-v1")
    genome = arena.genome("growing", template, {"growing": params})
    expected = arena.run_group([[genome] * 4], seeds=[3], batch=1).food[0]
    np.testing.assert_allclose(rec.food_per_agent, expected, rtol=1e-4, atol=1e-4)

    z = np.load(rec.path)
    assert z["predator_positions"].shape == (10, 3, 2)
    assert z["positions"].shape == (10, 4, 2) and z["alive"].shape == (10, 4)
    assert z["brain_activity"].shape[0] == 10 and z["brain_activity"].shape[2] > 0


def test_activity_selected_only_flag(tmp_path) -> None:
    """activity="selected" stores activity for the first slot with the requested rank only."""
    path, _, _ = _genome_file(tmp_path, "lstm")
    rec = record_episode(path, rank=2, seed=0, steps=5, activity="selected")
    assert rec.activity_selected_only is True and rec.info["activity_agents"] == [0]
    z = np.load(rec.path)
    assert z["brain_activity"].shape == (5, 1, rec.info["activity_width"])
    with pytest.raises(ValueError, match="activity"):
        record_episode(path, rank=0, seed=0, steps=5, activity="everything")
    with pytest.raises(ValueError, match="seed"):
        record_episode(path, rank=0, seed=-1, steps=5)


def test_growing_replay_data_contract(tmp_path) -> None:
    """/data meta carries the arena ranges, scout, selection, and a brain graph aligned to activity."""
    from evolutionary_neural_networks.dashboard.replays import ReplayJobs

    path, _, _ = _genome_file(tmp_path, "growing", benchmark="scout-pred-v1", copies=2, run="es-scout")
    rec = record_episode(path, rank=0, seed=0, steps=5)
    jobs = ReplayJobs(tmp_path, tmp_path, gpu_check=lambda: None)
    payload = jobs.data("es-scout", rec.path.name)
    meta, arrays = payload["meta"], payload["arrays"]
    assert meta["hear_range"] == 10.0 and meta["vision_range"] == 1 and meta["scout_vision_range"] == 4
    assert meta["scout_agent"] == 0
    assert meta["selected_agent"] == rec.info["selected_agent"]
    assert meta["activity_agents"] == rec.info["activity_agents"]
    assert meta["activity_included"] is True
    assert meta["brain"] is not None
    assert len(meta["brain"]["nodes"]) == len(arrays["activity"][-1][0])
    assert {n["group"] for n in meta["brain"]["nodes"]} == {"input", "hidden", "output"}
    assert {n["subgroup"] for n in meta["brain"]["nodes"] if n["group"] == "input"} >= {"vision", "energy"}
    assert all(n.get("label") for n in meta["brain"]["nodes"])
    node_ids = {n["id"] for n in meta["brain"]["nodes"]}
    assert meta["brain"]["synapses"]
    assert all(s["from"] in node_ids and s["to"] in node_ids for s in meta["brain"]["synapses"])
    assert np.array(arrays["food_eaten"]).shape == (5, rec.agents)


def test_replay_data_meta_editor_fields(tmp_path) -> None:
    """The /data meta carries the editor's flags, current rules, and patch centres."""
    from evolutionary_neural_networks.dashboard.replays import ReplayJobs

    path, _, _ = _genome_file(tmp_path, "lstm", run="es-meta")
    rec = record_episode(path, rank=0, seed=0, steps=3)
    jobs = ReplayJobs(tmp_path, tmp_path, gpu_check=lambda: None)
    meta = jobs.data("es-meta", rec.path.name)["meta"]
    assert meta["flags"] == {"FOOD_CUES": False, "FOOD_PATCHES": False, "PREDATORS": False}
    assert meta["rules"]["food_spawn_rate"] == 1 and meta["rules"]["food_decay"] == 0.0
    assert "cue_polarity" not in meta["rules"]  # no food cues in food-v1
    assert meta["patch_centers"] == []
    assert rec.info["flags"]["FOOD_CUES"] is False and rec.info["patch_centers"] == []


def test_replay_data_rules_from_recorded_config_recruit_style(tmp_path) -> None:
    """A recruit-v1-style recording whose info carries the recorded arena config (but no
    ready-made rules) serves those per-step rule values in /data meta.rules: recruit-v1
    spawns 4 per step with 0.025 decay and a 0.02 message cost. hear_range is captured when
    the world is built (bench.edits rejects it), so it must not appear as an editable rule.
    """
    from evolutionary_neural_networks.bench.replay import _arena_rules
    from evolutionary_neural_networks.dashboard.replays import ReplayJobs

    recruit_config = {
        "FOOD_SPAWN_PER_STEP": 4,
        "FOOD_DECAY": 0.025,
        "MESSAGE_COST": 0.02,
        "HEAR_RANGE": 32.0,
    }
    assert _arena_rules(recruit_config) == {
        "food_spawn_rate": 4,
        "food_decay": 0.025,
        "message_cost": 0.02,
    }
    run_dir = tmp_path / "es-recruit-style" / "replays"
    run_dir.mkdir(parents=True)
    info = {
        "steps": 2,
        "agents": 1,
        "map": [32, 32],
        "hear_range": 32.0,
        "config": recruit_config,
    }
    arrays = {
        "positions": np.zeros((2, 1, 2), np.float32),
        "energy": np.ones((2, 1), np.float32),
        "alive": np.ones((2, 1), bool),
        "last_action": np.zeros((2, 1, 11), np.float32),
        "sent_msgs": np.zeros((2, 1, 2), np.float32),
        "heard_msgs": np.zeros((2, 1, 2), np.float32),
        "food_per_cell": np.zeros((2, 1024), np.float32),
        "predator_positions": np.zeros((2, 0, 2), np.float32),
        "info": np.array(json.dumps(info)),
    }
    np.savez(run_dir / "genomes-r0-s0.npz", **arrays)
    meta = ReplayJobs(tmp_path, tmp_path, gpu_check=lambda: None).data("es-recruit-style", "genomes-r0-s0.npz")["meta"]
    assert meta["rules"] == {"food_spawn_rate": 4, "food_decay": 0.025, "message_cost": 0.02}
    assert "hear_range" not in meta["rules"]


def test_replay_data_truncated_file_raises_value_error(tmp_path) -> None:
    """A truncated array inside a valid zip is a ValueError (400), not StopIteration/RuntimeError."""
    import zipfile

    from evolutionary_neural_networks.dashboard.replays import ReplayJobs

    path, _, _ = _genome_file(tmp_path, "lstm", run="es-trunc")
    rec = record_episode(path, rank=0, seed=0, steps=3)
    dst = rec.path.parent / "truncated-r0-s0.npz"
    with zipfile.ZipFile(rec.path) as zin, zipfile.ZipFile(dst, "w") as zout:
        for name in zin.namelist():
            data = zin.read(name)
            if name == "positions.npy":
                data = data[:-4]
            zout.writestr(name, data)
    jobs = ReplayJobs(tmp_path, tmp_path, gpu_check=lambda: None)
    with pytest.raises(ValueError, match="truncated"):
        jobs.data("es-trunc", dst.name)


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


def test_replay_jobs_one_at_a_time_and_http_routes(tmp_path) -> None:
    import stat

    from evolutionary_neural_networks.dashboard.experiments import Experiments
    from evolutionary_neural_networks.dashboard.replays import ReplayJobs
    from evolutionary_neural_networks.dashboard.runs import Runs
    from evolutionary_neural_networks.dashboard.server import DashboardServer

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

    runs = Runs(tmp_path / "runs", tmp_path)
    server = DashboardServer(("127.0.0.1", 0), tmp_path, runs, Experiments(tmp_path / "experiments"), replays=jobs)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    def request(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data)
        if body is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    try:
        status, body = request("/api/runs/es1/replays", {"genome": "genomes.npz", "rank": 0, "seed": 1, "steps": 5})
        assert status == 202, body
        started = json.loads(body)
        assert started["id"] and started["name"] == "genomes-r0-s1.npz" and started["status"] in ("queued", "running")
        assert _wait(lambda: jobs.list("es1")["jobs"][-1]["status"] == "done"), jobs.list("es1")

        listing = json.loads(request("/api/runs/es1/replays")[1])
        assert [f["name"] for f in listing["files"]] == ["genomes-r0-s1.npz"]
        assert listing["jobs"][-1]["status"] == "done"

        status, body = request("/api/runs/es1/replays/genomes-r0-s1.npz")
        assert status == 200 and body[:2] == b"PK"  # the .npz zip bytes
        with np.load(tmp_path / "runs" / "es1" / "replays" / "genomes-r0-s1.npz") as z:
            assert z["positions"].shape == (5, 1, 2)

        status, body = request("/api/runs/es1/replays/genomes-r0-s1.npz/data")
        assert status == 200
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
        assert request("/api/runs/es1/replays/nope.npz")[0] == 404
        assert request("/api/runs/es1/replays", {"genome": "nope.npz"})[0] == 400
    finally:
        server.shutdown()
        server.server_close()
