"""Dashboard evolution-search run, resume, and HTTP route tests."""

import json
import stat
import sys
import threading

import pytest
from dashboard_helpers import _make_project, _request, _wait, _write_es_run, _write_run

from evolutionary_neural_networks.dashboard import options as opts
from evolutionary_neural_networks.dashboard.experiments import Experiments
from evolutionary_neural_networks.dashboard.runs import Runs
from evolutionary_neural_networks.dashboard.server import DashboardServer


@pytest.fixture
def project(tmp_path):
    return _make_project(tmp_path)


FAKE_ES = """#!__PYTHON__
import json, os, pathlib, signal, sys, time
args = sys.argv[3:]  # after "-m evolutionary_neural_networks.es"
BOOL = {
    "--grow-crop-vision", "--grow-hormones-phasic", "--grow-stdp", "--grow-no-lifetime-rigl",
    "--grow-retina", "--grow-predictive", "--allow-carry", "--asym-cue-polarity",
}
opt = {}
i = 0
while i < len(args):
    a = args[i]
    if a in BOOL:
        opt[a] = True
        i += 1
    elif a.startswith("--out="):
        opt["--out"] = a.split("=", 1)[1]
        i += 1
    else:
        opt[a] = args[i + 1]
        i += 2
d = pathlib.Path(opt["--out"])
d.mkdir(parents=True, exist_ok=True)
print("args", args, "mem", os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION"), flush=True)
def num(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        pass
    try:
        return float(v)
    except (TypeError, ValueError):
        return v
cfg_args = {k.lstrip("-").replace("-", "_"): (v if isinstance(v, bool) else num(v)) for k, v in opt.items()}
(d / "config.json").write_text(json.dumps({"args": cfg_args, "source": {}, "config": {}}))
def genome_gen():
    try:
        return int(json.loads(pathlib.Path(opt["--genomes"]).read_text())["generation"])
    except Exception:
        return -1
start = genome_gen() + 1 if "--genomes" in opt else 0
gens = int(opt.get("--generations", "2"))
last = start - 1
def save_genomes():
    body = json.dumps({"generation": last})
    (d / "genomes.npz").write_text(body)
    (d / "genomes-best.npz").write_text(body)
def stop(*_):
    save_genomes()
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
count = gens if "--genomes" in opt else min(gens, 2)
log = open(d / "log.jsonl", "a", buffering=1)
for g in range(start, start + count):
    last = g
    row = {
        "generation": g, "fitness_max": float(g), "fitness_mean": float(g) / 2,
        "sec": float(g - start + 1), "skill_top": 0.1 * g,
    }
    log.write(json.dumps(row) + "\\n")
    log.flush()
save_genomes()
if "--genomes" in opt:
    sys.exit(0)
time.sleep(60)
"""


def _fake_es(project):
    fake = project / "fake-es"
    fake.write_text(FAKE_ES.replace("__PYTHON__", sys.executable))
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    return fake


def test_evolution_search_runs(project) -> None:
    import subprocess

    runs = Runs(project / "runs", project)
    gen = [{"generation": g, "fitness_max": float(g), "sec": 5.0 * (g + 1)} for g in range(3)]
    gen[2] |= {"skill_top": 0.5, "food_top": 10.0}
    # Continued for 2 more generations: "sec" starts again.
    more = [{"generation": 3, "fitness_max": 3.0, "sec": 4.0}, {"generation": 4, "fitness_max": 4.0, "sec": 8.0}]
    _write_es_run(project, "es-done", 2, gen + more)
    _write_es_run(project, "es-cut", 10, gen)
    _write_run(project, "trainer", [{"event": "start", "step": 0, "end": 10}, {"step": 10}])

    by_name = {r["name"]: r for r in runs.list()}
    assert by_name["trainer"]["kind"] == "train"
    done, cut = by_name["es-done"], by_name["es-cut"]
    assert (done["kind"], done["status"], done["step"], done["end"]) == ("es", "finished", 5, 5)
    assert (cut["status"], cut["step"], cut["end"], cut["skill"]) == ("stopped", 3, 10, 0.5)
    assert done["brain_types"] == ["growing"] and done["experiment"] == "scout-pred-v1"
    assert [r["step"] for r in runs.metrics("es-done")] == [1, 2, 3, 4, 5]
    assert [r["step"] for r in runs.metrics("es-done", since=3)] == [4, 5]
    assert runs.bench("es-cut") == [{**gen[2], "step": 3, "launch": 0}]
    (project / "runs" / "es-cut" / "es.log").write_text("gen 3\n")
    assert runs.log("es-cut") == "gen 3"
    with pytest.raises(ValueError, match="evolution search"):
        runs.stop("es-cut")
    with pytest.raises(ValueError, match="evolution search"):
        runs.resume("es-cut", 10)

    # A running search is found through the --out of a process whose command line names the module.
    cmd = [
        sys.executable,
        "-c",
        "import time; time.sleep(30)",
        "evolutionary_neural_networks.es",
        "--out",
        "runs/es-cut",
    ]
    proc = subprocess.Popen(cmd, cwd=project)
    try:
        assert _wait(lambda: runs.summary("es-cut")["status"] == "running")
        assert runs.summary("es-done")["status"] == "finished"
    finally:
        proc.kill()
        proc.wait()
    assert runs.summary("es-cut")["status"] == "stopped"


def test_es_detail_ablation_and_random_food(project) -> None:
    runs = Runs(project / "runs", project)
    d = _write_es_run(project, "es-abl", 2, [{"generation": 0, "fitness_max": 1.0, "sec": 1.0}])
    detail = runs.detail("es-abl")
    assert detail["ablation"] is None and detail["random_food"] is None

    (d / "ablate-social.json").write_text(
        json.dumps({"msg_zero_drop": 17.0, "msg_shuffled_drop": 10.4, "coop_best_gen": 500, "seeds": 32, "extra": 1})
    )
    (d / "es.log").write_text("recruit-v1 val random 50.0, forager 441.3\ngen 1 val random 42.5, forager 10.0\n")
    detail = runs.detail("es-abl")
    assert detail["ablation"] == {"msg_zero_drop": 17.0, "msg_shuffled_drop": 10.4, "coop_best_gen": 500, "seeds": 32}
    assert detail["random_food"] == 42.5  # the last occurrence in es.log

    (d / "ablate-social.json").write_text(json.dumps({"msg_zero_drop": 1.0, "n": 8}))
    assert runs.detail("es-abl")["ablation"]["seeds"] == 8
    (d / "ablate-social.json").write_text("{not json")
    assert runs.detail("es-abl")["ablation"] is None

    # Sibling log: runs/<name>.es.log beside the run folder, not only inside it.
    sib = _write_es_run(project, "es-sib", 2, [{"generation": 0, "fitness_max": 1.0, "sec": 1.0}])
    assert runs.detail("es-sib")["random_food"] is None
    (project / "runs" / "es-sib.es.log").write_text("gen 1 val random 50.0, forager 441.3\n")
    assert runs.detail("es-sib")["random_food"] == 50.0
    assert "val random 50.0" in runs.log("es-sib")
    # Inside wins when both files carry a val random line.
    (sib / "es.log").write_text("gen 1 val random 11.5\n")
    assert runs.detail("es-sib")["random_food"] == 11.5


def test_es_schema_and_clean(project) -> None:
    both = opts.schemas()
    assert set(both) == {"train", "es"}
    assert both["train"] == opts.schema()
    fields = {f["key"]: f for f in both["es"]}
    assert fields["generations"] == {
        "key": "generations",
        "flag": "--generations",
        "type": "int",
        "default": 200,
        "help": "",
        "choices": None,
        "group": "Run",
    }
    assert fields["brain"]["group"] == "World" and fields["bench_every"]["group"] == "Benchmark"
    assert fields["group_mode"]["choices"] == ["clonal", "mixed"]
    assert fields["mem_fraction"]["flag"] is None and fields["mem_fraction"]["group"] == "Run"
    assert "out" not in fields and "help" not in fields and "genomes" in fields
    clean = opts.ES.clean(
        {"generations": "3", "population": 4, "elites": 2, "grow_crop_vision": True, "mem_fraction": 0.2}, project
    )
    assert clean == {"generations": 3, "population": 4, "elites": 2, "grow_crop_vision": True, "mem_fraction": 0.2}
    assert opts.ES.to_argv(clean) == ["--generations", "3", "--population", "4", "--elites", "2", "--grow-crop-vision"]
    for bad in (
        {"nope": 1},
        {"generations": 0},
        {"elites": 0},
        {"group_mode": "solo"},
        {"genomes": "runs/nope.npz"},
        {"benchmark": "recruit-1"},
    ):
        with pytest.raises(ValueError):
            opts.ES.clean(bad, project)


def test_es_benchmark_choices(project, tmp_path) -> None:
    fields = {f["key"]: f for f in opts.schemas()["es"]}
    # food-v1 is a key of the BENCHMARKS dict in bench/arena.py; scout-pred-v1 joins it by a later assignment.
    assert "food-v1" in fields["benchmark"]["choices"]
    assert "scout-pred-v1" in fields["benchmark"]["choices"]
    maps = tmp_path / "maps"
    maps.mkdir()
    (maps / "x-v1.json").write_text("{}")
    assert "map:x-v1" in opts.bench_choices(maps)
    assert "map:x-v1" in opts.bench_choices(str(maps))
    # Clean accepts an arena benchmark and a map choice, and rejects an unknown benchmark.
    assert opts.ES.clean({"benchmark": "food-v1"}, project) == {"benchmark": "food-v1"}
    assert opts.ES.clean({"benchmark": "map:x-v1"}, project) == {"benchmark": "map:x-v1"}
    with pytest.raises(ValueError, match="benchmark"):
        opts.ES.clean({"benchmark": "recruit-1"}, project)


def _start_es_search(project):
    runs = Runs(project / "runs", project, python=str(_fake_es(project)))
    name = runs.start(
        "food-v1",
        {
            "generations": 10,
            "population": 4,
            "elites": 2,
            "bench_top": 2,
            "brain": "growing",
            "benchmark": "food-v1",
            "mem_fraction": 0.25,
        },
        kind="es",
    )
    assert _wait(lambda: runs.summary(name)["step"] == 2)
    s = runs.summary(name)
    assert (s["kind"], s["status"], s["step"], s["end"], s["launches"], s["from_dashboard"]) == (
        "es",
        "running",
        2,
        10,
        1,
        True,
    )
    assert s["brain_types"] == ["growing"] and s["experiment"] == "food-v1"
    assert "mem 0.25" in runs.log(name) and "--brain" in runs.log(name) and "--out" in runs.log(name)
    assert [r["step"] for r in runs.metrics(name)] == [1, 2]
    return runs, name


def _stop_es_search(runs, name) -> None:
    with pytest.raises(ValueError, match="still running"):
        runs.resume(name, 5)
    runs.stop(name)
    assert _wait(lambda: runs.summary(name)["status"] == "stopped")
    assert _wait(lambda: runs.detail(name)["run"]["exit_code"] == 0)
    with pytest.raises(ValueError, match="not running"):
        runs.stop(name)


def _continue_es_search(runs, name, project) -> None:
    # Only generations may change on continue: submitted population/brain are ignored, the rest is config.json's.
    kind = next(k for k in runs._kinds if k.name == "es")
    kind.resume(project / "runs" / name, {"options": {"generations": 2, "population": 999, "brain": "hebbian"}})
    assert _wait(lambda: runs.summary(name)["status"] == "finished")
    d = runs.detail(name)
    assert len(d["run"]["launches"]) == 2
    resumed = d["run"]["launches"][1]
    assert resumed["from_generation"] == 2
    assert resumed["options"] == {
        "benchmark": "food-v1",
        "brain": "growing",
        "population": 4,
        "elites": 2,
        "bench_top": 2,
        "generations": 2,
        "genomes": f"runs/{name}/genomes.npz",
        "mem_fraction": 0.25,
    }
    assert runs.summary(name)["step"] == 4 and runs.summary(name)["end"] == 4
    assert [r["generation"] for r in runs.metrics(name)] == [0, 1, 2, 3]


def _resume_es_by_steps(runs, name) -> None:
    # The trainer payload ({"steps": n} through Runs.resume) also continues a search, by that many generations.
    runs.resume(name, 1)
    assert _wait(lambda: runs.summary(name)["step"] == 5)
    assert runs.detail(name)["run"]["launches"][2]["options"]["generations"] == 1
    assert runs.detail(name)["run"]["launches"][2]["from_generation"] == 4
    for bad in (0, True, "x"):
        with pytest.raises(ValueError, match="generations"):
            runs.resume(name, bad)


def test_es_start_stop_resume(project) -> None:
    runs, name = _start_es_search(project)
    _stop_es_search(runs, name)
    _continue_es_search(runs, name, project)
    _resume_es_by_steps(runs, name)


def test_es_start_rejects_bad_options(project) -> None:
    runs = Runs(project / "runs", project, python=str(_fake_es(project)))
    for bad in (
        {"generations": 0},
        {"nope": 1},
        {"population": 2, "elites": 5, "generations": 1},
        {"population": 4, "elites": 2, "bench_top": 9, "generations": 1},
        {"bench_seeds": 0, "generations": 1},
        {"genomes": "runs/nope.npz", "generations": 1},
        {"genomes": "pyproject.toml", "snapshot": "pyproject.toml", "generations": 1},
    ):
        with pytest.raises(ValueError):
            runs.start("x", bad, kind="es")
    assert runs.list() == []


def test_es_http_stop_and_resume(project) -> None:
    runs = Runs(project / "runs", project, python=str(_fake_es(project)))
    name = runs.start("x", {"generations": 10, "population": 4, "elites": 2, "bench_top": 1}, kind="es")
    assert _wait(lambda: runs.summary(name)["step"] == 2)
    server = DashboardServer(("127.0.0.1", 0), project, runs, Experiments(project / "experiments"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        status, payload = _request(port, "/api/options")
        assert status == 200 and set(payload) == {"train", "es"}
        assert any(f["key"] == "steps" for f in payload["train"])  # the trainer fields, via the train entry
        assert _request(port, f"/api/runs/{name}/resume", {"steps": 1})[0] == 400
        assert _request(port, f"/api/runs/{name}/resume", {"generations": 1, "options": {"generations": 1}})[0] == 400
        assert _request(port, f"/api/runs/{name}/stop", {})[0] == 200
        assert _wait(lambda: _request(port, f"/api/runs/{name}")[1]["status"] == "stopped")
        # The exact frontend Continue body: {generations, options: {generations}}.
        assert _request(port, f"/api/runs/{name}/resume", {"generations": 1, "options": {"generations": 1}})[0] == 200
        assert _wait(lambda: _request(port, f"/api/runs/{name}")[1]["status"] == "finished")
        # The legacy {steps} body still works.
        assert _request(port, f"/api/runs/{name}/resume", {"steps": 1})[0] == 200
        assert _wait(lambda: _request(port, f"/api/runs/{name}")[1].get("step") == 4)
        assert _request(port, f"/api/runs/{name}/resume", {"steps": 0})[0] == 400
        assert _request(port, f"/api/runs/{name}/resume", {"generations": 0, "options": {"generations": 0}})[0] == 400
        # POST /api/runs/start honors kind="es" (the frontend sends experiment/name/kind/options).
        status, out = _request(
            port,
            "/api/runs/start",
            {
                "experiment": "http-es",
                "name": "http-es",
                "kind": "es",
                "options": {"generations": 10, "population": 4, "elites": 2, "bench_top": 1},
            },
        )
        assert status == 200
        es_name = out["run"]
        assert _wait(lambda: _request(port, f"/api/runs/{es_name}")[1].get("step") == 2)
        detail = _request(port, f"/api/runs/{es_name}")[1]
        assert detail["kind"] == "es" and detail["status"] == "running"
        assert _request(port, f"/api/runs/{es_name}/stop", {})[0] == 200
        assert _wait(lambda: _request(port, f"/api/runs/{es_name}")[1].get("status") == "stopped")
        assert _request(port, "/api/runs/start", {"kind": "bogus", "options": {}})[0] == 400
    finally:
        server.shutdown()
        server.server_close()
