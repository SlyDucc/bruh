"""The experiment dashboard: options, experiment files, run processes and the HTTP API, without JAX.

Runs use a stand-in for the trainer (a small script) that writes the trainer's start and stop rows and a
snapshot, and stops cleanly on SIGTERM.
"""

import json
import os
import pathlib
import re
import stat
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest

from evolutionary_neural_networks.dashboard import options as opts
from evolutionary_neural_networks.dashboard import server as server_module
from evolutionary_neural_networks.dashboard.experiments import Experiments
from evolutionary_neural_networks.dashboard.runs import Runs
from evolutionary_neural_networks.dashboard.server import DashboardServer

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


@pytest.fixture
def project(tmp_path):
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


def test_schema_comes_from_the_trainer() -> None:
    fields = {f["key"]: f for f in opts.schema()}
    assert fields["steps"]["type"] == "int" and fields["steps"]["group"] == "Run"
    assert fields["world"]["choices"] == ["food", "jaxlife"] and fields["world"]["group"] == "World"
    assert fields["bench_seeds"]["group"] == "Benchmark"
    assert "log_dir" not in fields and "mem_fraction" in fields


def test_clean_and_argv(project) -> None:
    clean = opts.clean({"steps": "2000", "food_amount": 16, "brains": "lstm", "mem_fraction": 0.2, "seed": ""}, project)
    assert clean == {"steps": 2000, "food_amount": 16.0, "brains": "lstm", "mem_fraction": 0.2}
    assert opts.to_argv(clean) == ["--steps", "2000", "--food-amount", "16.0", "--brains", "lstm"]
    for bad in ({"nope": 1}, {"world": "mars"}, {"steps": 1.5}, {"steps": 0}, {"mem_fraction": 2.0}):
        with pytest.raises(ValueError):
            opts.clean(bad, project)
    with pytest.raises(ValueError, match="load"):
        opts.clean({"load": "../../etc/passwd"}, project)


def test_experiments_save_rename_delete(project) -> None:
    ex = Experiments(project / "experiments")
    ex.save("lstm-a", "first", {"brains": "lstm"}, project)
    ex.save("lstm-b", "renamed", {"brains": "lstm", "steps": 10}, project, old_name="lstm-a")
    assert [e["name"] for e in ex.list()] == ["lstm-b"]
    assert ex.get("lstm-b")["options"] == {"brains": "lstm", "steps": 10}
    with pytest.raises(ValueError):
        ex.save("../x", "", {}, project)
    ex.delete("lstm-b")
    assert ex.list() == []


def test_run_start_stop_resume(project) -> None:
    runs = Runs(project / "runs", project, python=str(project / "fake-python"))
    name = runs.start("lstm-a", {"steps": 100, "brains": "lstm", "mem_fraction": 0.25})
    assert _wait(lambda: runs.summary(name)["step"] == 10)
    s = runs.summary(name)
    assert s["status"] == "running" and s["end"] == 100 and s["bench"]["skill_lstm"] == 0.1
    assert "mem 0.25" in runs.log(name) and "--brains" in runs.log(name)
    assert runs.metrics(name)[0]["count_lstm"] == 5.0 and runs.metrics(name, since=10) == []

    with pytest.raises(ValueError, match="still running"):
        runs.resume(name, 50)
    runs.stop(name)
    assert _wait(lambda: runs.summary(name)["status"] == "stopped")
    assert _wait(lambda: runs.detail(name)["run"]["exit_code"] == 0)

    runs.set_notes(name, "looks fine")
    runs.resume(name, 1)  # the stand-in stops on its own with --steps 1
    assert _wait(lambda: runs.summary(name)["status"] == "finished")
    d = runs.detail(name)
    assert d["notes"] == "looks fine" and len(d["run"]["launches"]) == 2
    assert d["run"]["launches"][1]["options"]["load"] == f"runs/{name}/snapshots/step00000010.pkl"
    assert [r["name"] for r in runs.list()] == [name]


def test_run_that_dies_is_failed(project) -> None:
    runs = Runs(project / "runs", project, python=str(project / "fake-python"))
    name = runs.start("x", {"steps": 100})
    assert _wait(lambda: runs.summary(name)["step"] == 10)
    os.kill(runs.detail(name)["run"]["pid"], 9)
    assert _wait(lambda: runs.summary(name)["status"] == "failed")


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


def test_http_api_and_guards(project) -> None:
    runs = Runs(project / "runs", project, python=str(project / "fake-python"))
    server = DashboardServer(("127.0.0.1", 0), project, runs, Experiments(project / "experiments"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        status, payload = _request(port, "/api/options")
        assert status == 200 and set(payload) == {"train", "es"}
        assert any(f["key"] == "steps" for f in payload["train"])
        assert any(f["key"] == "generations" for f in payload["es"])
        assert _request(port, "/api/runs", host="evil.example")[0] == 403
        assert _request(port, "/api/experiments/save", b"name=x", content_type="text/plain")[0] == 415
        exp = {"name": "e1", "description": "d", "options": {"steps": 1}}
        assert _request(port, "/api/experiments/save", exp, origin="http://evil.example")[0] == 403
        assert _request(port, "/api/experiments/save", exp)[0] == 200
        assert _request(port, "/api/experiments")[1][0]["name"] == "e1"
        assert _request(port, "/api/experiments/save", {**exp, "options": {"bad": 1}})[0] == 400
        status, out = _request(port, "/api/runs/start", {"experiment": "e1", "options": {"steps": 1}})
        assert status == 200
        assert _wait(lambda: _request(port, f"/api/runs/{out['run']}")[1]["status"] == "finished")
        # An explicit kind="train" start (and no kind, above) still launches the trainer.
        status, out = _request(
            port, "/api/runs/start", {"experiment": "e1", "name": "e1-train", "kind": "train", "options": {"steps": 1}}
        )
        assert status == 200
        assert _wait(lambda: _request(port, f"/api/runs/{out['run']}")[1].get("status") == "finished")
        assert _request(port, f"/api/runs/{out['run']}")[1]["kind"] == "train"
        assert _request(port, f"/api/runs/{out['run']}/bench")[1][0]["skill_lstm"] == 0.1
        assert _request(port, "/api/runs/..%2Fetc")[0] in (400, 404)
        assert _request(port, "/api/runs/nope/stop", {})[0] == 404
    finally:
        server.shutdown()
        server.server_close()


def test_page_is_served(project) -> None:
    page = server_module.STATIC_DIR / "index.html"
    assert "<title>Experiment Dashboard</title>" in page.read_text()


def test_dashboard_visual_tokens(project) -> None:
    static = server_module.STATIC_DIR
    tokens = (static / "css" / "tokens.css").read_text()
    dashboard = (static / "css" / "dashboard.css").read_text()
    page = (static / "index.html").read_text()
    # The two surfaces, the 8 series slots, and the 4 status colors exist in light and in both dark selectors.
    assert tokens.count("--surface: #ffffff") == 1
    assert tokens.count("--surface: #191919") == 2
    for i in range(8):
        assert tokens.count(f"--s{i}:") == 3, i
    for name in ("good", "warning", "serious", "critical"):
        assert tokens.count(f"--status-{name}:") == 3, name
    for name in (
        "--text-xs: 12px",
        "--text-sm: 13px",
        "--text-base: 15px",
        "--text-lg: 20px",
        "--text-xl: 32px",
        "--weight-regular: 400",
        "--weight-heading: 600",
        "--space-1: 4px",
        "--space-6: 32px",
        "--radius-control: 6px",
        "--radius-panel: 8px",
    ):
        assert name in tokens, name
    assert "@media (prefers-color-scheme: dark)" in tokens
    assert ':root:not([data-theme="light"])' in tokens
    assert ':root[data-theme="dark"]' in tokens
    # dashboard.css uses tokens only: no literal colors, no literal font sizes, no shadow decoration.
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b", dashboard)
    assert not re.search(r"font(?:-size)?:[^;]*\d+px", dashboard)
    assert "box-shadow" not in dashboard
    # The page loads tokens before the stylesheet, restores the saved theme before both, and has the toggle.
    assert page.index("css/tokens.css") < page.index("css/dashboard.css")
    assert page.index("localStorage.getItem") < page.index("css/tokens.css")
    assert "enn-dashboard-theme" in page
    assert 'id="themeToggle"' in page
    # The series helper wraps at the 8 slots, and the toggle module persists under the same storage key.
    assert "i % 8" in (static / "dom.js").read_text()
    theme = (static / "theme.js").read_text()
    assert "enn-dashboard-theme" in theme and "initThemeToggle" in theme
    # PR1 review fixes: 390px overflow, borderless sections, hierarchy, ink accent, status shapes, dense sidebar.
    assert "minmax(0, 1fr)" in dashboard
    assert "aside, main { min-width: 0; }" in dashboard
    assert "header { flex-wrap: wrap; }" in dashboard
    assert ".row > input { flex: 1 1 6rem; min-width: 0; }" in dashboard
    for block in (".card {", ".chart {"):
        body = dashboard.split(block, 1)[1].split("}", 1)[0]
        assert "border:" not in body and "border-radius" not in body, block
    assert ".card h3" in dashboard and "border-top: 1px solid var(--line)" in dashboard
    assert ".card:first-of-type h3 { border-top: 0; padding-top: 0; }" in dashboard
    assert "details.card" in dashboard
    assert ".card h3.run-title { font-size: var(--text-lg); }" in dashboard
    assert "run-title" in (static / "kinds" / "es.js").read_text()
    assert "run-title" in (static / "kinds" / "train.js").read_text()
    assert "header h1 { font-size: var(--text-sm); color: var(--muted);" in dashboard
    # --accent is neutral ink in every theme block, never the series-0 value.
    for sel in (":root {", ':root:not([data-theme="light"]) {', ':root[data-theme="dark"] {'):
        body = tokens.split(sel, 1)[1].split("}", 1)[0]
        accent = re.search(r"--accent: (#[0-9a-f]+)", body).group(1)  # type: ignore[union-attr]
        s0 = re.search(r"--s0: (#[0-9a-f]+)", body).group(1)  # type: ignore[union-attr]
        assert accent != s0, sel
    assert ".progress > div { height: 100%; background: var(--muted); }" in dashboard
    assert re.search(r"\.dot\.finished \{[^}]*background: transparent; border: 2px solid var\(--muted\)", dashboard)
    assert re.search(r"\.dot\.stopped \{[^}]*border-radius: 0", dashboard)
    assert "clip-path: polygon(50% 0, 100% 100%, 0 100%)" in dashboard
    assert ".badge.finished { color: var(--muted); }" in dashboard
    assert "--header-height: 48px" in tokens and "--header-height: 47px" not in tokens
    # Theme toggle is a 3-state cycle; the system state clears the saved key.
    assert "Theme: ${mode()}" in theme and "removeItem(KEY)" in theme
    assert 'system: "light", light: "dark", dark: "system"' in theme
    # Sidebar: short numeric score on the title line, brains in the tooltip, one-line sub.
    sidebar = (static / "sidebar.js").read_text()
    assert "item-score" in sidebar and "run-name" in sidebar
    assert "` · skill" not in sidebar
    assert "toFixed(2)" in (static / "kinds" / "es.js").read_text()
    assert "toFixed(2)" in (static / "kinds" / "train.js").read_text()
    assert "humanize(k)" in (static / "kinds" / "es.js").read_text()
    # The server serves the new stylesheet as CSS.
    runs = Runs(project / "runs", project, python=str(project / "fake-python"))
    server = DashboardServer(("127.0.0.1", 0), project, runs, Experiments(project / "experiments"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        status, content_type, body = _get_raw(port, "/css/tokens.css")
        assert (status, content_type) == (200, "text/css; charset=utf-8")
        assert b"--s7:" in body and b"--surface: #191919" in body
    finally:
        server.shutdown()
        server.server_close()


def test_failed_rename_keeps_the_experiment_and_names_are_not_overwritten(project) -> None:
    ex = Experiments(project / "experiments")
    ex.save("a", "", {"steps": 5}, project)
    ex.save("b", "", {"steps": 6}, project)
    with pytest.raises(ValueError):
        ex.save("c", "", {"steps": 0}, project, old_name="a")  # bad options: nothing changes
    with pytest.raises(ValueError, match="already exists"):
        ex.save("b", "", {"steps": 7}, project)  # a new experiment with a taken name
    with pytest.raises(ValueError, match="already exists"):
        ex.save("b", "", {"steps": 7}, project, old_name="a")  # a rename onto a taken name
    assert {e["name"]: e["options"]["steps"] for e in ex.list()} == {"a": 5, "b": 6}
    with pytest.raises(ValueError):
        opts.clean({"food_amount": float("inf")}, project)


def _write_run(project, name, rows, run=None):
    d = project / "runs" / name
    d.mkdir(parents=True)
    (d / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if run is not None:
        (d / "run.json").write_text(json.dumps(run))
    return d


def test_status_from_rows_exit_codes_and_processes(project) -> None:
    runs = Runs(project / "runs", project)
    now = time.time()
    start = {"event": "start", "step": 0, "end": 100, "time": now}
    _write_run(project, "done", [start, {"step": 100}, {"event": "stop", "step": 100, "interrupted": False}])
    _write_run(project, "crash", [start, {"step": 10}, {"event": "stop", "step": 10, "interrupted": False}])
    _write_run(project, "stopped", [start, {"step": 10}, {"event": "stop", "step": 10, "interrupted": True}])
    stop = {"event": "stop", "step": 10, "interrupted": True}
    _write_run(project, "bad-resume", [start, stop], {"launches": [{"time": now}], "pid": 1, "exit_code": 1})
    _write_run(project, "viewer", [{"event": "start", "step": 0, "seed": 1}])
    # A trainer started from the command line: found through the pid in its start row. This test process
    # stands in for it only if its command line names the trainer, which it does not, so it is not running.
    _write_run(project, "cli", [{**start, "pid": os.getpid()}])
    status = {r["name"]: r["status"] for r in runs.list()}
    assert status == {
        "done": "finished",
        "crash": "failed",
        "stopped": "stopped",
        "bad-resume": "failed",
        "viewer": "viewer",
        "cli": "failed",
    }


def test_trainer_alive_rejects_reused_pids(project) -> None:
    from evolutionary_neural_networks.dashboard.kinds.train import trainer_alive

    runs = Runs(project / "runs", project, python=str(project / "fake-python"))
    name = runs.start("x", {"steps": 100})
    assert _wait(lambda: runs.summary(name)["step"] == 10)  # its stop handler is set up
    pid = runs.detail(name)["run"]["pid"]
    assert trainer_alive(pid, time.time())
    assert not trainer_alive(pid, time.time() - 3600)  # the pid was recorded before this process started
    assert not trainer_alive(os.getpid(), time.time())  # not a trainer
    runs.stop(name)
    assert _wait(lambda: runs.summary(name)["status"] == "stopped")


def test_continued_runs_rewind_rows(project) -> None:
    runs = Runs(project / "runs", project)
    rows = [{"step": s} for s in (10, 20, 30)] + [{"event": "start", "step": 20, "end": 40}, {"step": 30}, {"step": 40}]
    _write_run(project, "r", rows)
    assert [r["step"] for r in runs.metrics("r")] == [10, 20, 30, 40]
    assert [r["step"] for r in runs.metrics("r", since=20)] == [30, 40]


def _write_es_run(project, name, generations, rows):
    d = project / "runs" / name
    d.mkdir(parents=True)
    args = {"brain": "growing", "benchmark": "scout-pred-v1", "generations": generations, "out": str(d)}
    (d / "config.json").write_text(json.dumps({"args": args, "source": {"fresh": "growing"}, "config": {}}))
    (d / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return d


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


def test_summary_tiles_review_fixes(project) -> None:
    # The JavaScript has no test runner here, so pin the review fixes as text checks on the sources.
    static = server_module.STATIC_DIR
    es = (static / "kinds" / "es.js").read_text()
    train = (static / "kinds" / "train.js").read_text()
    tiles = (static / "tiles.js").read_text()
    css = (static / "css" / "dashboard.css").read_text()
    # 1: the ablation reaches the ES social tile; an absent one is a quiet dash, never a claim.
    assert "d.ablation" in es and "ablation not loaded" in es and "ablation of gen" in es
    assert "no ablation yet" not in es and "no ablation yet" not in train
    # 2: trainer tiles apply to trainers, and no raw field names reach tile text.
    for label in ('"Agents alive"', '"Food per agent"', '"Speed"'):
        assert label in train, label
    assert (
        'label: "Training fitness"' not in train
        and 'label: "Network"' not in train
        and 'label: "Social effect"' not in train
    )
    assert "fitness_max" not in train
    assert "no network size in bench rows" not in es + train
    assert "no fitness_max in metric rows" not in train
    # 3: value/unit split, no wrapping values, compact step counts.
    assert "tile-unit" in tiles and ".tile-unit" in css
    assert "white-space: nowrap" in css and "text-overflow: ellipsis" in css
    # Long values (the social-effect drops) wrap in full instead of truncating at desktop width.
    assert "tile-long" in tiles and "valueText.length > 18" in tiles
    assert ".tile-value.tile-long" in css and "white-space: normal" in css and "text-overflow: clip" in css
    assert "fmtCompact" in es and "fmtCompact" in train and '"synapses"' in es
    # 4: the tile row aligns with the cards around it.
    assert "padding: 0 var(--space-4)" in css
    # 5: progress lives only in the tiles.
    assert "runProg" not in es and "runProg" not in train
    assert "generation ${fmtNum(d.step)}" not in es and "step ${fmtNum(d.step)}" not in train
    # 6: the random reference comes from the server detail, not a bench import in the server.
    assert "d.random_food" in es
    # 7: muted empty values, no injected fallback CSS, signed minus, 1.5px sparkline with a last-point dot.
    assert "\u2212" in es and "fmtSigned" in es and "fmtSigned" in train
    assert "tile-value empty" in tiles and ".tile-value.empty" in css
    assert "FALLBACK_CSS" not in tiles and "ensureTileStyle" not in tiles
    assert "lineWidth = 1.5" in tiles and ".arc(" in tiles


def test_dashboard_refuses_other_addresses(project) -> None:
    with pytest.raises(ValueError, match="localhost"):
        DashboardServer(("0.0.0.0", 0), project, Runs(project / "runs", project), Experiments(project / "e"))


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


def test_es_start_stop_resume(project) -> None:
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

    with pytest.raises(ValueError, match="still running"):
        runs.resume(name, 5)
    runs.stop(name)
    assert _wait(lambda: runs.summary(name)["status"] == "stopped")
    assert _wait(lambda: runs.detail(name)["run"]["exit_code"] == 0)
    with pytest.raises(ValueError, match="not running"):
        runs.stop(name)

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

    # The trainer payload ({"steps": n} through Runs.resume) also continues a search, by that many generations.
    runs.resume(name, 1)
    assert _wait(lambda: runs.summary(name)["step"] == 5)
    assert runs.detail(name)["run"]["launches"][2]["options"]["generations"] == 1
    assert runs.detail(name)["run"]["launches"][2]["from_generation"] == 4
    for bad in (0, True, "x"):
        with pytest.raises(ValueError, match="generations"):
            runs.resume(name, bad)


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


def test_map_benchmark_route_never_imports_jax_in_the_server_process(tmp_path) -> None:
    """POST /api/maps/{name}/benchmark writes in a child process, so the server process never imports
    JAX, bench.arena, bench.maps or NumPy. The check runs in a fresh interpreter (importing routes and
    calling the handler with a fake server), because this test session itself may already hold JAX."""
    pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")
    script = "\n".join(
        [
            "import json, pathlib, sys, types",
            "from evolutionary_neural_networks.dashboard import routes",
            "size = 32",
            "food = [[0.0] * size for _ in range(size)]",
            "food[3][3] = 32.0",
            "terrain = {'food': food, 'poison': [[0.0] * size for _ in range(size)],"
            " 'water': [[False] * size for _ in range(size)], 'patch_centers': [[4, 4]]}",
            "server = types.SimpleNamespace(project=pathlib.Path(sys.argv[1]))",
            "handler, params = routes.match('POST', ['api', 'maps', 'probe', 'benchmark'])",
            "result = handler(server, params, {}, {'terrain': terrain, 'base': 'food-v1', 'rules': {}})",
            "loaded = {name: name in sys.modules for name in"
            " ('jax', 'numpy', 'evolutionary_neural_networks.bench.arena', 'evolutionary_neural_networks.bench.maps')}",
            "print(json.dumps({'result': result, 'loaded': loaded}))",
        ]
    )
    src = str(pathlib.Path(server_module.__file__).resolve().parents[2])
    env = dict(os.environ)
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("JAX_PLATFORMS", "cpu")
    done = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=env,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    report = json.loads(done.stdout.strip().splitlines()[-1])
    assert report["result"] == {"benchmark": "map:probe-v1", "committed": False}
    assert report["loaded"] == {"jax": False, "numpy": False, "evolutionary_neural_networks.bench.arena": False,
                                "evolutionary_neural_networks.bench.maps": False}  # fmt: skip
    written = tmp_path / "src" / "evolutionary_neural_networks" / "bench" / "maps"
    assert (written / "probe-v1.npz").is_file() and (written / "probe-v1.json").is_file()
