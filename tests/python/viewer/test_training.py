"""Check local training ownership, checkpoint discovery and world selection."""

import json
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.scenarios import stages
from evolutionary_neural_networks.scenarios.runner import result_writer
from evolutionary_neural_networks.viewer import matter, metrics, runs, training
from evolutionary_neural_networks.viewer.replay import Replay
from evolutionary_neural_networks.viewer.training import TrainingViewer


def test_training_requires_local_viewer():
    assert matter.parse_args([]).training is True
    assert matter.parse_args([]).start_paused is False
    assert matter.parse_args(["--no-training"]).training is False
    assert matter.parse_args(["--host", "0.0.0.0"]).training is False
    assert matter.parse_args(["--training"]).start_paused
    assert matter.parse_args(["--training", "--sandbox"]).sandbox
    with pytest.raises(SystemExit):
        matter.parse_args(["--training", "--host", "0.0.0.0"])


def test_training_viewer_offers_the_edit_methods_of_its_world():
    editor = Mock(spec=["inspect_cell", "info"])
    viewer = TrainingViewer(editor)
    assert viewer.inspect_cell is editor.inspect_cell
    viewer.sim = Mock(spec=["info"])  # A replayed world has no edit methods.
    assert not hasattr(viewer, "inspect_cell")
    assert not hasattr(TrainingViewer.__new__(TrainingViewer), "inspect_cell")


@pytest.mark.parametrize("stage", runs.STAGES)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_job_ownership_and_cli(monkeypatch, tmp_path, stage, device):
    process = Mock(returncode=None)
    process.poll.return_value = None
    launch = Mock(return_value=process)
    monkeypatch.setattr(runs.subprocess, "Popen", launch)
    manager = runs.Runs(tmp_path, tmp_path / "missing")
    cmd = dict(stage=stage, seed=12, gens=20, fluid=True, smoke=True, device=device)
    job = manager.launch(cmd)
    assert job["state"] == "running"
    argv = launch.call_args.args[0]
    assert Path(argv[2]).name == f"{stage}.py"
    assert "--fluid-flow" in argv and "--smoke" in argv
    assert argv[argv.index("--device") + 1] == device
    with pytest.raises(ValueError):
        manager.launch(cmd)
    with pytest.raises(ValueError):
        manager.cancel("../some-other-job")
    process.terminate.assert_not_called()
    manager.cancel(job["id"])
    process.terminate.assert_called_once()
    process.poll.return_value = -15
    assert manager.catalog()[job["id"]]["state"] == "stopped"


@pytest.mark.parametrize("stage", ["stage1", "stage2"])
def test_viewer_offers_the_growing_brain_default_and_passes_zero_hidden_layers(stage):
    choices = {option["id"]: option["hidden_layers"] for option in runs.choices()}
    assert choices[stage] == matter_brain_config().residual_layers == 1
    assert choices["stage3"] is None
    cmd = dict(stage=stage, seed=1, gens=2)
    assert "--hidden-layers" not in runs._command(cmd)[0]
    for count in (0, 2):
        argv, _ = runs._command(dict(cmd, hidden_layers=count))
        assert argv[argv.index("--hidden-layers") + 1] == str(count)


@pytest.mark.parametrize(
    "extra", [{"hidden_layers": v} for v in [-1, 1.5, True]] + [{"stage": "stage3"}, {"from_run": "saved"}]
)
def test_viewer_rejects_invalid_hidden_layer_overrides(extra):
    with pytest.raises(ValueError, match="hidden layers"):
        runs._command(dict(stage="stage2", seed=1, gens=2, hidden_layers=1) | extra)


def test_reject_user_paths_and_invalid_commands(tmp_path):
    viewer = TrainingViewer(None)
    viewer.runs = runs.Runs(tmp_path, tmp_path / "missing")
    with pytest.raises(ValueError):
        viewer.control({"action": "replay", "id": "../file"})
    for invalid in ({"stage": "../file"}, {"device": "other"}, {"seed": True}, {"gens": -1}, {"from_run": "../file"}):
        with pytest.raises(ValueError):
            viewer.control(dict(action="train", stage="stage2", seed=1, gens=10) | invalid)
    assert not list(tmp_path.iterdir())


def test_live_checkpoint_and_partial_history(tmp_path, monkeypatch):
    monkeypatch.setattr(result_writer, "capture_run_environment", lambda _: {})
    args = Namespace(out_dir=tmp_path, no_write=False, grid=[8, 8, 8], seed=4, gens=10, seeds=2, fluid_flow=True)
    writer = result_writer.FileResultWriter(args, "stage2")
    writer.reserve()
    config = matter_brain_config(residual_layers=0, projection_width=0)
    writer.save_checkpoint({"weights": np.ones(1)}, config, {"gen": 0})
    writer.append_row({"gen": 1, "fitness_best": 2.5})
    with writer.history.open("a") as stream:
        stream.write('{"gen":2')
    item = runs.discover([tmp_path])[str(tmp_path)]
    assert item["stage"] == "stage2" and item["fluid"]
    assert item["checkpoint"] == 0 and item["generation"] == 1 and item["fitness"] == 2.5
    assert item["options"]["grid"] == args.grid
    monkeypatch.setattr(result_writer, "save_genome", Mock(side_effect=InterruptedError))
    with pytest.raises(InterruptedError):
        writer.save_checkpoint({}, config, {"gen": 2})
    assert runs.discover([tmp_path])[str(tmp_path)] == item


def test_archive_layout_and_bounds():
    root = Path(__file__).resolve().parents[3] / "tests/fixtures/runs"
    catalog = runs.discover([root])
    assert {run["stage"] for run in catalog.values()} == set(runs.STAGES)
    item = catalog[str(root / "stage1-face-51acaae")]
    for gen, index in ((-1, 0), (0, 4), (60, 0)):
        with pytest.raises(ValueError):
            Replay(item, gen, index)
    sim = Replay(item, 3, 2)
    sim.reset_state()
    assert sim.status()["seed"] == 14
    assert sim.info()["num_agents"] == 8
    assert sim._world_cfg.fluid_flow
    assert json.loads(sim.state()[1])["step"] == 0
    sim.step_once()
    assert json.loads(sim.state()[1])["step"] == 1
    sim.limit = 2
    for _ in range(3):
        sim.step_once()
    assert json.loads(sim.state()[1])["step"] == 2 and sim.status()["paused"]
    viewer = TrainingViewer(sim)
    with pytest.raises(ValueError, match="boolean"):
        viewer.control(dict(action="unlimited", enabled="false"))
    viewer.control(dict(action="unlimited", enabled=True))
    viewer.control(dict(action="resume"))
    sim.step_once()
    assert sim.status()["step"] == 3 and not sim.status()["paused"]
    viewer.control(dict(action="unlimited", enabled=False))
    sim.step_once()
    assert sim.status()["step"] == 3 and sim.status()["paused"]


def test_info_during_replay_load(monkeypatch):
    old, new = Mock(details=None), Mock(details={"id": "run"})
    old.info.return_value = {"seed": 1}
    new.info.return_value = {"seed": 2}
    viewer = TrainingViewer(old)
    monkeypatch.setattr(viewer.runs, "catalog", lambda: {"run": {"checkpoint": 0}})
    cmd = {"action": "replay", "id": "run"}

    def build(item, generation, index):
        assert pool.submit(viewer.info).result(timeout=2) == {
            "seed": 1,
            "revision": 0,
            "training": True,
            "stages": runs.choices(),
            "replay": None,
        }
        with pytest.raises(ValueError, match="Another world is loading"):
            viewer.control(cmd)
        return new

    monkeypatch.setattr(training, "Replay", build)
    with ThreadPoolExecutor() as pool:
        viewer.control(cmd)
    assert new.unlimited is True
    info = viewer.info()
    assert (info["seed"], info["revision"], info["replay"]) == (2, 1, new.details)


def test_leave_replay_returns_to_the_first_world(monkeypatch):
    home = Mock()
    replays = [Mock(details={"id": "run"}), Mock(details={"id": "run"})]
    pending = iter(replays)
    viewer = TrainingViewer(home)
    monkeypatch.setattr(viewer.runs, "catalog", lambda: {"run": {"checkpoint": 0}})
    monkeypatch.setattr(training, "Replay", lambda *_: next(pending))
    for _ in replays:
        viewer.control({"action": "replay", "id": "run"})
    home.control.assert_called_once_with({"action": "pause"})
    home.stop.assert_not_called()
    replays[0].stop.assert_called_once()
    home.status.return_value = {"step": 3}
    assert viewer.control({"action": "leave_replay"}) == {"episode_steps": None, "step": 3}
    assert viewer.sim is home and viewer.revision == 3
    replays[1].stop.assert_called_once()
    viewer.control({"action": "leave_replay"})  # Without a replay there is nothing to leave.
    assert viewer.revision == 3
    viewer.stop()
    home.stop.assert_called_once()


def test_resume_plays_an_ended_episode_again():
    root = Path(__file__).resolve().parents[3] / "tests/fixtures/runs"
    item = runs.discover([root])[str(root / "stage1-face-51acaae")]
    sim = Replay(item, 0, 0)
    sim.limit = 0
    sim.control({"action": "resume"})
    assert sim._reset_seed is not None and not sim.status()["paused"]
    assert sim.status()["episode_steps"] == 0
    sim._reset_seed, sim.unlimited = None, True
    assert sim.status()["episode_steps"] is None
    sim.control({"action": "resume"})
    assert sim._reset_seed is None


def test_legacy_replay_defaults_before_adr_0022():
    root = Path(__file__).resolve().parents[3] / "tests/fixtures/runs"
    catalog = runs.discover([root])
    item = catalog[str(root / "comm-c1a-listener")]
    sim = Replay(dict(item, options={}, generation=None), 0, 0)
    assert sim.limit == 360
    item = catalog[str(root / "stage1-face-51acaae")]
    sim = Replay(dict(item, options={}, generation=None), 0, 0)
    assert sim.limit == 400 and sim.info()["num_agents"] == 8
    recorded = dict(item, options={"steps": 4000, "agents_per_world": 4})
    sim = Replay(recorded, 0, 0)
    assert sim.limit == 4000 and sim.info()["num_agents"] == 4


def test_comm_replay_runs_the_trial_transition():
    root = Path(__file__).resolve().parents[3] / "tests/fixtures/runs"
    item = runs.discover([root])[str(root / "comm-c1a-listener")]
    sim = Replay(item, item["checkpoint"], 1)
    sim.reset_state()
    sim.step_once()
    assert sim._trial is not None and json.loads(sim.state()[1])["step"] == 1
    (row,) = sim.history()
    assert row["step"] == 1 and row["alive_count"] == 2
    bodies = sim._carry[0].bodies
    for name in ("energy", "health"):
        assert row[f"{name}_mean"] == pytest.approx(float(getattr(bodies, name).mean()))
    assert sim._sps > 0
    sim.limit = 1
    sim.unlimited = True
    sim.step_once()
    assert sim.status()["step"] == 2


def test_comm_replay_pauses_at_the_last_choice(monkeypatch):
    build = stages.build_comm_cells

    def start_inside_empty_chamber(grid, chem, seed, side, food):
        cells, spawn, meta = build(grid, chem, seed, side, food)
        mask = meta["west_mask" if food else "east_mask"]
        x, z = np.argwhere(mask)[0]
        spawn[1] = (x, 1, z)
        return cells, spawn, meta

    monkeypatch.setattr(stages, "build_comm_cells", start_inside_empty_chamber)
    root = Path(__file__).resolve().parents[3] / "tests/fixtures/runs"
    item = runs.discover([root])[str(root / "comm-c1a-listener")]
    sim = Replay(dict(item, options={"steps": 5, "trials": 1}), 0, 0)
    sim.reset_state()
    sim.step_once()
    sim.step_once()
    assert sim.status()["step"] == sim.status()["episode_steps"] == 1
    assert sim._carry[0].bodies.energy[1] < sim.initial.bodies.energy[1]
    sim.unlimited = True
    sim.step_once()
    assert sim.status()["step"] == 2
    sim.unlimited = False
    sim.reset_state()
    assert sim.status()["episode_steps"] == 5


def test_job_matches_checkpoint_with_another_output_name(monkeypatch, tmp_path):
    process = Mock(returncode=None)
    process.poll.return_value = None
    monkeypatch.setattr(runs.subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(result_writer, "capture_run_environment", lambda _: {})
    manager = runs.Runs(tmp_path, tmp_path / "missing")
    job = manager.launch(dict(stage="stage2", seed=1, gens=4))
    folder = Path(job["id"]).parent / "renamed"
    args = Namespace(out_dir=folder, no_write=False, grid=[8, 8, 8], seed=1, gens=4, seeds=2, fluid_flow=False)
    writer = result_writer.FileResultWriter(args, "stage2")
    writer.reserve()
    writer.save_checkpoint(
        {"weights": np.ones(1)}, matter_brain_config(residual_layers=0, projection_width=0), {"gen": 0}
    )
    catalog = manager.catalog()
    assert list(catalog) == [str(folder)] and catalog[str(folder)]["state"] == "running"
    assert manager.cancel(str(folder))["state"] == "stopping"
    process.terminate.assert_called_once()


def test_metrics_follow_a_growing_history(tmp_path, monkeypatch):
    history = tmp_path / "history.jsonl"
    assert metrics.read_rows(tmp_path) == {"rows": [], "start": 0, "next": 0}
    history.write_text(
        '{"gen": 0, "fitness_best": 1.5, "food_mean": NaN, "note": "x", "ok": true, "holdout_food_plastic": null}\n'
        '3\n{"ge\n{"gen": 1'
    )
    first = metrics.read_rows(tmp_path)
    assert first["rows"] == [{"gen": 0, "fitness_best": 1.5}] and first["start"] == 0
    assert "holdout_food_plastic" not in first["rows"][0]
    assert metrics.read_rows(tmp_path, first["next"])["rows"] == []
    with history.open("a") as stream:
        stream.write(', "fitness_best": 2}\n')
    later = metrics.read_rows(tmp_path, first["next"])
    assert later["rows"] == [{"gen": 1, "fitness_best": 2}] and later["start"] == first["next"]
    assert later["next"] == history.stat().st_size
    history.write_text('{"gen": 0}\n')
    assert metrics.read_rows(tmp_path, later["next"]) == {"rows": [{"gen": 0}], "start": 0, "next": 11}
    monkeypatch.setattr(metrics, "MAX_BYTES", 5)
    assert metrics.read_rows(tmp_path) == {"rows": [], "start": 0, "next": 0}


def test_metrics_read_only_discovered_runs(tmp_path):
    run = tmp_path / "runs" / "one"
    run.mkdir(parents=True)
    (run / "summary.json").write_text('{"stage1_pass": null, "controls_measured": ["plastic"]}')
    (run / "history.jsonl").write_text('{"gen": 0, "food_mean": 3.0}\n')
    legacy = tmp_path / "runs" / "legacy"
    legacy.mkdir(parents=True)
    (legacy / "summary.json").write_text('{"stage1_pass": false}')
    (legacy / "history.jsonl").write_text('{"gen": 0, "food_mean": 2.0}\n')
    other = tmp_path / "other"
    other.mkdir()
    (other / "history.jsonl").write_text('{"gen": 0}\n')
    viewer = TrainingViewer(None)
    viewer.runs = runs.Runs(tmp_path / "runs", tmp_path / "missing")
    with pytest.raises(ValueError, match="No run"):
        viewer.control({"action": "metrics", "id": str(run)})
    discovered = {row["id"]: row for row in viewer.control({"action": "runs"})["runs"]}
    assert set(discovered) == {str(run), str(legacy)}
    assert discovered[str(run)]["stage"] == "stage1" and discovered[str(legacy)]["stage"] == "stage1"
    assert viewer.control({"action": "metrics", "id": str(run)})["rows"] == [{"gen": 0, "food_mean": 3.0}]
    for invalid in ({"id": str(other)}, {"id": None}, {"id": str(run), "offset": -1}, {"id": str(run), "offset": "0"}):
        with pytest.raises(ValueError):
            viewer.control({"action": "metrics"} | invalid)
