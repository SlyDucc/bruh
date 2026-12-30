"""Every stage run is in the viewer list from its start, with its true state."""

import errno
import json
import os
import subprocess
import sys
from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock

import pytest

from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.scenarios.runner import result_writer, run_record
from evolutionary_neural_networks.viewer import runs, training
from evolutionary_neural_networks.viewer.replay import Replay
from evolutionary_neural_networks.viewer.training import TrainingViewer

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def writer(tmp_path, monkeypatch):
    monkeypatch.setenv("ENN_RUN_INDEX", str(tmp_path / "index.txt"))
    monkeypatch.setattr(result_writer, "capture_run_environment", lambda _: {})
    args = Namespace(out_dir=tmp_path / "far/away", no_write=False, grid=[8, 8, 8], seed=4, gens=10, seeds=2)
    return result_writer.FileResultWriter(args, "stage3")


def test_each_stage_script_is_known_to_the_viewer():
    scripts = {p.stem for p in (ROOT / "experiments/evolve").glob("*.py") if "run_cli(" in p.read_text()}
    assert scripts == set(runs.STAGES)


def test_run_index_is_in_this_checkout_by_default(monkeypatch):
    """A wrong checkout path turns the index off without an error."""
    monkeypatch.delenv("ENN_RUN_INDEX", raising=False)
    assert run_record._index() == ROOT / ".cache/run-index.txt"


def test_scratch_copy_marker_applies_only_to_its_tree(tmp_path, monkeypatch):
    monkeypatch.setenv("ENN_RUN_INDEX", os.devnull)
    for name in ("original", "backup"):
        folder = tmp_path / name / "one"
        folder.mkdir(parents=True)
        (folder / "summary.json").write_text('{"stage3_pass": true}')
    (tmp_path / "backup" / ".viewer-ignore").touch()
    assert list(runs.discover([tmp_path])) == [str(tmp_path / "original" / "one")]


def test_run_in_any_folder_is_listed_from_setup_to_summary(writer, tmp_path):
    folder = writer.directory
    writer.announce()
    item = runs.discover([tmp_path / "runs"])[str(folder)]
    assert item["stage"] == "stage3" and item["state"] == "running"
    assert item["checkpoint"] is None and item["generation"] is None
    assert (item["seed"], item["gens"], item["seeds"]) == (4, 10, 2)
    assert len(runs.discover([tmp_path])) == 1  # A run below a root and in the index is one run.
    writer._record.close()  # The system does this when the process ends.
    assert runs.discover([])[str(folder)]["state"] == "interrupted"
    writer.reserve()
    writer.write_summary({"stage3_pass": False}, matter_brain_config())
    assert runs.discover([])[str(folder)]["state"] == "finished"


def test_second_run_cannot_announce_in_a_used_folder(writer):
    writer.announce()
    with pytest.raises(FileExistsError, match="Another run"):
        result_writer.FileResultWriter(writer.args, "stage3").announce()
    writer._record.close()
    writer.announce()  # A run that ended before its first result leaves the folder free.
    writer.reserve()
    with pytest.raises(FileExistsError, match="history.jsonl"):
        result_writer.FileResultWriter(writer.args, "stage3").announce()


def test_record_lock_ends_with_its_process(tmp_path):
    code = (
        "import sys; from pathlib import Path; from evolutionary_neural_networks.scenarios.runner import run_record\n"
        "stream = run_record.announce(Path(sys.argv[1]), {}); print('ready', flush=True); sys.stdin.read()"
    )
    env = dict(os.environ, ENN_RUN_INDEX=os.devnull)
    child = subprocess.Popen(
        [sys.executable, "-c", code, str(tmp_path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env
    )
    try:
        assert child.stdout.readline() == b"ready\n"
        assert run_record.is_active(tmp_path) is True
    finally:
        child.kill()
        child.communicate()
    assert run_record.is_active(tmp_path) is False


def test_copy_from_another_computer_has_no_certain_state(writer, monkeypatch):
    writer.announce()
    writer._record.close()
    monkeypatch.setattr(run_record.platform, "node", lambda: "another")
    assert runs.discover([])[str(writer.directory)]["state"] == "in progress or interrupted"


def test_only_runs_of_this_viewer_are_owned(writer, tmp_path):
    writer.announce()
    manager = runs.Runs(tmp_path / "runs", tmp_path / "missing")
    assert "owned" not in manager.catalog()[str(writer.directory)]
    with pytest.raises(ValueError, match="No active viewer job"):
        manager.cancel(str(writer.directory))


def test_checkpoint_can_be_newer_than_the_history():
    root = ROOT / "tests/fixtures/runs"
    item = runs.discover([root])[str(root / "stage3-run1")]
    sim = Replay(dict(item, generation=0), item["checkpoint"], 0)
    assert item["checkpoint"] > 0 and sim.details["generation"] == item["checkpoint"]


def _follow(monkeypatch, load):
    """Follow a run with a mocked world, and return the viewer with the world that was shown before."""
    old = Mock(details={})
    old.status.return_value = {"paused": False, "max_tps": 7.0, "steps_per_tick": 3}
    viewer = TrainingViewer(Mock())
    viewer.sim = old
    monkeypatch.setattr(viewer.runs, "catalog", lambda: {"run": {"checkpoint": 5}})
    monkeypatch.setattr(training, "Replay", lambda *args: load(old, *args))
    answer = viewer.control({"action": "replay", "id": "run", "follow": True})
    return viewer, old, answer


def _pause(old):
    old.status.return_value = {**old.status.return_value, "paused": True}


def test_followed_world_keeps_the_playback(monkeypatch):
    new = Mock(details={})
    viewer, old, _ = _follow(monkeypatch, lambda *_: new)
    commands = [call.args[0] for call in new.control.call_args_list]
    assert commands == [{"action": "set", "max_tps": 7.0, "steps_per_tick": 3}, {"action": "resume"}]
    assert viewer.sim is new and viewer.revision == 1
    old.stop.assert_called_once()


def test_pause_during_a_followed_load_keeps_the_world(monkeypatch):
    new = Mock(details={})

    def load(old, *_):
        _pause(old)
        return new

    viewer, old, answer = _follow(monkeypatch, load)
    assert viewer.sim is old and viewer.revision == 0 and answer["paused"]
    old.stop.assert_not_called()
    new.start.assert_not_called()


def test_followed_world_takes_the_generation_of_the_loaded_file(monkeypatch):
    root = ROOT / "tests/fixtures/runs"
    item = runs.discover([root])[str(root / "stage3-run1")]
    stale = dict(item, checkpoint=0, generation=0)  # The last poll came before the file changed.
    viewer = TrainingViewer(Mock(details={}, status=lambda: {"paused": False, "max_tps": 7.0, "steps_per_tick": 3}))
    monkeypatch.setattr(viewer.runs, "catalog", lambda: {item["id"]: stale})
    viewer.control({"action": "replay", "id": item["id"], "follow": True, "generation": 0})
    try:
        saved = item["checkpoint"]
        assert saved > 0 and viewer.sim.details["generation"] == viewer.sim.details["checkpoint"] == saved
        assert viewer.sim.status()["seed"] == Replay(item, saved, 0).status()["seed"]
    finally:
        viewer.stop(timeout=30)


def test_damaged_record_hides_only_its_run(writer, tmp_path):
    writer.announce()
    broken = tmp_path / "runs/broken"
    broken.mkdir(parents=True)
    (broken / "run.json").write_text("{")
    assert list(runs.discover([tmp_path / "runs"])) == [str(writer.directory)]
    assert json.loads((writer.directory / "run.json").read_text())["arguments"]["grid"] == [8, 8, 8]


def test_damaged_record_keeps_a_run_with_results(writer, tmp_path):
    writer.announce()
    writer.reserve()
    writer.write_summary({"stage3_pass": False}, matter_brain_config())
    (writer.directory / "run.json").write_text("")
    with (tmp_path / "index.txt").open("ab") as stream:
        stream.write(b"/runs/\xff\n")
    item = runs.discover([])[str(writer.directory)]
    assert item["stage"] == "stage3" and item["state"] == "finished"


def test_run_of_a_wrapper_script_gets_its_stage_from_the_results(writer):
    writer.stage = "my_sweep"  # Old runs recorded the name of the script that started them.
    writer.announce()
    writer.reserve()
    writer.write_summary({"stage3_pass": False}, matter_brain_config())
    assert runs.discover([])[str(writer.directory)]["stage"] == "stage3"


def test_file_system_without_locks_does_not_stop_a_run(writer, monkeypatch):
    monkeypatch.setattr(run_record.fcntl, "flock", Mock(side_effect=OSError(errno.ENOLCK, "No locks available")))
    writer.announce()
    assert runs.discover([])[str(writer.directory)]["state"] == "in progress or interrupted"
