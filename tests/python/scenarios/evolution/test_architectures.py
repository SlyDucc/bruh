"""Check that a stage runs, saves, resumes, compares, and replays a population of each brain."""

import importlib.util
import json
from pathlib import Path

import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.genome_io import load_archive, load_genome, save_genome
from evolutionary_neural_networks.brains.io import ARCHITECTURES, matter_brain_config
from evolutionary_neural_networks.brains.registry import make_brain, make_mutator
from evolutionary_neural_networks.scenarios.runner import result_writer
from evolutionary_neural_networks.tensors import tree_leaves
from evolutionary_neural_networks.viewer import runs
from evolutionary_neural_networks.viewer.replay import Replay

ROOT = Path(__file__).resolve().parents[4]
STATE = {"commit": "a", "dirty": False, "devices": [{"kind": "cpu"}]}


def _script(path):
    spec = importlib.util.spec_from_file_location(f"arch_{Path(path).stem}", ROOT / "experiments" / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def stage3():
    return _script("evolve/stage3.py")


def _run(stage, folder, *flags):
    assert stage.main(["--smoke", "--out-dir", str(folder), *flags]) == 0
    return folder


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_mutation_keeps_the_checkpoint_layout_in_x64(architecture):
    default = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        config = matter_brain_config(architecture=architecture)
        parent = make_brain(config).init(rng.key(1), None, None)
        child = make_mutator(config)(rng.key(2), parent, 0.05)
        assert child.keys() == parent.keys()
        for name, field in parent.items():
            assert child[name].shape == field.shape
            assert child[name].dtype == field.dtype
    finally:
        torch.set_default_dtype(default)


def test_stage_run_can_resume_replay_and_change_no_brain(stage3, tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["stage3.py"])
    monkeypatch.setattr(result_writer, "capture_run_environment", lambda argv: STATE)
    first = _run(stage3, tmp_path / "runs/first", "--architecture", "gru_memory")
    genome, config, _ = load_genome(first / "best_genome.npz")
    assert config.architecture == "gru_memory" and genome["keep"] == 1.0

    item = runs.discover([tmp_path / "runs"])[str(first)]
    assert item["options"]["architecture"] == "gru_memory"
    assert item["brain"] == "gru_memory"
    # In-progress warm-started runs have no summary.json yet, so the brain comes from best_genome.npz.
    in_progress = tmp_path / "in_progress/run"
    in_progress.mkdir(parents=True)
    (in_progress / "best_genome.npz").write_bytes((first / "best_genome.npz").read_bytes())
    assert runs.discover([tmp_path / "in_progress"])[str(in_progress)]["brain"] == "gru_memory"
    sim = Replay(item, None, 0)
    sim.reset_state()
    sim.step_once()
    assert json.loads(sim.state()[1])["step"] == 1

    # A start file decides the brain, and no option can turn it into another one.
    start = ["--init-genome", str(first / "best_genome.npz")]
    kept = _run(stage3, tmp_path / "kept", *start)
    assert load_genome(kept / "best_genome.npz")[1] == config
    assert json.loads((kept / "summary.json").read_text())["manifest"]["config"]["arguments"]["architecture"] == (
        "gru_memory"
    )
    with pytest.raises(ValueError, match="gru_memory genome cannot start a run with a growing brain"):
        _run(stage3, tmp_path / "wrong", *start, "--architecture", "growing")
    population, saved, _ = load_archive(first / "population.npz")
    assert saved == config and (population["keep"] == 1.0).all()
    batch = _run(stage3, tmp_path / "batch", "--init-population", str(first / "population.npz"))
    assert load_genome(batch / "best_genome.npz")[1] == config
    with pytest.raises(ValueError, match="cannot start"):
        _run(stage3, tmp_path / "other", "--init-population", str(first / "population.npz"), "--architecture", "gru")

    compare = _script("analysis/compare_brains.py")
    row = compare.load_run(first, "best_eval_food_plastic")
    assert (
        row["brain"] == "gru_memory"
        and row["hidden"] == 16
        and row["genome"] == sum(leaf.numel() for leaf in tree_leaves(genome))
    )

    record = json.loads((first / "summary.json").read_text())
    for state in ({"commit": "a", "dirty": True}, {"commit": None, "dirty": None}):
        record["manifest"].update(state)
        (first / "summary.json").write_text(json.dumps(record))
        with pytest.raises(ValueError, match="committed code"):
            compare.load_run(first, "best_eval_food_plastic")


def test_comparison_treats_inherited_decay_as_another_brain(tmp_path):
    compare = _script("analysis/compare_brains.py")
    runs_ = []
    for on in (False, True):
        config, folder = matter_brain_config(inherit_decay=on), tmp_path / str(on)
        genome = make_brain(config).init(rng.key(0), None, None)
        save_genome(folder / "best_genome.npz", genome, config, {"stage": "stage2"})
        manifest = {**STATE, "config": {"arguments": {"inherit_decay": on, "pop": 8}}}
        summary = {"seed": 0, "food": 0.5, "elapsed_s": 1.0, "manifest": manifest}
        (folder / "summary.json").write_text(json.dumps(summary))
        runs_.append(compare.load_run(folder, "food"))
    assert [run["brain"] for run in runs_] == ["growing", "growing --inherit-decay"]
    compare.check_fair(runs_)
    summary["manifest"]["config"]["arguments"]["residual_layers"] = 0
    (folder / "summary.json").write_text(json.dumps(summary))
    shallow = compare.load_run(folder, "food")
    assert shallow["brain"] == "growing --inherit-decay --residual-layers 0"
    compare.check_fair([runs_[0], shallow])
    summary["manifest"]["config"]["brain"] = {"GROW_HIDDEN_LAYERS": 0}
    (folder / "summary.json").write_text(json.dumps(summary))
    assert compare.load_run(folder, "food")["brain"] == "growing --inherit-decay --hidden-layers 0"
    summary["manifest"]["config"]["arguments"].update(direct_readout=True, residual_layers=None)
    (folder / "summary.json").write_text(json.dumps(summary))
    direct = compare.load_run(folder, "food")
    assert direct["brain"] == "growing --inherit-decay --direct-readout"
    compare.check_fair([runs_[0], direct])


def test_comparison_refuses_unequal_runs():
    compare = _script("analysis/compare_brains.py")
    size = {"genome": 10, "connections": 5, "hidden": 2, "state": 7, "hours": 1.0}

    def run(brain, seed, score, pop=8):
        return {"folder": brain, "brain": brain, "seed": seed, "score": score, "settings": {"pop": pop}, **size}

    even = [run("gru", 1, 0.4), run("growing", 0, 0.1), run("gru", 0, 0.2), run("growing", 1, 0.3)]
    compare.check_fair(even)
    assert "| gru | 0.300 | 0: 0.200, 1: 0.400 | 10 | 5 | 2 | 7 | 1.00 |" in compare.table(even, "food")
    on_gpu = run("lstm", 0, 0.1)
    on_gpu["settings"]["device"] = ["gpu"]
    with pytest.raises(ValueError, match="differ in device"):
        compare.check_fair([*even, on_gpu])
    with pytest.raises(ValueError, match="differ in pop"):
        compare.check_fair([*even, run("lstm", 0, 0.1, pop=9)])
    for uneven in (even[:3], [*even, run("gru", 1, 0.5)]):
        with pytest.raises(ValueError, match="same seeds"):
            compare.check_fair(uneven)
