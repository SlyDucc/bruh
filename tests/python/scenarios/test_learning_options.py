"""Run the stages with the opt-in brain options and reload what they save."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from evolutionary_neural_networks.matter.agents.body import BodyConfig

from evolutionary_neural_networks.brains.genome_io import load_archive, load_genome, save_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.scenarios.mutation_probe import PROBE_AGENTS, PROBE_STEPS, record_probe

FLAGS = ["--inherit-decay", "--input-rules", "--mutation-effect", "0.1"]


def _stage(name):
    path = Path(__file__).parents[3] / "experiments" / "evolve" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"options_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_probe_holds_sensed_steps_and_meals():
    probe = record_probe(compile_catalog(), BodyConfig())
    assert probe.spatial.shape[:2] == (PROBE_AGENTS, PROBE_STEPS)
    assert np.isfinite(probe.spatial).all() and np.ptp(probe.spatial, axis=1).any()
    assert set(np.unique(probe.reward_delta)) == {-20.0, 0.0, 20.0}


@pytest.mark.parametrize("stage", ["stage1", "stage2"])
def test_options_are_off_by_default(stage):
    args = _stage(stage).parse_args(["--smoke"])
    assert (args.inherit_decay, args.input_rules, args.mutation_effect) == (False, False, 0.0)
    with pytest.raises(SystemExit):
        _stage(stage).parse_args(["--smoke", "--mutation-effect", "-1"])


@pytest.mark.parametrize("stage", ["stage1", "stage2"])
def test_stage_adds_options_to_an_older_genome(stage, tmp_path):
    config = matter_brain_config(hidden_max=8)
    old = tmp_path / "old.npz"
    save_genome(old, GrowingBrain(config).init(np.array([0, 1], np.uint32), None, None), config)
    out = tmp_path / "run"
    assert _stage(stage).main(["--smoke", *FLAGS, "--init-genome", str(old), "--out-dir", str(out)]) == 0
    genome, saved, _ = load_genome(out / "best_genome.npz")
    assert saved.inherit_decay and saved.input_rules and saved.hidden_max == 8
    assert genome["rule_offset"].shape == (5, 5, 8 + saved.n_outputs)
    genomes, _, state = load_archive(out / "population.npz")
    assert np.any(genomes["rule_offset"]) and state["arguments"]["mutation_effect"] == 0.1
