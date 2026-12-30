"""Exercise the same native habitat mix in fitting, evolution, selection and recorded lives."""

import json

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.environments import EnvironmentMix
from evolutionary_neural_networks.scenarios.evaluation.foraging import ForagingEvaluator, holdout_pairs
from evolutionary_neural_networks.scenarios.foraging import checkpoint, compare, evolve, train
from evolutionary_neural_networks.scenarios.foraging.benchmark import (
    Ecosystem,
    _join_examples,
    evaluate,
    validate_habitat,
)
from evolutionary_neural_networks.tensors import tree_leaves


@pytest.mark.parametrize("name", ["", " ", ",valleys", "groves,", "groves, ,ecosystem", "groves,unknown"])
def test_reject_invalid_habitats_instead_of_changing_the_seed_mapping(name):
    with pytest.raises(ValueError):
        validate_habitat(name)


def test_weighted_mix_uses_world_seed_independent_of_batch_order():
    agent = checkpoint.initialize(291)
    pairs = holdout_pairs(4)[::-1]
    names = ("groves", "valleys", "groves")
    mixed = Ecosystem(6, 2, 0.02, habitat="groves, valleys, groves", spawn="random")
    assert mixed.habitat == ",".join(names)
    state, seeds, _, _ = next(mixed.worlds(agent, pairs))
    for i, (seed, key) in enumerate(pairs):
        single = Ecosystem(6, 2, 0.02, habitat=names[seed % len(names)], spawn="random")
        alone, _, _, _ = next(single.worlds(agent, [(seed, key)]))
        assert seeds[i] == seed
        for batch, individual in zip(tree_leaves(state.cells), tree_leaves(alone.cells), strict=True):
            assert torch.equal(batch[i], individual[0])
        assert torch.equal(state.bodies.pos[i], alone.bodies.pos[0])


def test_mixed_report_keeps_examples_across_batches_and_counts_actual_worlds(tmp_path, monkeypatch):
    monkeypatch.setattr(ForagingEvaluator, "_batch_capacity", lambda self, brain: 2)
    agent = checkpoint.initialize(73)
    env = Ecosystem(7, 3, 0, habitat="ecosystem,groves,groves,washes,valleys,forest", spawn="random")
    order = [600, 601, 602, 607, 604, 603]
    pairs = [(seed, key) for seed, (_, key) in zip(order, holdout_pairs(len(order)), strict=True)]
    dest = tmp_path / "mixed"
    summary = evaluate(agent, env, pairs, 1.0, dest)
    with np.load(dest / "trace.npz") as trace:
        assert trace["seeds"].tolist() == [600, 601, 602, 604, 603]
        assert trace["habitats"].tolist() == ["ecosystem", "groves", "groves", "valleys", "washes"]
        assert len(trace["frames"]) == len(trace["actions"]) == 5
    groups = json.loads((dest / "by-habitat.json").read_text())
    assert groups["forest"] == {"worlds": 0, "scores": None}
    assert groups["groves"]["worlds"] == 3
    with np.load(dest / "scores.npz") as scores:
        assert scores["seeds"].tolist() == order
        assert summary["horizontal"] == scores["horizontal"].mean()
        assert groups["groves"]["scores"]["horizontal"] == scores["horizontal"][1:4].mean()


def test_early_termination_only_pads_dead_steps_in_mixed_examples():
    early = np.ones((2, 3, 2, 5), dtype=np.float32)
    longer = np.full((1, 7, 2, 5), 2.0, dtype=np.float32)
    combined = _join_examples([early, longer])
    np.testing.assert_array_equal(combined[:2, :3], early, strict=True)
    assert not combined[:2, 3:].any()
    np.testing.assert_array_equal(combined[2:], longer, strict=True)


@pytest.mark.parametrize("runner", [train, evolve])
def test_habitat_reaches_every_phase_and_the_recording(tmp_path, monkeypatch, runner):
    builds = []
    build = EnvironmentMix.build

    def record(mix, grid, chem, seed):
        assert grid.shape == (64, 16, 64)
        builds.append((seed, mix.names))
        return build(mix, grid, chem, seed)

    monkeypatch.setattr(EnvironmentMix, "build", record)
    dest = tmp_path / "result"
    flags = "--worlds 2 --eval-worlds 2 --holdout-worlds 2 --steps 5 --interval 2 --extra-food-density 0"
    args = ["--out", str(dest), "--habitat", "groves, valleys", "--spawn", "random", *flags.split()]
    args.extend("--grid 64 16 64 --season-steps 960".split())
    if runner is train:
        args.extend(["--stage", "2", "--batches", "1"])
    else:
        source = tmp_path / "source"
        checkpoint.save(source, checkpoint.initialize(91), 0)
        sizes = "--generations 1 --population 2 --rounds 1 --duration 4 --stride 2 --horizon 2 --samples 1"
        args.extend(["--start", str(source), "--eval-steps", "5", *sizes.split()])
    runner.main(args)
    assert {names for _, names in builds} == {("groves", "valleys")}
    assert any(seed < 10_000 for seed, _ in builds)
    assert {10_000, 10_001, 31_000, 31_001} <= {seed for seed, _ in builds}
    config = json.loads((dest / "manifest.json").read_text())["config"]
    with np.load(dest / "standard" / "foraging-replay.npz") as archive:
        assert archive["grid"].tolist() == config["arguments"]["grid"] == [64, 16, 64]
        assert archive["season_steps"].item() == config["arguments"]["season_steps"] == 960
        assert archive["habitat"].item() == config["arguments"]["habitat"] == "groves,valleys"
        assert archive["spawn"].item() == config["arguments"]["spawn"] == "random"
        assert archive["layout_sha256"].shape == (2, 32)
        assert archive["layout_sha256"].dtype == np.uint8
        assert not np.array_equal(*archive["layout_sha256"])


@pytest.mark.parametrize("side, capacity", [(32, 64), (64, 16), (96, 7), (128, 4)])
def test_larger_foraging_grids_use_fewer_worlds_per_batch(side, capacity):
    env = Ecosystem(10, 2, 0, grid=(side, 16, side), season_steps=960)
    assert env.config.season_ticks == 960 * env.config.physics_ticks
    assert ForagingEvaluator(None, env.config, env.steps)._batch_capacity(None) == capacity


@pytest.mark.parametrize("runner", [train, evolve, compare])
@pytest.mark.parametrize(
    "flags", ["--season-steps -1", "--season-steps 2147483648", "--grid 8 3 8", "--grid 65536 16 65536"]
)
def test_reject_bad_dimensions_and_calendar_before_starting(tmp_path, flags, runner):
    output = tmp_path / "new"
    with pytest.raises(SystemExit):
        runner.options(["--out", str(output), "--start", str(tmp_path), *flags.split()])
    assert not output.exists()
