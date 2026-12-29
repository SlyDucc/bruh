"""Verify that only a paid advantage over the same child can earn a layer after training levels off."""

import json
from argparse import Namespace
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.brains.genome_io import load_archive, save_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.scenarios.evolution.layer_cost import layer_cost
from evolutionary_neural_networks.scenarios.evolution.layer_trial import LayerTrials
from evolutionary_neural_networks.scenarios.evolution.population import stage_start
from evolutionary_neural_networks.scenarios.runner.result_writer import FileResultWriter
from evolutionary_neural_networks.scenarios.runner.stage_runner import (
    CheckpointOutcome,
    RunOptions,
    StageSpec,
    run_stage,
    stage_context,
)

ARGS = RunOptions(
    pop=4,
    seed=5,
    gens=9,
    elites=1,
    mut_std=0.05,
    eval_every=2,
    layer_window=2,
    mut_add_layers=1,
    mut_del_layers=0,
    layer_cost=0.125,
    seeds=2,
)


def _setup(args):
    initial, cfg = stage_start(args, matter_brain_config(hidden_max=4, projection_width=8))
    return stage_context(args, GrowingBrain(cfg), cfg, initial, paired_race=object())


def _run(path, args=ARGS, *, gain=(0.5, 0.5), means=(1, 1, 3, 3, 3, 3, 3, 3, 3), qualified=True, select_deep=False):
    trials = {}
    evaluated = []

    def train(ctx, gen, genomes):
        assert genomes["layer_gate"].shape[-1] == ctx.brain_cfg.residual_layers
        if ctx.args.seed == args.seed:
            assert ctx.paired_race is not None
            raw = np.full(args.pop, float(means[gen]))
            raw[0] = raw[0] if qualified else 1
            raw[-1] += means[gen] - raw[0]
            row = {"fitness_mean": float(raw.mean()), "parent_fitness": raw}
            if select_deep and gen >= 8:
                return genomes["layer_count"].numpy(), row
            return np.linspace(1.0, 0.0, args.pop), row
        assert not ctx.args.finalists and not ctx.args.finalist_seeds and ctx.paired_race is None
        pair = trials.setdefault(ctx.args.seed, [])
        pair.append((gen, genomes))
        bonus = gain[len(trials) - 1] * (genomes["layer_count"].numpy() - 1)
        cost = 0 if args.selection == "memory" else layer_cost(args, genomes)
        return bonus - cost, {"fitness_mean": 1e6}

    def evaluate(ctx, gen, *_):
        evaluated.append(gen)
        return CheckpointOutcome({"eval_food": -gen}, (gen,), None, {"gen": gen})

    spec = StageSpec(
        name="stage1",
        setup=_setup,
        train_step=train,
        evaluate_best=evaluate,
        format_row=str,
        selection_modes=("generation", "memory"),
        build_summary=lambda *_: ({}, ""),
    )
    writer = FileResultWriter(Namespace(**asdict(args), out_dir=path, no_write=False), spec.name)
    assert run_stage(spec, args, writer) == 0
    rows = [json.loads(s) for s in (path / "history.jsonl").read_text().splitlines()]
    assert all("parent_fitness" not in row for row in rows)
    assert evaluated == sorted({-row["eval_food"] for row in rows if "eval_food" in row})
    return rows, trials, load_archive(path / "population.npz")


@pytest.mark.parametrize("selection", ["generation", "memory"])
@pytest.mark.parametrize(("gain", "accepted"), [((0.5, 0.5), True), ((0.5, 0.125), False), ((0, 0.5), False)])
def test_trial_matches_siblings_and_requires_two_net_wins(tmp_path, selection, gain, accepted):
    rows, trials, (population, cfg, state) = _run(tmp_path, replace(ARGS, selection=selection), gain=gain)
    assert [row["gen"] for row in rows if row["layer_ready"]] == [7]
    assert rows[7]["layer_threshold"] == 1.0
    assert all(row["layers_max"] == 1 and row["layer_trial"] is None for row in rows[:8])
    assert len(trials) == 2
    for pair in trials.values():
        assert [gen for gen, _ in pair] == [8, 8]
        shallow, deep = sorted((g for _, g in pair), key=lambda g: g["layer_count"].max())
        assert deep["layer_count"][0] == 1
        assert deep["layer_count"].sum() == 5 and shallow["layer_count"].sum() == 4
        for name in deep.keys() - {"layer_count", "layer_gate", "layer_w"}:
            assert torch.equal(shallow[name], deep[name])
        for name in ("layer_gate", "layer_w"):
            assert torch.equal(deep[name][:, 0], shallow[name][:, 0])
        assert deep["layer_gate"][:, 1].count_nonzero() == 1 and not shallow["layer_gate"][:, 1].any()
    final = rows[-1]
    assert final["layer_trial"] == ("accepted" if accepted else "rejected")
    assert final["layer_trial_gains"] == pytest.approx(np.array(gain) - ARGS.layer_cost)
    assert final["layers_max"] == cfg.residual_layers == 1 + int(accepted)
    assert population["layer_count"].sum() == 4 + int(accepted)
    assert final["layer_cost_mean"] == ARGS.layer_cost * int(accepted) / 4
    if selection == "memory":
        assert state["memory"]["count"][0] == ARGS.gens


@pytest.mark.parametrize("means", [[3] * 9, list(range(9)), [1, 1, 4, 4, 3, 3, 3, 3, 3]])
def test_keep_training_without_gains_then_a_plateau(tmp_path, means):
    rows, trials, _ = _run(tmp_path, means=means)
    assert not trials and all(row["layers_max"] == 1 for row in rows)


def test_qualified_population_cannot_give_a_below_threshold_parent_a_trial(tmp_path):
    rows, trials, _ = _run(tmp_path, qualified=False)
    assert rows[7]["layer_ready"]
    assert not trials and rows[-1]["layers_max"] == 1


@pytest.mark.parametrize("split", [5, 8])
def test_checkpoint_replays_the_same_trial_mid_block_and_on_the_boundary(tmp_path, split):
    _, _, (expected, cfg, state) = _run(tmp_path / "whole")
    _run(tmp_path / "part", replace(ARGS, gens=split))
    args = replace(ARGS, resume_population=tmp_path / "part" / "population.npz")
    rows, trials, (actual, resumed, saved) = _run(tmp_path / "rest", args)
    assert len(trials) == 2 and rows[-1]["layer_trial"] == "accepted"
    assert resumed == cfg and saved["depth_progress"] == state["depth_progress"]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_modified_checkpoint_cannot_unlock_depth_before_four_blocks(tmp_path):
    _, _, (genomes, cfg, state) = _run(tmp_path / "part", replace(ARGS, gens=8))
    assert state["depth_progress"]["eligible"] == [True] * ARGS.pop
    path = save_genome(tmp_path / "early.npz", genomes, cfg, {**state, "gen": 0})
    with pytest.raises(ValueError, match="more generations"):
        _run(tmp_path / "early", replace(ARGS, resume_population=path))


def test_widening_on_the_same_boundary_resets_progress_before_breeding():
    trials = LayerTrials(ARGS, None)
    for gen, mean in enumerate([1, 1, 3, 3, 3, 3, 3, 3]):
        row = {"fitness_mean": mean}
        trials.observe(row, [mean] * ARGS.pop, SimpleNamespace(will_widen=gen == 7))
    assert not row["layer_ready"] and row["layer_threshold"] is None
    assert trials.mutation.eligible is None
    assert trials.snapshot() == LayerTrials(ARGS, None).snapshot()


@pytest.mark.parametrize("selected", [False, True])
def test_only_a_layer_that_survives_selection_occupies_the_next_batch_and_resets_progress(tmp_path, selected):
    args = replace(ARGS, gens=10)
    rows, trials, (_, cfg, _) = _run(tmp_path, args, means=[1, 1] + [3] * 8, select_deep=selected)
    assert len(trials) == 2 and rows[8]["layer_trial"] == "accepted"
    assert rows[8]["layer_trial_selected"] == selected
    assert cfg.residual_layers == rows[9]["layers_max"] == 1 + int(selected)
    assert rows[9]["layer_ready"] == (not selected)
