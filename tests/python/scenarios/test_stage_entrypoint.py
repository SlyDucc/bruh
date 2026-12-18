"""Tests for the shared stage runner entry point and evolve specs."""

from __future__ import annotations

import argparse
import importlib.util
import json
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from evolutionary_neural_networks.brains.io import N_ACTIONS, matter_brain_config
from evolutionary_neural_networks.scenarios import result_writer
from evolutionary_neural_networks.scenarios.stage_cli import run_cli
from evolutionary_neural_networks.scenarios.stage_runner import (
    CheckpointOutcome,
    RunOptions,
    StageSpec,
)
from evolutionary_neural_networks.scenarios.stage_runner import run_stage as run_stage_options

ROOT = Path(__file__).resolve().parents[3]
STAGE_SCRIPTS = ("stage1", "stage2", "stage3", "stage4", "stage4_stepup", "comm")


def _load_script(name: str):
    path = ROOT / "experiments" / "evolve" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"test_entry_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _synthetic_spec():
    def parse_args(argv):
        parser = argparse.ArgumentParser()
        parser.add_argument("--out-dir", type=Path, required=True)
        parser.add_argument("--seed", type=int, default=1)
        parser.add_argument("--no-write", action="store_true")
        args = parser.parse_args(argv)
        args.gens, args.eval_every, args.elites, args.mut_std = 1, 1, 1, 0.0
        return args

    def setup(args):
        return SimpleNamespace(
            args=args,
            brain_cfg=matter_brain_config(),
            mutate=None,
            genomes={"node_mask": np.ones((1, 2)), "conn_mask": np.ones((1, 2, 3))},
            h_max=1,
        )

    return parse_args, StageSpec(
        setup=setup,
        train_step=lambda ctx, gen, genomes: (np.array([1.0]), {"seed": ctx.args.seed}),
        evaluate_best=lambda ctx, gen, best, genomes: CheckpointOutcome(
            {"eval": 1.0}, (1.0,), {"seed": ctx.args.seed}, {"seed": ctx.args.seed}
        ),
        format_row=lambda row: f"gen={row['gen']} seed={row['seed']}",
        build_summary=lambda ctx, result, started: (
            {"seed": ctx.args.seed, "best_gen": result.best_gen},
            f"summary seed={ctx.args.seed}",
        ),
        n_out=1,
    )


def test_run_stage_lifecycle_writes_outputs_and_guards_existing_dir(tmp_path, capsys, monkeypatch) -> None:
    monkeypatch.setattr(result_writer, "capture_run_environment", lambda argv: {"commit": "abc", "command": argv or []})
    parse, spec = _synthetic_spec()

    def run_stage(spec, argv):
        return run_cli(spec, parse(argv), argv)

    run_dir = tmp_path / "run1"
    assert run_stage(spec, ["--out-dir", str(run_dir), "--seed", "7"]) == 0
    out = capsys.readouterr().out
    assert "gen=0 seed=7" in out
    assert "summary seed=7" in out
    original = {p.name: p.read_bytes() for p in run_dir.iterdir()}
    assert original.keys() == {"history.jsonl", "best_genome.npz", "summary.json"}
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["seed"] == 7 and summary["best_gen"] == 0
    assert summary["manifest"]["commit"] == "abc"
    assert summary["manifest"]["config"]["arguments"]["seed"] == 7
    assert summary["manifest"]["config"]["brain"] == matter_brain_config().to_dict()

    with pytest.raises(FileExistsError, match="--out-dir"):
        run_stage(spec, ["--out-dir", str(run_dir), "--seed", "8"])
    assert {p.name: p.read_bytes() for p in run_dir.iterdir()} == original

    unused = tmp_path / "unused"
    assert run_stage(spec, ["--out-dir", str(unused), "--seed", "9", "--no-write"]) == 0
    assert not unused.exists()


@pytest.mark.parametrize("name", STAGE_SCRIPTS)
def test_evolve_scripts_expose_frozen_stage_spec_and_cli_defaults(name: str) -> None:
    module = _load_script(name)
    assert isinstance(module.STAGE, StageSpec)
    with pytest.raises(FrozenInstanceError):
        module.STAGE.n_out = 99  # type: ignore[misc]
    assert module.STAGE.n_out == (14 if name == "comm" else N_ACTIONS)
    assert module.STAGE.setup is module._setup
    assert module.STAGE.train_step is module._train_step
    assert module.STAGE.evaluate_best is module._evaluate_best
    assert module.STAGE.format_row is module._format_row
    assert module.STAGE.build_summary is module._build_summary
    args = module.parse_args(["--smoke"])
    assert args.fluid_flow is False
    assert module.parse_args(["--smoke", "--fluid-flow"]).fluid_flow is True
    assert args.smoke is True


def test_stage1_survival_defaults():
    parse = _load_script("stage1").parse_args
    normal = parse([])
    assert (normal.pop, normal.agents_per_world, normal.steps) == (64, 4, 4000)
    custom = parse(["--agents-per-world", "8", "--steps", "400"])
    assert (custom.agents_per_world, custom.steps) == (8, 400)
    assert parse(["--smoke"]).steps == 20


def test_stage1_environment_flag():
    parse = _load_script("stage1").parse_args
    assert parse([]).environment == "ecosystem"
    assert parse(["--environment", "wetland,arid"]).environment == "wetland,arid"
    custom = parse(["--environment", "patchwork", "--region-side", "8", "--region-biomes", "arid,forest"])
    assert (custom.region_side, custom.region_biomes, custom.spawn) == (8, "arid,forest", "spread")
    assert parse(["--spawn", "cluster"]).spawn == "cluster"
    for bad in (["--environment", "swamp"], ["--region-side", "4"], ["--region-biomes", "swamp"], ["--spawn", "x"]):
        with pytest.raises(SystemExit):
            parse(bad)


def test_stage1_vision_and_retina_flags():
    parse = _load_script("stage1").parse_args
    default = parse([])
    assert (default.vision_rays, default.vision_range, default.retina_channels, default.evolve_retina) == (
        False,
        24,
        2,
        False,
    )
    custom = parse(
        [
            "--vision-rays",
            "--vision-range",
            "20",
            "--retina-channels",
            "6",
            "--evolve-retina",
            "--retina-init-channels",
            "3",
        ]
    )
    assert (
        custom.vision_rays,
        custom.vision_range,
        custom.retina_channels,
        custom.evolve_retina,
        custom.retina_init_channels,
    ) == (True, 20, 6, True, 3)
    for bad in (
        ["--vision-range", "0"],
        ["--retina-channels", "0"],
        ["--evolve-retina", "--retina-channels", "2", "--retina-init-channels", "3"],
    ):
        with pytest.raises(SystemExit):
            parse(bad)


def test_only_stages_that_opt_in_accept_the_memory_mode():
    """Stage 1 returns rank scores in the memory mode; a stage that does not must fail before setup."""
    assert _load_script("stage1").STAGE.selection_modes == ("generation", "memory")
    assert _load_script("stage2").STAGE.selection_modes == ("generation",)
    spec = StageSpec(
        setup=lambda args: pytest.fail("setup must not run"),
        train_step=None,
        evaluate_best=None,
        format_row=str,
        build_summary=None,
    )
    options = {"seed": 0, "gens": 1, "eval_every": 1, "elites": 1, "mut_std": 0.0}
    with pytest.raises(ValueError, match="'memory'; this stage supports generation"):
        run_stage_options(spec, RunOptions(**options, selection="memory"), None)
    with pytest.raises(ValueError, match="'rank'; choices: generation"):
        run_stage_options(spec, RunOptions(**options, selection="rank"), None)


def test_stage1_selection_flag():
    """The default selection mode is the mode from before ADR 0026, and the run options carry the choice."""
    parse = _load_script("stage1").parse_args
    assert parse([]).selection == "generation"
    assert parse([]).lcb_weight == pytest.approx(0.15)
    assert parse(["--lcb-weight", "0"]).lcb_weight == 0.0
    assert RunOptions(seed=0, gens=1, eval_every=1, elites=1, mut_std=0.0).selection == "generation"
    assert parse(["--selection", "memory"]).selection == "memory"
    with pytest.raises(SystemExit):
        parse(["--selection", "rank"])
    for bad in ("-0.1", "nan", "inf", "-inf"):
        with pytest.raises(SystemExit):
            parse(["--lcb-weight", bad])


def test_stage1_holdout_defaults_follow_the_selection_mode():
    """The default mode has no holdout, so its rows stay as before; the memory mode reports on 8 holdout worlds."""
    module = _load_script("stage1")
    parse = module.parse_args
    assert parse([]).holdout_seeds == 0
    assert parse([]).run_knockout is False
    assert parse([]).holdout_every_eval is False
    assert parse([]).eval_mode == "clone"
    assert parse([]).eval_grid is None
    assert parse(["--with-knockout", "--holdout-every-eval"]).run_knockout is True
    assert parse(["--holdout-every-eval"]).holdout_every_eval is True
    shared = parse(["--eval-mode", "shared", "--eval-grid", "64", "16", "64"])
    assert shared.eval_mode == "shared" and shared.eval_grid == [64, 16, 64]
    with pytest.raises(SystemExit):
        parse(["--eval-grid", "31", "16", "32"])
    assert parse(["--selection", "memory"]).holdout_seeds == 8
    assert parse(["--smoke", "--selection", "memory"]).holdout_seeds == 1
    assert parse(["--holdout-seeds", "4"]).holdout_seeds == 4
    assert parse(["--selection", "memory", "--holdout-seeds", "0"]).holdout_seeds == 0
    with pytest.raises(SystemExit):
        parse(["--holdout-seeds", "-1"])
    row = {"gen": 0, "elapsed_s": 1.0, "food_mean": 1.0, "food_best": 2.0, "fitness_mean": 1.0, "alive_frac": 0.5}
    row.update(hidden_mean=0.0, hidden_max=0.0, hidden_near_cap_frac=0.0, synapses_mean=1.0, synapses_max=1.0)
    assert module._format_row(row).endswith("syn_max=1")
    row.update(eval_food_plastic=3.0, eval_food_knockout=1.0)
    assert module._format_row(row).endswith("syn_max=1 eval_plastic=3.000 eval_knockout=1.000")
    row.update(elite_scores_mean=1.5, elite_age_max=2, holdout_food_plastic=2.0, holdout_food_knockout=0.5)
    assert module._format_row(row).endswith(
        "elite_scores=1.5 elite_age=2 eval_plastic=3.000 eval_knockout=1.000 "
        "holdout_plastic=2.000 holdout_knockout=0.500"
    )
