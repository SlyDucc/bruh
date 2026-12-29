"""Tests for the shared stage runner entry point and evolve specs."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.brains.genome_io import save_genome
from evolutionary_neural_networks.brains.io import N_ACTIONS, matter_brain_config
from evolutionary_neural_networks.scenarios.runner import result_writer
from evolutionary_neural_networks.scenarios.runner.stage_cli import run_cli
from evolutionary_neural_networks.scenarios.runner.stage_runner import (
    CheckpointOutcome,
    RunOptions,
    StageSpec,
)
from evolutionary_neural_networks.scenarios.runner.stage_runner import run_stage as run_stage_options

ROOT = Path(__file__).resolve().parents[4]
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
            brain_cfg=matter_brain_config(residual_layers=0, projection_width=0),
            mutate=None,
            genomes={"node_mask": torch.ones((1, 2)), "conn_mask": torch.ones((1, 2, 3))},
            h_max=1,
        )

    return parse_args, StageSpec(
        name="stage1",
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
    monkeypatch.setattr(sys, "argv", ["my_sweep.py"])  # The script name must not become the stage name.
    parse, spec = _synthetic_spec()

    def run_stage(spec, argv):
        return run_cli(spec, parse(argv), argv)

    run_dir = tmp_path / "run1"
    assert run_stage(spec, ["--out-dir", str(run_dir), "--seed", "7"]) == 0
    out = capsys.readouterr().out
    assert "gen=0 seed=7" in out
    assert "summary seed=7" in out
    original = {p.name: p.read_bytes() for p in run_dir.iterdir()}
    archives = {"best_genome.npz", "last_genome.npz", "population.npz"}
    assert original.keys() == {"run.json", "history.jsonl", "summary.json"} | archives
    summary = json.loads((run_dir / "summary.json").read_text())
    assert json.loads((run_dir / "run.json").read_text())["stage"] == spec.name
    assert summary["seed"] == 7 and summary["best_gen"] == 0
    assert summary["manifest"]["commit"] == "abc"
    assert summary["manifest"]["config"]["arguments"]["seed"] == 7
    assert (
        summary["manifest"]["config"]["brain"] == matter_brain_config(residual_layers=0, projection_width=0).to_dict()
    )

    with pytest.raises(FileExistsError, match="--out-dir"):
        run_stage(spec, ["--out-dir", str(run_dir), "--seed", "8"])
    assert {p.name: p.read_bytes() for p in run_dir.iterdir()} == original

    unused = tmp_path / "unused"
    assert run_stage(spec, ["--out-dir", str(unused), "--seed", "9", "--no-write"]) == 0
    assert not unused.exists()


@pytest.mark.parametrize("name", ["stage1", "stage2"])
@pytest.mark.parametrize("option", ["inherit-decay", "input-rules"])
def test_brain_option_flags_reach_the_run_options(name, option):
    parse = _load_script(name).parse_args
    for flags, value in (([], None), ([f"--{option}"], True), ([f"--no-{option}"], False)):
        assert getattr(parse(["--smoke", *flags]), option.replace("-", "_")) is value


@pytest.mark.parametrize("name", ["stage1", "stage2"])
def test_layer_count_reaches_the_run_options(name):
    parse = _load_script(name).parse_args
    assert parse(["--smoke"]).residual_layers is None
    assert parse(["--smoke", "--residual-layers", "0"]).residual_layers == 0
    with pytest.raises(SystemExit):
        parse(["--smoke", "--residual-layers", "-1"])


@pytest.mark.parametrize("option", ["inherit_decay", "input_rules"])
@pytest.mark.parametrize(("asked", "recorded"), [(None, True), (False, False), (True, True)])
def test_records_hold_the_brain_options_in_use(tmp_path, monkeypatch, option, asked, recorded):
    monkeypatch.setattr(result_writer, "capture_run_environment", lambda argv: {})
    config = matter_brain_config(hidden_max=1, residual_layers=0, projection_width=0, **{option: True})
    start = save_genome(tmp_path / "start.npz", {"w0": torch.zeros(1), "node_mask": torch.ones(14)}, config)
    parse, spec = _synthetic_spec()
    args = parse(["--out-dir", str(tmp_path / "run")])
    args.init_genome = start
    setattr(args, option, asked)
    assert run_cli(spec, args, []) == 0
    record = json.loads((tmp_path / "run" / "run.json").read_text())
    summary = json.loads((tmp_path / "run" / "summary.json").read_text())
    assert record["arguments"][option] is recorded
    assert summary["manifest"]["config"]["arguments"][option] is recorded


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
        ["--salience-far-heads", "-1"],
        ["--salience-near-heads", "-1"],
        ["--evolve-retina", "--salience-far-heads", "2"],
        ["--evolve-retina", "--salience-near-heads", "1"],
    ):
        with pytest.raises(SystemExit):
            parse(bad)
    assert (
        default.salience_far_heads,
        default.salience_near_heads,
        default.salience_far_rays,
        default.init_genome,
    ) == (
        0,
        0,
        True,
        None,
    )
    patch_sal = parse(["--salience-far-heads", "3", "--salience-near-heads", "2"])
    assert (patch_sal.salience_far_heads, patch_sal.salience_near_heads, patch_sal.salience_far_rays) == (3, 2, False)
    ray_sal = parse(["--vision-rays", "--salience-far-heads", "3", "--salience-near-heads", "2"])
    assert ray_sal.salience_far_rays is True
    assert parse(["--salience-far-heads", "3", "--salience-far-rays"]).salience_far_rays is True
    assert parse(["--vision-rays", "--salience-far-heads", "3", "--no-salience-far-rays"]).salience_far_rays is False
    assert parse(["--init-genome", "runs/p1/best_genome.npz"]).init_genome == Path("runs/p1/best_genome.npz")


def test_stage1_curriculum_knob_flags() -> None:
    parse = _load_script("stage1").parse_args
    default = parse([])
    assert (default.init_conns, default.eat_cost) == (16, None)
    knobs = parse(["--init-conns", "256", "--eat-cost", "2.0"])
    assert (knobs.init_conns, knobs.eat_cost) == (256, pytest.approx(2.0))
    assert parse(["--eat-cost", "0"]).eat_cost == 0.0
    for bad in (["--init-conns", "0"], ["--eat-cost", "-0.1"], ["--eat-cost", "nan"], ["--eat-cost", "inf"]):
        with pytest.raises(SystemExit):
            parse(bad)


def _to_options(args: argparse.Namespace) -> RunOptions:
    values = {k: v for k, v in vars(args).items() if k not in {"out_dir", "no_write", "device"}}
    values["grid"] = tuple(values["grid"])
    return RunOptions(**values)


def test_stage1_curriculum_chaining_salience_and_replay(tmp_path, monkeypatch) -> None:
    from evolutionary_neural_networks.brains.genome_io import load_genome, save_genome
    from evolutionary_neural_networks.scenarios.evaluation import foraging as foraging_eval
    from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
    from evolutionary_neural_networks.viewer import runs
    from evolutionary_neural_networks.viewer.replay import Replay

    monkeypatch.setattr(foraging_eval, "_baselines", lambda *_a, **_k: (0.0, "stub", 0.0, 0.0))
    stage1, chem = _load_script("stage1"), compile_catalog()
    argv_a = [
        "--smoke",
        "--environment",
        "flat_distractors",
        "--vision-rays",
        "--retina-channels",
        "4",
        "--salience-far-heads",
        "2",
        "--salience-near-heads",
        "1",
        "--init-conns",
        "64",
        "--eat-cost",
        "2.0",
    ]
    ctx_a = foraging_eval.setup(_to_options(stage1.parse_args(argv_a)), chem)
    cfg_a = ctx_a.brain_cfg
    assert (
        cfg_a.retina_out_channels,
        cfg_a.salience_far_heads,
        cfg_a.salience_near_heads,
        cfg_a.salience_far_rays,
    ) == (
        4,
        2,
        1,
        True,
    )
    assert cfg_a.init_conns == 64 and ctx_a.evaluator._cfg.body.eat_cost == pytest.approx(2.0)
    assert int((ctx_a.genomes["conn_mask"][0] > 0.5).sum()) == 64
    single_a = {k: v[0] for k, v in ctx_a.genomes.items()}
    assert "sal_q_far0" in single_a and "sal_q_near0" in single_a
    ckpt_a = save_genome(tmp_path / "phase1a" / "best_genome.npz", single_a, cfg_a, {"gen": 0})

    argv_b = ["--smoke", "--environment", "ecosystem", "--vision-rays", "--init-genome", str(ckpt_a)]
    ctx_b = foraging_eval.setup(_to_options(stage1.parse_args(argv_b)), chem)
    assert ctx_b.brain_cfg == cfg_a
    assert torch.equal(ctx_b.genomes["sal_q_far0"][0], single_a["sal_q_far0"])

    phase1b = tmp_path / "phase1b"
    save_genome(phase1b / "best_genome.npz", single_a, cfg_a, {"gen": 0})
    (phase1b / "history.jsonl").write_text(json.dumps({"gen": 0, "eval_food_plastic": 1.0}) + "\n")
    manifest = {
        "command": ["stage1.py", *argv_b],
        "config": {"arguments": {"vision_rays": True, "eat_cost": 2.0, "grid": [8, 8, 8]}},
    }
    (phase1b / "summary.json").write_text(
        json.dumps(
            {
                "stage1_pass": None,
                "seed": 0,
                "pop": 8,
                "agents_per_world": 4,
                "gens": 2,
                "steps": 20,
                "manifest": manifest,
            }
        )
    )
    assert load_genome(phase1b / "best_genome.npz")[1] == cfg_a
    sim = Replay(runs.discover([phase1b])[str(phase1b)], 0, 0)
    sim.reset_state()
    sim.step_once()
    assert sim._world_cfg.body.vision_rays is True and sim._world_cfg.body.eat_cost == pytest.approx(2.0)
    assert sim._brain.config == cfg_a
    assert json.loads(sim.state()[1])["step"] == 1


def test_only_stages_that_opt_in_accept_the_memory_mode():
    """Stage 1 returns rank scores in the memory mode; a stage that does not must fail before setup."""
    assert _load_script("stage1").STAGE.selection_modes == ("generation", "memory")
    assert _load_script("stage2").STAGE.selection_modes == ("generation",)
    spec = StageSpec(
        name="stage1",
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


@pytest.mark.parametrize("name", STAGE_SCRIPTS)
def test_population_options_take_one_starting_file(name):
    parse = _load_script(name).parse_args
    for flag in ("--init-population", "--resume-population"):
        args = parse([flag, "population.npz"])
        assert getattr(args, flag[2:].replace("-", "_")) == Path("population.npz")
        with pytest.raises(SystemExit):
            parse([flag, "population.npz", "--init-genome", "last_genome.npz"])
    with pytest.raises(SystemExit):
        parse(["--resume-population", "one.npz", "--init-population", "two.npz"])


@pytest.mark.parametrize("name", STAGE_SCRIPTS)
def test_stage_help_prints_every_flag(name, capsys) -> None:
    """An unescaped percent sign in a help text makes argparse crash only when it prints the help."""
    with pytest.raises(SystemExit) as stop:
        _load_script(name).parse_args(["--help"])
    assert stop.value.code == 0
    assert "--out-dir" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["stage2", "stage3", "stage4", "stage4_stepup"])
@pytest.mark.parametrize("flags", [["--pop", "0"], ["--elites", "0"], ["--seeds", "0"], ["--steps", "0"]])
def test_stages_refuse_counts_out_of_range(name, flags) -> None:
    with pytest.raises(SystemExit) as stop:
        _load_script(name).parse_args(flags)
    assert stop.value.code == 2
