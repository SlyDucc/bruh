"""Tests for the shared stage runner entry point, catalog lookup, and evolve specs."""

from __future__ import annotations

import argparse
import importlib.util
import json
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from evolutionary_neural_networks.brains.io import N_ACTIONS
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.scenarios import stage_runner
from evolutionary_neural_networks.scenarios.stage_runner import (
    CheckpointOutcome,
    StageSpec,
    compile_stage_catalog,
    resolve_out_dir,
    run_stage,
)

ROOT = Path(__file__).resolve().parents[3]
STAGE_SCRIPTS = ("stage1", "stage2", "stage3", "stage4", "stage4_stepup", "comm")


def _load_script(name: str):
    path = ROOT / "experiments" / "evolve" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"test_entry_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _synthetic_spec() -> StageSpec:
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
            brain_cfg={"nodes": 3},
            mutate=None,
            genomes={"node_mask": np.ones((1, 2)), "conn_mask": np.ones((1, 2, 3))},
            out_dir=resolve_out_dir(args),
            h_max=1,
        )

    return StageSpec(
        parse_args=parse_args,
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
    monkeypatch.setattr(stage_runner, "capture_run_environment", lambda argv: {"commit": "abc", "command": argv or []})
    spec = _synthetic_spec()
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
    assert summary["manifest"]["config"]["brain"] == {"nodes": 3}

    with pytest.raises(FileExistsError, match="--out-dir"):
        run_stage(spec, ["--out-dir", str(run_dir), "--seed", "8"])
    assert {p.name: p.read_bytes() for p in run_dir.iterdir()} == original

    unused = tmp_path / "unused"
    assert run_stage(spec, ["--out-dir", str(unused), "--seed", "9", "--no-write"]) == 0
    assert not unused.exists()


def test_compile_stage_catalog_matches_canonical_default() -> None:
    stage_chem = compile_stage_catalog()
    default_chem = compile_catalog()
    assert stage_chem.names == default_chem.names
    assert bool((stage_chem.color == default_chem.color).all())


@pytest.mark.parametrize("name", STAGE_SCRIPTS)
def test_evolve_scripts_expose_frozen_stage_spec_and_cli_defaults(name: str) -> None:
    module = _load_script(name)
    assert isinstance(module.STAGE, StageSpec)
    with pytest.raises(FrozenInstanceError):
        module.STAGE.n_out = 99  # type: ignore[misc]
    assert module.STAGE.n_out == (14 if name == "comm" else N_ACTIONS)
    assert module.STAGE.parse_args is module.parse_args
    assert module.STAGE.setup is module._setup
    assert module.STAGE.train_step is module._train_step
    assert module.STAGE.evaluate_best is module._evaluate_best
    assert module.STAGE.format_row is module._format_row
    assert module.STAGE.build_summary is module._build_summary
    args = module.parse_args(["--smoke"])
    assert args.smoke is True
