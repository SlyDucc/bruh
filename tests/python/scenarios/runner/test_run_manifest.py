"""Test run provenance, configuration hashing, and stage summary integration."""

import argparse
import importlib.util
import json
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from evolutionary_neural_networks.brains.io import N_ACTIONS
from evolutionary_neural_networks.scenarios.runner import result_writer, run_manifest, stage_runner

ROOT = Path(__file__).resolve().parents[4]


def test_config_hash_is_canonical_and_tracks_effective_inputs():
    args = argparse.Namespace(seed=1, grid=[8, 8, 8], init_genome=Path("input.npz"))
    first = run_manifest.complete_run_manifest({"commit": "abc"}, args, {"b": 2, "a": 1})
    reordered = run_manifest.complete_run_manifest({"commit": "xyz"}, args, {"a": 1, "b": 2})
    changed = run_manifest.complete_run_manifest({}, args, {"a": 1, "b": 3})
    assert first["config_sha256"] == reordered["config_sha256"]
    assert first["config_sha256"] != changed["config_sha256"]
    assert first["config"]["arguments"]["init_genome"] == "input.npz"
    args.seed = 2
    assert first["config_sha256"] != run_manifest.complete_run_manifest({}, args, {"a": 1, "b": 2})["config_sha256"]
    assert first["config"]["arguments"]["seed"] == 1


def test_git_state_clean_dirty_and_unavailable(tmp_path, monkeypatch):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(tmp_path),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=t@example.com",
            "commit",
            "--allow-empty",
            "-qm",
            "initial",
        ],
        check=True,
    )
    monkeypatch.setattr(run_manifest, "__file__", str(tmp_path / "manifest.py"))
    commit, dirty = run_manifest._git_state()
    assert len(commit) == 40 and dirty is False
    (tmp_path / "new.txt").write_text("change")
    assert run_manifest._git_state() == (commit, True)
    monkeypatch.setattr(run_manifest.subprocess, "check_output", lambda *a, **k: (_ for _ in ()).throw(OSError()))
    assert run_manifest._git_state() == (None, None)


@pytest.mark.parametrize("name", ["stage1", "stage2", "stage3", "stage4", "stage4_stepup", "comm"])
def test_stage_main_writes_manifest(name, tmp_path, monkeypatch):
    path = ROOT / "experiments" / "evolve" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"test_manifest_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    environment = {"commit": "before setup", "command": ["python", str(path), "--smoke"]}
    monkeypatch.setattr(result_writer, "capture_run_environment", lambda argv: environment)
    ctx = SimpleNamespace(brain_cfg={"nodes": 7}, mutate=None, genomes=None, out_dir=tmp_path, h_max=1)
    seen: dict = {}

    def fake_loop(**kwargs):
        seen.update(kwargs)

    monkeypatch.setattr(stage_runner, "run_stage_loop", fake_loop)
    monkeypatch.setattr(
        module,
        "STAGE",
        replace(module.STAGE, setup=lambda args: ctx, build_summary=lambda *_: ({"score": 1}, "done"), finalize=None),
    )
    original = module.parse_args

    def parse(argv):
        args = original(argv)
        args.out_dir = tmp_path
        return args

    monkeypatch.setattr(module, "parse_args", parse)
    assert module.main(["--smoke"]) == 0
    assert seen["n_out"] == (14 if name == "comm" else N_ACTIONS)
    assert seen["args"].smoke is True
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["score"] == 1
    assert summary["manifest"]["commit"] == "before setup"
    assert summary["manifest"]["config"]["arguments"]["smoke"] is True
    assert summary["manifest"]["config"]["brain"] == {"nodes": 7}


def test_capture_environment_preserves_command_arguments(monkeypatch):
    monkeypatch.setattr(run_manifest, "_git_state", lambda: ("revision", False))
    result = run_manifest.capture_run_environment(["--out-dir", "path with spaces"])
    assert result["commit"] == "revision" and result["dirty"] is False
    assert result["command"][-2:] == ["--out-dir", "path with spaces"]
    assert result["python_version"] and result["jax_version"] and result["numpy_version"]
    assert result["devices"][0]["platform"]
    assert result["devices"][0]["kind"]
