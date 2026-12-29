"""Check paired grid reports for complete policies with and without a second checkpoint."""

import hashlib
import json
import shutil
from dataclasses import replace

import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import checkpoint, compare, habitats, voice


@pytest.fixture(scope="module", params=["live", "baseline"])
def policy_runs(request, tmp_path_factory):
    root = tmp_path_factory.mktemp(request.param)
    agent = checkpoint.initialize(116)
    source = root / "agent"
    checkpoint.save(source, replace(agent, voice=voice.Voice(torch.zeros(voice.WIDTH))), 0)
    args = ["--start", str(source), "--policies-only", "--extra-food-density", "0"]
    args += "--holdout-worlds 2 --steps 4 --interval 2 --draws 30 --season-steps 120".split()
    if request.param == "baseline":
        args += ["--partner", str(source), "--baseline", str(source)]
    paths = [root / side for side in ("32", "48")]
    for path in paths:
        compare.main([*args, "--out", str(path), "--grid", path.name, "16", path.name])
    return paths, request.param == "baseline"


def test_grid_report_compares_live_scores_and_only_requested_baselines(policy_runs, tmp_path):
    paths, baseline = policy_runs
    output = tmp_path / "report.json"
    habitats.main(["--vary", "grid", *map(str, paths), "--out", str(output)])
    report = json.loads(output.read_text())
    assert report["arguments"]["policies_only"] is True
    assert report["reference"] == "32x16x32"
    section = report["standard"]
    changes = section["vs_reference"]["48x16x48"]
    controls = {"baseline"} if baseline else set()
    assert set(section["mean"]["scores"]) == {"live"} | controls
    assert set(section["mean"]["live_minus"]) == set(changes["live_minus"]) == controls
    meals = []
    for path in paths:
        saved = json.loads((path / "summary.json").read_text())["standard"]
        by_grid = section["by_setting"][f"{path.name}x16x{path.name}"]
        assert saved["live_minus"] == by_grid["live_minus"]
        meals.append(saved["scores"]["live"]["meals"])
    assert changes["live"]["meals"]["delta"] == pytest.approx(meals[1] - meals[0])
    assert len(changes["live"]["meals"]["ci95"]) == 2


def _remove_flag(path):
    file = path / "manifest.json"
    manifest = json.loads(file.read_text())
    del manifest["config"]["arguments"]["policies_only"]
    encoded = json.dumps(manifest["config"], sort_keys=True, separators=(",", ":"))
    manifest["config_sha256"] = hashlib.sha256(encoded.encode()).hexdigest()
    file.write_text(json.dumps(manifest))


def test_grid_report_rejects_mixed_modes_and_incomplete_legacy_runs(policy_runs, tmp_path):
    paths, _ = policy_runs
    copies = [shutil.copytree(path, tmp_path / path.name) for path in paths]
    _remove_flag(copies[0])
    with pytest.raises(ValueError, match="settings"):
        habitats.report(copies, vary="grid")
    _remove_flag(copies[1])
    with pytest.raises(ValueError, match="control"):
        habitats.report(copies, vary="grid")


@pytest.mark.parametrize("field", ["scores", "live_minus", "scores_sha256"])
def test_grid_report_rejects_inconsistent_control_sets(policy_runs, tmp_path, field):
    paths, baseline = policy_runs
    other = shutil.copytree(paths[1], tmp_path / "other")
    file = other / "summary.json"
    summary = json.loads(file.read_text())
    values = summary["standard"][field]
    if baseline:
        del values["baseline"]
    else:
        values["deaf"] = {}
    file.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="control"):
        habitats.report([paths[0], other], vary="grid")
