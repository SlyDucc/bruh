"""Check comparisons across habitats with matched worlds, controls and checkpoint identities."""

import hashlib
import json
import shutil
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import checkpoint, compare, habitats, voice


@pytest.fixture(scope="module")
def comparisons(tmp_path_factory):
    root = tmp_path_factory.mktemp("comparisons")
    agent = replace(checkpoint.initialize(251), lifetime_rate=0.8)
    speaker = replace(agent, voice=voice.Voice(torch.zeros(voice.WIDTH)))
    checkpoint.save(root / "a", speaker, 0)
    shutil.copytree(root / "a", root / "b")
    checkpoint.save(root / "base", agent, 0)
    args = ["--holdout-worlds", "3", "--holdout-offset", "7", "--steps", "4", "--interval", "2", "--draws", "50"]
    args += ["--baseline", str(root / "base"), "--mismatched", "--replies", "--spawn", "random"]
    args += "--grid 48 16 48 --season-steps 120".split()
    for name, start in (("groves", "a"), ("valleys", "b")):
        checkpoints = ["--start", str(root / start), "--partner", str(root / "a")]
        compare.main([*args, *checkpoints, "--habitat", name, "--out", str(root / name)])
    return root


@pytest.fixture
def runs(comparisons, tmp_path):
    return [shutil.copytree(comparisons / name, tmp_path / name) for name in ("groves", "valleys")]


def test_compare_one_world_setting_at_a_time_and_check_the_actual_resets(comparisons, tmp_path):
    source = str(comparisons / "base")
    common = ["--start", source, "--baseline", source, "--habitat", "valleys", "--spawn", "random"]
    common.extend("--holdout-worlds 2 --steps 4 --interval 2 --draws 20 --extra-food-density 0".split())
    flat, moving, small = [tmp_path / name for name in ("flat", "moving", "small")]
    for path, side, season in ((flat, "64", "0"), (moving, "64", "960"), (small, "32", "960")):
        compare.main([*common, "--out", str(path), "--grid", side, "16", side, "--season-steps", season])
    output = tmp_path / "paired.json"
    habitats.main(["--vary", "season-steps", str(flat), str(moving), "--out", str(output)])
    seasons = json.loads(output.read_text())
    assert seasons["settings"] == ["0", "960"] and seasons["reference"] == "0"
    assert seasons["standard"]["layouts_verified"]
    assert "reserve" in seasons["standard"]["vs_reference"]["960"]["live"]
    sizes = habitats.report([small, moving], vary="grid")
    assert sizes["arguments"]["season_steps"] == 960
    assert sizes["settings"] == ["32x16x32", "64x16x64"]
    assert sizes["standard"]["by_setting"]["64x16x64"] == seasons["standard"]["by_setting"]["960"]
    with pytest.raises(ValueError, match="settings"):
        habitats.report([small, flat], vary="grid")
    with pytest.raises(ValueError, match="settings"):
        habitats.report([small, flat], vary="season-steps")
    replay = moving / "standard/live/foraging-replay.npz"
    with np.load(replay) as saved:
        arrays = dict(saved)
    arrays["layout_sha256"][1, 2] ^= 1
    np.savez(replay, **arrays)
    with pytest.raises(ValueError, match="different starting layouts"):
        habitats.report([flat, moving], vary="season-steps")
    del arrays["layout_sha256"]
    np.savez(replay, **arrays)
    assert not habitats.report([flat, moving], vary="season-steps")["standard"]["layouts_verified"]


def test_save_paired_report_for_each_density_without_original_files(runs, comparisons, tmp_path):
    output = tmp_path / "report.json"
    args = [*map(str, runs), "--out", str(output)]
    with patch.object(checkpoint, "initialize", side_effect=AssertionError):
        habitats.main(args)
    result = json.loads(output.read_text())
    assert result["habitats"] == ["groves", "valleys"] and result["reference"] == "groves"
    assert result["checkpoint_identity"] == "sha256"
    assert result["arguments"]["grid"] == [48, 16, 48]
    assert result["arguments"]["season_steps"] == 120
    assert set(result["policies"]) == {"start", "partner", "baseline"}
    assert result["policies"]["start"] == result["policies"]["partner"]
    for file in ("body.npz", "values.npz"):
        assert result["policies"]["start"][file] == hashlib.sha256((comparisons / "a" / file).read_bytes()).hexdigest()
    for level in ("standard", "rich"):
        report = result[level]
        for path in runs:
            summary = json.loads((path / "summary.json").read_text())[level]
            assert report["by_habitat"][path.name]["live_minus"] == summary["live_minus"]
            for mode in summary["scores"]:
                raw = (path / level / mode / "scores.npz").read_bytes()
                assert summary["scores_sha256"][mode] == hashlib.sha256(raw).hexdigest()
        assert list(report["vs_reference"]) == ["valleys"]
        assert "mutual" not in report["mean"]["live_minus"]["baseline"]
        assert "miss_reply" in report["vs_reference"]["valleys"]["live_minus"]
    with pytest.raises(SystemExit):
        habitats.main(args)
    assert json.loads(output.read_text()) == result


def test_match_worlds_before_averaging_or_subtracting_effects():
    a = np.array([1.0, 0.0, 2.0])
    b = np.array([1.0, 2.0, 0.0])
    zero = np.zeros_like(a)
    groups = {
        "groves": {"live": {"meals": a}, "deaf": {"meals": zero}},
        "valleys": {"live": {"meals": b + 1}, "deaf": {"meals": zero}},
    }
    result = habitats._summarize(groups)
    assert result["mean"]["live_minus"]["deaf"]["meals"] == {"delta": 1.5, "ci95": [1.5, 1.5]}
    changes = result["vs_reference"]["valleys"]
    assert changes["live"] == changes["live_minus"]["deaf"]
    assert changes["live"]["meals"]["delta"] == 1
    assert changes["live"]["meals"]["ci95"] == pytest.approx([-0.9, 2.9])


def test_legacy_identical_paths_are_explicit_and_cannot_mix_with_hashes(runs, capsys):
    for index, path in enumerate(runs):
        file = path / "manifest.json"
        manifest = json.loads(file.read_text())
        del manifest["policy_sha256"]
        config = manifest["config"]
        config["arguments"]["start"] = "saved/policy"
        encoded = json.dumps(config, sort_keys=True, separators=(",", ":"))
        manifest["config_sha256"] = hashlib.sha256(encoded.encode()).hexdigest()
        file.write_text(json.dumps(manifest))
        if index == 0:
            with pytest.raises(ValueError, match="differ"):
                habitats.report(runs)
    habitats.main(list(map(str, runs)))
    assert json.loads(capsys.readouterr().out)["checkpoint_identity"] == "paths"


@pytest.mark.parametrize("field", ["seeds", "keys", "donor_seeds", "donor_keys"])
def test_reject_swapped_holdout_or_donor_rows(runs, field):
    path = runs[-1] / "pairing.npz"
    with np.load(path) as saved:
        arrays = dict(saved)
    arrays[field] = arrays[field][::-1]
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match=f"different pairing in {field}"):
        habitats.report(runs)


@pytest.mark.parametrize("field", ["policy", "sim", "config"])
def test_reject_different_policies_and_builds_or_stale_configuration(runs, field):
    file = runs[1] / "manifest.json"
    manifest = json.loads(file.read_text())
    if field == "policy":
        manifest["policy_sha256"]["partner"]["values.npz"] = "f0" * 32
    elif field == "sim":
        manifest["replay"]["library_sha256"] = "a0" * 32
    else:
        manifest["config"]["arguments"]["steps"] += 1
    file.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="differ|hash mismatch"):
        habitats.report(runs)


def test_reject_partial_or_inconsistent_comparisons(runs):
    with pytest.raises(ValueError, match="at least two"):
        habitats.report(runs[:1])
    with pytest.raises(ValueError, match="Duplicate habitat"):
        habitats.report([runs[0], runs[0]])
    file = runs[1] / "summary.json"
    summary = json.loads(file.read_text())
    summary["standard"]["scores"]["live"]["meals"] += 1
    file.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="scores disagree"):
        habitats.report(runs)
    del summary["standard"]["scores"]["invert"]
    file.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="control"):
        habitats.report(runs)


def test_baseline_only_in_standard_worlds(tmp_path):
    start = tmp_path / "agent"
    checkpoint.save(start, checkpoint.initialize(5), 0)
    args = ["--start", str(start), "--baseline", str(start), "--steps", "3", "--interval", "1"]
    args += ["--holdout-worlds", "2", "--draws", "10", "--extra-food-density", "0"]
    runs = [tmp_path / name for name in ("ecosystem", "groves")]
    for directory in runs:
        compare.main([*args, "--habitat", directory.name, "--out", str(directory)])
    result = habitats.report(runs)
    assert "rich" not in result
    assert set(result["standard"]["mean"]["live_minus"]) == {"baseline"}
    assert result["standard"]["mean"]["live_minus"]["baseline"]["meals"] == {"delta": 0, "ci95": [0, 0]}


def test_reject_change_during_checkpoint_load(comparisons, tmp_path):
    output = tmp_path / "out"
    args = ["--start", str(comparisons / "a"), "--out", str(output)]
    with (
        patch.object(compare, "policy_hashes", side_effect=[{}, {"start": "different"}]),
        pytest.raises(ValueError, match="changed while loading"),
    ):
        compare.main(args)
    assert not output.exists()


def test_reject_swapped_control_when_mean_and_seed_labels_match(runs):
    folder = runs[1] / "standard/deaf"
    with np.load(folder / "scores.npz") as source:
        scores = dict(source)
    scores["net"] = scores["net"][::-1]
    np.savez(folder / "scores.npz", **scores, extra=np.ones(1))
    with pytest.raises(ValueError, match="deaf score file changed"):
        habitats.report(runs)


def test_legacy_summaries_still_constrain_pairing(runs):
    file = runs[1] / "summary.json"
    summary = json.loads(file.read_text())
    level = summary["standard"]
    del level["scores_sha256"]
    # Control rows originally match the live rows. All paired differences are exactly zero.
    for mode, order in [("live", [0, 1, 2]), ("deaf", [2, 1, 0])]:
        path = runs[1] / "standard" / mode / "scores.npz"
        with np.load(path) as saved:
            scores = dict(saved)
        scores["net"] = np.repeat(np.asarray(order)[:, None], 2, axis=1)
        np.savez(path, **scores)
        level["scores"][mode]["net"] = 1.0
    level["live_minus"]["deaf"]["net"] = {"delta": 0, "ci95": [0, 0]}
    changes = {"deaf": level["live_minus"]["deaf"]}
    # Check deaf first so the failure is specific to the changed within-world pairing.
    level["live_minus"] = {**changes, **level["live_minus"]}
    file.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="paired ci95 disagrees with deaf scores for net"):
        habitats.report(runs)
