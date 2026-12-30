"""Check that whole-policy evaluation retains the original agents and skips communication controls."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import checkpoint, compare, voice


@pytest.mark.parametrize("speaks", [False, True])
@pytest.mark.parametrize("baseline", [False, True])
def test_policies_only_preserves_live_replay_and_optional_paired_scores(tmp_path, speaks, baseline):
    source, out = tmp_path / "policy", tmp_path / "out"
    agent = checkpoint.initialize(71)
    if speaks:
        agent = replace(agent, voice=voice.Voice(torch.zeros(voice.WIDTH)))
    checkpoint.save(source, agent, 0)
    args = ["--start", str(source), "--out", str(out)]
    args += "--holdout-worlds 2 --steps 4 --interval 2 --draws 20 --extra-food-density 0".split()
    assert "policies_only" not in vars(compare.parse_args(args))
    if baseline:
        args += ["--baseline", str(source)]
    compare.main([*args, "--policies-only"])

    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["config"]["arguments"]["policies_only"] is True
    with np.load(out / "pairing.npz") as pairs:
        assert set(pairs.files) == {"seeds", "keys"}
    expected = {"live", "baseline"} if baseline else {"live"}
    summary = json.loads((out / "summary.json").read_text())["standard"]
    assert set(summary["scores"]) == set(summary["scores_sha256"]) == expected
    assert {path.name for path in (out / "standard").iterdir()} == expected
    with np.load(out / "standard/live/foraging-replay.npz") as replay:
        assert ("signal_channels" in replay) == speaks
    assert set(summary["live_minus"]) == expected - {"live"}
    if baseline:
        assert summary["live_minus"]["baseline"]["reserve"] == {"delta": 0, "ci95": [0, 0]}
        with np.load(out / "standard/baseline/foraging-replay.npz") as parent:
            with np.load(out / "standard/live/foraging-replay.npz") as live:
                assert parent.files == live.files
                for name in live:
                    np.testing.assert_array_equal(parent[name], live[name])


@pytest.mark.parametrize("flag", ["--mismatched", "--replies"])
def test_policies_only_rejects_communication_controls_before_loading(tmp_path, capsys, flag):
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        compare.main(["--start", str(tmp_path), "--out", str(out), "--policies-only", flag])
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "--policies-only" in error and flag in error
    assert not out.exists()
