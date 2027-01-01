"""Score fresh maps once for the entering policy even when a challenger wins the selection."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from evolutionary_neural_networks.scenarios.foraging import online, seasonal


def test_a_promoted_child_cannot_supply_the_reported_incoming_reserve(tmp_path):
    stream = online.Stream(SimpleNamespace(out=tmp_path, score_from=0, confirmation_batches=0))
    stream.scores.record(0, "validation", [90], [30])
    values = np.array([[10.0, 100.0], [20.0, 90.0], [0.0, 80.0]])
    selected, stats = stream.assess(None, 1, [14, 16, 15], values, 1)
    assert selected == 1
    assert stats == {"incoming_reserve": 10, "online_maps": 4, "online_reserve": 15}
    rows = [json.loads(line) for line in stream.scores.path.read_text().splitlines()]
    assert [r["seed"] for r in rows] == [90, 14, 16, 15]
    assert [r["reserve"] for r in rows] == [30, 10, 20, 0]


def test_invalid_score_vectors_leave_the_log_unchanged(tmp_path):
    scores = online.Scores(tmp_path / "online.jsonl")
    for invalid in ([1, 2], [[1, 0]], [np.nan]):
        with pytest.raises(ValueError, match="one finite reserve"):
            scores.record(0, "training", [4], invalid)
    assert not scores.path.exists()
    assert scores.report() == {"online_maps": 0, "online_reserve": None}


def test_seed_cursor_respects_explicit_ranges_and_the_end_of_the_seed_space(tmp_path):
    source = tmp_path / "stream.json"
    source.write_text(json.dumps({"next_seed": 2**32}))
    argv = ["--start", str(tmp_path), "--out", "out"]
    assert seasonal.parse_args(argv).train_start == 810000
    with pytest.raises(SystemExit):
        seasonal.parse_args([*argv, "--continual"])
    args = seasonal.parse_args(
        [*argv, "--continual", "--train-start", "123", "--validation-start", "550", "--holdout-start", "980"]
    )
    stream = online.Stream(args)
    assert (args.train_start, args.validation_start, args.holdout_start) == (123, 550, 980)
    assert stream.scores.next_seed == 2**32
    source.write_text(json.dumps({"next_seed": -1}))
    with pytest.raises(SystemExit):
        seasonal.parse_args([*argv, "--continual"])
