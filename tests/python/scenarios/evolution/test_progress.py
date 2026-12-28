"""Test when training fitness warrants a trial of one more layer."""

import json
import math

import pytest

from evolutionary_neural_networks.scenarios.evolution.progress import DepthProgress


def _trials(progress, scores):
    trials = []
    for gen, score in enumerate(scores, 1):
        progress.observe(score)
        if progress.ready:
            trials.append(gen)
    return trials


def test_default_trial_needs_three_complete_blocks_of_gain_after_baseline():
    progress = DepthProgress()
    assert _trials(progress, [0] * 64 + [1] * 256) == [256, 320]
    progress.reset()
    assert progress.threshold is None
    assert not progress.ready
    assert _trials(progress, [1] * 320) == []


@pytest.mark.parametrize("scores", [[8] * 30, range(30), [0, 0, 8, 8] + [4] * 30])
def test_flat_starts_continuous_improvement_and_crashes_do_not_trigger(scores):
    assert _trials(DepthProgress(2), scores) == []


def test_all_three_blocks_must_strictly_beat_their_own_noise_threshold():
    progress = DepthProgress(2)
    _trials(progress, [-1, 1])
    assert progress.threshold is None
    _trials(progress, [4, 4])
    assert progress.threshold == 3
    _trials(progress, [1, 7])
    assert progress.threshold == pytest.approx(3 * math.sqrt(10))
    assert _trials(progress, [4, 4] * 3) == [6]
    assert _trials(DepthProgress(2), [-1, 1] + [3] * 6) == []


def test_plateau_compares_first_and_last_means_within_one_combined_standard_error():
    assert _trials(DepthProgress(2), [0, 0, 4, 6, 6, 6, 6, 6]) == [8]
    assert _trials(DepthProgress(2), [0, 0, 4, 6, 6, 6, 7, 7]) == []


def test_one_outlier_does_not_permanently_set_the_peak():
    assert _trials(DepthProgress(2), [0, 0, 1000, 1] + [1] * 6) == [10]


@pytest.mark.parametrize("cut", [0, 1, 4, 7, 8, 9, 11])
def test_json_restart_preserves_decisions_and_threshold(cut):
    scores = [0, 0] + [5, 7] * 4 + [3] * 8 + [7] * 6
    original = DepthProgress(2)
    _trials(original, scores[:cut])
    saved = original.snapshot()
    resumed = DepthProgress()
    resumed.restore(json.loads(json.dumps(saved, allow_nan=False)))
    assert (resumed.ready, resumed.threshold) == (original.ready, original.threshold)
    assert _trials(resumed, scores[cut:]) == _trials(original, scores[cut:])
    assert resumed.snapshot() == original.snapshot()


@pytest.mark.parametrize("window", [-1, 0, 1, 2.5])
def test_invalid_window(window):
    with pytest.raises(ValueError):
        DepthProgress(window)


@pytest.mark.parametrize("score", [math.nan, math.inf, -math.inf])
def test_bad_score_does_not_change_progress(score):
    progress = DepthProgress(2)
    before = progress.snapshot()
    with pytest.raises(ValueError):
        progress.observe(score)
    assert progress.snapshot() == before


@pytest.mark.parametrize(
    ("field", "value"),
    [("baseline", None), ("pending", [1, 2]), ("peak_lower", math.nan), ("recent", [[4, -1]])],
)
def test_invalid_checkpoint_leaves_live_progress_unchanged(field, value):
    progress = DepthProgress(2)
    _trials(progress, [-8, -8] + [-4] * 6)
    before = progress.snapshot()
    with pytest.raises(ValueError):
        progress.restore({**before, field: value})
    assert progress.snapshot() == before
    assert progress.ready


@pytest.mark.parametrize("prefix", [[-1e308], [0, 0, -7e307]])
def test_overflow_cannot_write_an_infinite_bound_or_threshold(prefix):
    progress = DepthProgress(2)
    _trials(progress, prefix)
    before = progress.snapshot()
    with pytest.raises(ValueError):
        progress.observe(-prefix[-1])
    assert progress.snapshot() == before
