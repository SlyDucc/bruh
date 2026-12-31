"""Check independent trajectory counts and donor reassessment on fresh paired worlds."""

from types import SimpleNamespace

import numpy as np
import pytest

from evolutionary_neural_networks.scenarios.foraging import diversity, seasonal
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog


def test_fresh_bins_count_worlds_and_require_the_same_individual_to_repeat():
    shape = (5, 3, 4, 2)
    edits = np.zeros((*shape, 5), dtype=np.int32)
    targets = np.zeros((*shape, 4), dtype=np.int32)
    track = np.zeros((*shape, 17), dtype=np.float32)
    track[..., 5] = 1
    data = dict(track=track, edits=edits, target=targets)
    assert diversity.fresh_niches(data) == [(0, 0, 0)] * 3
    names = compile_catalog().names
    edits[..., -1] = names.index("wood")
    targets[..., -1] = names.index("soil")
    # Two different actors, a repeat at one cell, a distant pair and an event outside the life.
    edits[0, 0, 0, :, 1] = 1
    targets[0, 0, 0, 1, 0] = 1
    edits[1, 0, :, 0, 1] = 1
    edits[2, 0, :2, 0, 1] = 1
    targets[2, 0, 1, 0, 0] = 3
    edits[3, 0, :, :, 1] = 1
    track[3, 0, :, :, 5] = 0
    # One individual edits two distinct neighboring sites in two worlds. A meal is no barrier change.
    edits[:2, 1, 0, 1, 0] = 1
    edits[:2, 1, 3, 1, 1] = 1
    targets[:2, 1, 3, 1, 2] = 2
    edits[2:, 1, :, :, 1] = 1
    edits[2:, 1, :, :, -1] = names.index("fruit")
    edits[4, 2, :, :, 0] = 1
    assert diversity.fresh_niches(data) == [(0, 2, 0), (2, 2, 2), (1, 0, 0)]


def test_rare_actions_preserved_for_recheck_cannot_promote_an_outlier():
    family = SimpleNamespace(member=lambda index: f"member {index}")
    archive = diversity.Archive()
    gains = np.array([[12, 12, 13], [25, 25, 26], [35, 62, 36]], dtype=float)
    normal, rare = (0, 0, 0), (0, 1, 1)
    archive.refresh(family, 1, [normal, rare, normal], gains)
    assert diversity.paired_winner(gains, 1.5)[0] == 2
    assert archive.entries[rare].agent == "member 1"
    assert archive.entries[normal].agent == "member 2"
    assert archive.entries[rare].rank == pytest.approx(2 / 3)
    # Same donor on new maps, now changing two worlds and losing all three comparisons.
    shifted = (1, 2, 0)
    archive.refresh(family, 2, [normal, shifted], np.array([[30, 10], [20, 10], [15, 10]]), donor=rare)
    assert rare not in archive.entries
    donor = archive.entries[shifted]
    assert (donor.generation, donor.index, donor.checks) == (1, 1, 2)
    assert donor.rank == pytest.approx(1 / 3)
    assert donor.reserve == pytest.approx((33 + 10) / 2)
    archive.refresh(family, 3, [normal, normal], np.array([[20, 10], [20, 10], [20, 10]]), donor=shifted)
    assert list(archive.entries) == [normal]
    assert archive.entries[normal].agent == "member 2"


def test_fresh_archive_keeps_the_more_consistent_candidate_in_the_same_cell():
    family = SimpleNamespace(member=lambda index: index)
    archive = diversity.Archive()
    scores = np.array([[10, 9, 11], [10, 9, 11], [10, 90, 11]])
    archive.refresh(family, 1, [(0, 0, 0)] * 3, scores)
    assert archive.describe() == [dict(bins=(0, 0, 0), generation=1, index=2, reserve=11, rank=1, checks=1)]


def test_fresh_archive_does_not_allocate_or_reuse_a_fixed_panel():
    common = ["--start", "agent", "--out", "run"]
    assert seasonal.parse_args(common).archive_worlds == 4
    fresh = [*common, "--fresh-archive"]
    args = seasonal.parse_args([*fresh, "--archive-start", "810001"])
    assert args.archive_worlds == 0
    with pytest.raises(SystemExit, match="2"):
        seasonal.parse_args([*fresh, "--archive-worlds", "4"])
