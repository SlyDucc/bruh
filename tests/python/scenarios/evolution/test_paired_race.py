"""Tests for unbiased fresh-world paired finalist racing and its cumulative SE gate."""

from __future__ import annotations

import numpy as np
import pytest

from evolutionary_neural_networks.scenarios.evolution.paired_race import (
    PairedRace,
    update_paired_stats,
)


def test_update_paired_stats_matches_pooled_sample():
    first = np.array([0.1, 0.3, -0.2, 0.4], dtype=np.float64)
    second = np.array([0.2, 0.0, 0.5, 0.1], dtype=np.float64)
    stat1, _, _, _ = update_paired_stats((0, 0.0, 0.0), first)
    stat2, mean_d, se_d, t_d = update_paired_stats(stat1, second)
    pooled = np.concatenate([first, second])
    expected_mean = pooled.mean()
    expected_se = pooled.std(ddof=1) / np.sqrt(len(pooled))
    assert stat2[0] == len(pooled)
    np.testing.assert_allclose(mean_d, expected_mean)
    np.testing.assert_allclose(se_d, expected_se)
    np.testing.assert_allclose(t_d, expected_mean / expected_se)


def test_paired_race_blocks_swap_before_min_worlds_and_below_gate():
    race = PairedRace(elites=2, min_swap_worlds=8, champ_se_gate=2.5)
    finalists = np.array([0, 1, 5, 6], dtype=np.int64)
    # Huge gain on only 4 worlds (< min_swap_worlds=8) must not evict slot 0.
    scores = np.column_stack(
        [
            np.zeros(4),
            np.full(4, 0.5) + np.array([0.01, -0.01, 0.02, -0.02]),
            np.full(4, -0.1),
            np.full(4, -0.2),
        ]
    )
    fitness, metrics = race.observe(scores, finalists, pop=8)
    assert metrics["champ_swapped"] == 0
    assert metrics["champ_age"] == 1
    assert int(np.argmax(fitness)) == 0
    order = np.argsort(-fitness, kind="stable")[:2]
    assert list(order) == [0, 1]

    # Next 4 worlds flip challenger 1 below the SE gate -> still no swap at n=8.
    scores2 = np.column_stack(
        [
            np.zeros(4),
            np.array([-0.5, -0.4, -0.6, -0.3]),
            np.full(4, -0.1),
            np.full(4, -0.2),
        ]
    )
    fitness2, metrics2 = race.observe(scores2, finalists, pop=8)
    assert metrics2["champ_swapped"] == 0
    assert metrics2["champ_age"] == 2
    assert int(np.argmax(fitness2)) == 0


def test_paired_race_swaps_and_resets_after_cumulative_evidence():
    race = PairedRace(elites=3, min_swap_worlds=8, champ_se_gate=2.0)
    finalists = np.array([0, 1, 2, 7, 8], dtype=np.int64)
    # Screened child 7 beats champ steadily over two batches of 4 worlds.
    batch1 = np.column_stack(
        [
            np.zeros(4),
            np.full(4, -0.05),
            np.full(4, -0.10),
            np.array([0.20, 0.25, 0.18, 0.22]),
            np.full(4, -0.20),
        ]
    )
    fitness1, m1 = race.observe(batch1, finalists, pop=12)
    assert m1["champ_swapped"] == 0
    elites1 = list(np.argsort(-fitness1, kind="stable")[:3])
    assert elites1[0] == 0
    assert 7 in elites1[1:]

    # Remap finalists to follow new elite order [0, 7, 1].
    remapped = np.array([elites1[0], elites1[1], elites1[2], 9, 10], dtype=np.int64)
    batch2 = np.column_stack(
        [
            np.zeros(4),
            np.array([0.19, 0.24, 0.21, 0.23]),
            np.full(4, -0.05),
            np.full(4, -0.30),
            np.full(4, -0.30),
        ]
    )
    fitness2, m2 = race.observe(batch2, remapped, pop=12)
    assert m2["champ_swapped"] == 1
    assert m2["champ_age"] == 1
    assert m2["race_best_n"] == 8
    assert m2["race_best_t"] > 2.0
    elites2 = list(np.argsort(-fitness2, kind="stable")[:3])
    assert elites2[0] == 7
    assert race.stats == [(0, 0.0, 0.0), (0, 0.0, 0.0)]


def test_paired_race_retains_steady_contender_over_noisy_newcomer():
    race = PairedRace(elites=5, min_swap_worlds=96, champ_se_gate=2.5)
    # Build up steady evidence (n=20) on contender 1 while leaving slots 2..4 weak.
    finalists = np.array([0, 1, 2, 3, 4, 8, 9], dtype=np.int64)
    steady = np.column_stack(
        [
            np.zeros(20),
            np.full(20, 0.10) + np.tile([0.15, -0.15], 10),
            np.full(20, -0.10),
            np.full(20, -0.15),
            np.full(20, -0.20),
            np.full(20, -0.25),
            np.full(20, -0.30),
        ]
    )
    race.observe(steady, finalists, pop=12)
    # Newcomer 11 gets an absurdly lucky 4-world mean (+0.50 with small SE) so even its LCB beats 1's;
    # proven slot retention by sample count (n=24 > n=4) must still keep steady contender 1 alive.
    noisy = np.array(
        [
            [0.0, 0.10, -0.2, -0.2, -0.2, -0.3, 0.52],
            [0.0, 0.10, -0.2, -0.2, -0.2, -0.3, 0.48],
            [0.0, 0.10, -0.2, -0.2, -0.2, -0.3, 0.51],
            [0.0, 0.10, -0.2, -0.2, -0.2, -0.3, 0.49],
        ]
    )
    remapped = np.array([0, 1, 2, 3, 4, 10, 11], dtype=np.int64)
    fitness, metrics = race.observe(noisy, remapped, pop=12)
    assert metrics["champ_swapped"] == 0
    elites = list(np.argsort(-fitness, kind="stable")[:5])
    # Slot 0 stays champ, slot 1 retains steady contender 1 by sample count, newcomer 11 still gets an explorer slot.
    assert elites[0] == 0
    assert elites[1] == 1
    assert 11 in elites[1:]


def test_paired_race_fast_track_swaps_on_overwhelming_evidence():
    race = PairedRace(elites=3, min_swap_worlds=96, champ_se_gate=2.5)
    finalists = np.array([0, 1, 2, 7, 8], dtype=np.int64)
    scores = np.column_stack(
        [
            np.zeros(16),
            np.full(16, 0.5) + np.tile([0.02, -0.02], 8),
            np.full(16, -0.1),
            np.full(16, -0.2),
            np.full(16, -0.3),
        ]
    )
    fitness, metrics = race.observe(scores, finalists, pop=10)
    assert metrics["champ_swapped"] == 1
    assert metrics["race_best_n"] == 16
    assert metrics["race_best_t"] > 4.5
    assert int(np.argmax(fitness)) == 1


def test_paired_race_keeps_all_selected_challengers_ahead_of_the_rest():
    """A race with 101 elites must give the last challenger priority over the rejected genome in slot 1."""
    race = PairedRace(elites=101)
    scores = np.tile(np.arange(102), (4, 1))
    fitness, _ = race.observe(scores, np.arange(102), pop=102)
    order = np.argsort(-fitness, kind="stable")
    assert order[:101].tolist() == [0, *range(101, 1, -1)]


def test_paired_race_validation():
    with pytest.raises(ValueError, match="min_swap_worlds"):
        PairedRace(elites=2, min_swap_worlds=0)
    with pytest.raises(ValueError, match="champ_se_gate"):
        PairedRace(elites=2, champ_se_gate=-0.1)
    race = PairedRace(elites=2)
    with pytest.raises(ValueError, match="Expected scores"):
        race.observe(np.zeros((4, 2)), np.array([0, 1]), pop=8)
