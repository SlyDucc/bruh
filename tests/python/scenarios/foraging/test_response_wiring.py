"""Check that live decisions use the release memory and the conditional response, and the scale of their draws."""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import (
    checkpoint,
    climate,
    conditional,
    diversity,
    handling,
    lineage,
    mobility,
    search,
    seasonal,
)
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice

OPTIONS = (
    "--start a --out b --side 16 --period 64 --years 1 --habitat valleys --low 15 --handling-memory "
    "--conditional-actions --continuous --mobility-gain"
)


def _setup(*flags, tmp_path):
    parent = replace(
        checkpoint.initialize(37),
        lifetime_rate=0.56,
        voice=Voice(torch.zeros(WIDTH)),
        feedback=torch.zeros(search.BASE - WIDTH),
    )
    checkpoint.save(tmp_path / "parent", parent, 0)
    args = seasonal.parse_args([*OPTIONS.split(), *flags, "--start", str(tmp_path / "parent")])
    return args, seasonal._founder(args), seasonal._trial(args)


@pytest.mark.parametrize("field", ["handling_weights", "conditional_weights"])
def test_nonzero_responses_change_the_issued_actions(field, tmp_path):
    _, agent, trial = _setup(tmp_path=tmp_path)
    trial = replace(trial, density=0.2)
    generator = torch.Generator().manual_seed(4)
    changed = replace(agent, **{field: 4 * torch.randn(len(getattr(agent, field)), generator=generator)})
    with torch.no_grad():
        before, after = (climate.collect(a, trial, 63, 4, record=True, detail=False) for a in (agent, changed))
    assert (before["edits"][..., 1] != 0).any()
    assert (before["actions"] != after["actions"]).any()


def test_live_release_memory_matches_the_recorded_placements(monkeypatch, tmp_path):
    _, agent, trial = _setup(tmp_path=tmp_path)
    trial = replace(trial, explore=1.0, density=0.2)
    worlds, seen, describe = 6, [], handling.describe

    def spy(history, facing, pose):
        features = describe(history, facing, pose)
        seen.append([x.reshape(worlds, 2, -1).numpy().copy() for x in (features, facing, pose)])
        return features

    monkeypatch.setattr(handling, "describe", spy)
    with torch.no_grad():
        data = climate.collect(agent, trial, 63, worlds, record=True, detail=False)
    track, edits, target = data["track"], data["edits"], data["target"]
    poses = np.concatenate((np.zeros_like(data["pose"][:, :1]), data["pose"][:, :-1]), 1)
    checked = 0
    for world, slot in np.ndindex(worlds, 2):
        released = None
        for step in np.flatnonzero(track[world, :, slot, 5]):
            features, facing, _ = (x[world, slot] for x in seen[step])
            expected = np.zeros(5)
            if released is not None:
                pose = poses[world, step, slot]
                x, y, z = released[0] - track[world, step, slot, :3] - pose[:3]
                angle = (facing[0] + pose[6]) * math.pi / 2
                c, s = math.cos(angle), math.sin(angle)
                local = np.array([x * c + z * s, y, z * c - x * s])
                distance = np.linalg.norm(local)
                age = step - released[1]
                expected = np.array([*(local / max(distance, 1)), 4 / (4 + distance), 16 / (15 + age)])
                checked += 1
            np.testing.assert_allclose(features, expected, atol=1e-5)
            if edits[world, step, slot, 1]:
                released = target[world, step, slot, :3], step
    assert checked > 50


def test_an_aim_draw_has_the_same_total_size_as_one_output_draw():
    rng = np.random.default_rng(3)
    sizes = []
    for _ in range(400):
        shift = np.zeros(conditional.WIDTH, dtype=np.float32)
        conditional.perturb(shift, rng, 1.0)
        rows = shift.reshape(2, -1)[:, conditional.FEATURES :].reshape(2, 2, -1)
        aims = np.linalg.norm(rows[..., conditional.KINDS :])
        if aims:
            sizes.append(aims)
    assert 0.8 < np.median(sizes) < 1.3


def test_recenter_keeps_most_stops_when_both_responses_were_pinned_to_zero():
    rows = np.ones((256, mobility.WIDTH), dtype=np.float32)
    rows[:, 1] = np.linspace(0, 1, len(rows))
    weights = torch.zeros(2, mobility.WIDTH)
    weights[:, 0] = -9
    weights[1, 1] = 4
    mobility.recenter(weights, rows, 5)
    gain = np.clip(1 + rows @ weights[1].numpy(), 0, 1)
    assert 0.8 <= (gain == 0).mean() < 1


def test_a_fresh_archive_recheck_never_drops_the_calibrated_heat_draw(tmp_path):
    """The recheck removes the last of three children, so the heat draw has to share the first slot."""
    flags = "--children 3 --fresh-archive --max-active 0.15 --heat-mutation"
    args, agent, _ = _setup(*flags.split(), tmp_path=tmp_path)
    agent = replace(agent, heat_weights=agent.heat_weights + 9)
    archive = diversity.Archive()
    archive.refresh(lineage.Family.sample(agent, 5, 2), 1, [(0,), (0,)], np.array([[10.0, 11.0], [10.0, 11.0]]))
    rows = np.random.default_rng(2).normal(size=(64, mobility.WIDTH)).astype(np.float32)
    kept = 0
    for seed in range(8):
        family, _, _ = seasonal._offspring(agent, archive, 2, np.random.default_rng(seed), args, observations=rows)
        kept += int((family.heating[:, mobility.WIDTH :] == 0).all(-1).sum())
    assert 0 < kept < 8
