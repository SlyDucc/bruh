"""Check archive sampling, paired selection, disjoint maps and the recorded two-body holdout."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import (
    checkpoint,
    climate,
    credit,
    diversity,
    lineage,
    search,
    seasonal,
    wind,
)
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.viewer import joint, joint_catalog


def _parent():
    agent = checkpoint.initialize(37)
    return replace(
        agent,
        lifetime_rate=0.56,
        voice=Voice(torch.zeros(WIDTH)),
        feedback=torch.zeros(search.BASE - WIDTH),
        credit_rule=credit.initial(agent.weights),
    )


def test_paired_margin_rejects_a_lucky_outlier_and_prefers_consistent_improvement():
    reserve = np.array([[12, 12, 13], [25, 25, 26], [35, 62, 36]], dtype=float)
    assert diversity.paired_winner(reserve, 0)[0] == 1
    index, gains = diversity.paired_winner(reserve, 1.5)
    assert index == 2 and gains[1] < 0
    assert diversity.paired_winner(reserve[:, :2], 1.5)[0] == 0


def test_archive_counts_completed_terrain_changes_on_the_panel_only():
    edits = np.zeros((3, 2, 4, 2, 5), dtype=np.int32)
    targets = np.zeros((*edits.shape[:-1], 4), dtype=np.int32)
    names = compile_catalog().names
    edits[..., -1] = names.index("clay")
    edits[0, ..., 1] = 1
    edits[1, 0, :3, 0, 1] = 1
    edits[2, 1, :, 1, 0] = 1
    targets[2, 1, :, 1, 3] = names.index("soil")
    edits[1, 1, :, 1, 0] = 1
    targets[1, 1, :, 1, 3] = names.index("plant")
    keys = diversity.niches(dict(edits=edits, target=targets), 1)
    assert keys == [(0, 2), (3, 0)]


def test_archive_parent_changes_the_children_without_changing_the_reference_or_reset():
    parent = _parent()
    parent = replace(parent, wind_weights=torch.zeros(wind.width(parent.brain.config.projection_width)))
    family = lineage.Family.sample(parent, 19, 3)
    archive = diversity.Archive()
    archive.update(family, 1, [(1, 0), (1, 0), (1, 0)], [20.0, 29.0, 22.0])
    donor, _ = archive.parent(np.random.default_rng(177))
    assert donor.index == 1
    challengers = lineage.Family.sample(donor.agent, 331, 2)
    group = challengers.with_reference(parent)
    trial = climate.Trial(climate.Climate(8), years=1)
    data = lineage.simulate(group, trial, 30, 2, panel=(76, 1), record=True)
    assert data["seeds"].tolist() == [30, 31, 76]
    for index, agent in enumerate((parent, challengers.member(1))):
        separate = climate.collect(agent, trial, 30, 2, record=True, detail=False)
        for key in ("track", "actions", "target", "edits", "heat"):
            np.testing.assert_array_equal(data[key][:2, index], separate[key])
        np.testing.assert_array_equal(
            data["track"][:2, index], climate.collect(agent, trial, 30, 2, detail=False)["track"]
        )


def test_fresh_archive_rechecks_unmutated_donor_and_fits_original_budget():
    parent = _parent()
    parent = replace(parent, wind_weights=torch.zeros(wind.width(parent.brain.config.projection_width)))
    family = lineage.Family.sample(parent, 19, 2)
    archive = diversity.Archive()
    key = (0, 1, 0)
    archive.refresh(family, 1, [key, key], np.array([[10.0, 11.0], [10.0, 11.0]]))
    donor = archive.entries[key].agent
    args = seasonal.parse_args("--start a --out b --fresh-archive --children 2".split())
    group, seed, source = seasonal._offspring(parent, archive, 2, np.random.default_rng(3), args)
    assert source == dict(bins=key, generation=1, index=1)
    expected = lineage.Family.sample(donor, seed, 3)
    trial = climate.Trial(climate.Climate(8), habitat="wind_plain", years=1)
    data = lineage.simulate(group, trial, 10, 2, record=True)
    assert data["track"].shape[:2] == (2, 3)
    for index, agent in enumerate((parent, donor, expected.member(1))):
        alone = climate.collect(agent, trial, 10, 2, record=True, detail=False)
        for name in ("track", "actions", "target", "edits", "heat"):
            np.testing.assert_array_equal(data[name][:, index], alone[name])


@pytest.mark.parametrize("option", ["--archive-start", "--validation-start", "--holdout-start"])
def test_trainer_rejects_overlap_before_allocating_worlds(option):
    with pytest.raises(SystemExit):
        seasonal.parse_args(["--start", "agent", "--out", "run", option, "810001"])


@pytest.mark.parametrize("continuous", [False, True])
def test_training_selects_by_validation_and_records_a_viewable_holdout(tmp_path, continuous):
    source, out = tmp_path / "source", tmp_path / "out"
    checkpoint.save(source, replace(_parent(), credit_rule=None), 27)
    argv = [
        "--start",
        str(source),
        "--out",
        str(out),
        "--worlds",
        "2",
        "--archive-worlds",
        "1",
        "--children",
        "1",
        "--generations",
        "2",
        "--every",
        "2",
        "--period",
        "4",
        "--habitat",
        "forest,highlands",
        "--years",
        "1",
        "--validation",
        "1",
        "--holdout",
        "2",
    ]
    if continuous:
        argv.append("--continuous")
    args = seasonal.parse_args(argv)
    result = seasonal.fit(args, argv)
    scores = json.loads((out / "validation.json").read_text())
    assert result["best"] == max(scores, key=lambda s: s["reserve"])
    log = [json.loads(row) for row in (out / "history.jsonl").read_text().splitlines()]
    assert [row["trace"]["seed"] for row in log] == [810000, 810002]
    assert log[0]["source"] is None and log[1]["source"]["generation"] == 1
    winner = out / "winner"
    loaded = checkpoint.initialize(0, winner)
    assert loaded.credit_rule is not None
    assert loaded.wind_weights is not None
    assert (loaded.steering is not None) == continuous
    item = joint_catalog.describe(winner)
    assert item["options"]["motion_model"] == ("capsule-v1" if continuous else None)
    assert item["generation"] == result["best"]["generation"] and "batch" not in item
    assert item["world_seeds"] == [860000, 860001] and item["preview_type"] == "recorded"
    assert item["world_habitats"] == ["forest", "highlands"]
    replay = joint.load(item, 1)
    replay.reset_state()
    for _ in range(replay.limit):
        replay.step_once()
    assert replay.status()["step"] == 4
    panel = json.loads(replay.state(-1)[1])["foraging"]["heat"]
    assert len(panel["relative"]) == 2
    for air, body in zip(panel["relative"], panel["bodies"], strict=True):
        assert air[2] == body["wind_speed"]
        assert np.hypot(*air[:2]) == pytest.approx(air[2])
    if continuous:
        manifest = winner / "seasonal" / "manifest.json"
        invalid = dict(json.loads(manifest.read_text()), motion_model="unknown")
        manifest.write_text(json.dumps(invalid))
        assert "motion model" in joint_catalog.describe(winner)["playback_error"]
        with pytest.raises(ValueError, match="motion model changed"):
            joint.load(item, 1)


def _scripted(monkeypatch, tmp_path, reserves):
    """Replace the rollout by fixed after-energy values, [maps, siblings], with every second agent dead."""
    args = seasonal.parse_args(["--start", "a", "--out", str(tmp_path), "--worlds", "2", "--archive-worlds", "2"])
    trial = climate.Trial(climate.Climate(4), years=1)
    track = np.zeros((4, 3, 4, 2, len(climate.FIELDS)), dtype=np.float32)
    track[..., 3] = track[..., 9] = np.asarray(reserves)[:, :, None, None]
    track[..., 5] = 1
    track[..., 0, 11] = 1
    edits = np.zeros((4, 3, 4, 2, 5), dtype=np.int32)
    data = dict(track=track, edits=edits, target=np.zeros((4, 3, 4, 2, 4), dtype=np.int32), seeds=np.arange(4))
    monkeypatch.setattr(lineage, "simulate", lambda *_, **__: data)
    monkeypatch.setattr(args, "children", 2)
    return args, trial, track


def test_selection_uses_fresh_maps_and_the_archive_uses_its_panel(monkeypatch, tmp_path):
    # Child 1 leads on the fresh maps. Child 2 leads on the panel by a wide margin.
    args, trial, _ = _scripted(monkeypatch, tmp_path, [[10, 20, 9], [10, 21, 9], [10, 9, 90], [10, 9, 91]])
    parent, archive = _parent(), diversity.Archive()
    chosen = seasonal._generation(parent, archive, trial, 1, np.random.default_rng(3), args)
    row = json.loads((tmp_path / "history.jsonl").read_text())
    capacity = trial.ecosystem().config.body.max_energy
    assert row["winner"] == 1 and not torch.equal(chosen.credit_rule, parent.credit_rule)
    np.testing.assert_allclose(row["mean"], np.array([10, 20.5, 9]) * 50 / capacity)
    (entry,) = archive.entries.values()
    assert entry.index == 2 and entry.reserve == pytest.approx(90.5 * 50 / capacity)


def test_training_ranks_only_the_scoring_interval(monkeypatch, tmp_path):
    # Child 1 leads over the whole life. Child 2 leads in the last two steps.
    args, trial, track = _scripted(monkeypatch, tmp_path, [[10, 90, 20]] * 4)
    track[:, 1, 2:, :, 9] = track[:, 1, 2:, :, 3] = 5
    args.score_from = 2
    seasonal._generation(_parent(), diversity.Archive(), trial, 1, np.random.default_rng(3), args)
    assert json.loads((tmp_path / "history.jsonl").read_text())["winner"] == 2


def test_the_best_validated_checkpoint_plays_the_holdout(monkeypatch, tmp_path):
    source, out = tmp_path / "source", tmp_path / "out"
    checkpoint.save(source, _parent(), 27)
    args = seasonal.parse_args(["--start", str(source), "--out", str(out), "--generations", "2", "--every", "1"])
    args.score_from = 5
    scores = {0: 10.0, 1: 30.0, 2: 20.0}
    played = []

    def record(path, agent, generation, trial, first, count, *, score_from):
        assert score_from == 5
        checkpoint.save(path, agent, generation)
        played.append((path.name, generation, first))
        return dict(generation=generation, reserve=-scores[generation], selection_reserve=scores[generation])

    monkeypatch.setattr(seasonal, "_generation", lambda agent, *_: agent)
    monkeypatch.setattr(seasonal.seasonal_evaluation, "record", record)
    assert seasonal.fit(args)["best"]["generation"] == 1
    assert played[-1] == ("winner", 1, args.holdout_start)


def test_recorded_edits_keep_digs_and_placements_apart():
    trial = climate.Trial(climate.Climate(40), years=1, explore=1)
    data = climate.collect(_parent(), trial, 30, 4, detail=False, record=True)
    verb = data["actions"][..., 7:].argmax(-1)
    # The command lists pick up, place and dig as choices 2 to 4.
    dug, placed = (data["edits"][..., i] > 0 for i in (0, 1))
    assert dug.any() and placed.any()
    assert (verb[dug] == 4).all() and (verb[placed] == 3).all()
