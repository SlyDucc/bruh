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


def test_continual_growth_changes_full_brain_mutations_without_altering_the_parent():
    parent = _parent()
    config = parent.brain.config
    base = "--start a --out b --children 6 --context-mutation".split()
    inherited = seasonal.parse_args(base)
    assert inherited.mut_add_neuron is None and inherited.mut_del_neuron is None
    assert seasonal._trial(inherited).hidden_cost == 0
    args = seasonal.parse_args([*base, "--continual"])
    assert args.mut_add_neuron == args.mut_del_neuron == 0.40
    assert seasonal._trial(args).hidden_cost == 0.0025

    def sample(options):
        group, seed, _ = seasonal._offspring(parent, diversity.Archive(), 1, np.random.default_rng(3), options)
        return group, seed

    ordinary, seed = sample(args)
    expected = lineage.Family.sample(parent, seed, 7, context_mutation=4, mut_add_neuron=0.40, mut_del_neuron=0.40)
    assert torch.equal(ordinary.brains["node_mask"], expected.brains["node_mask"])
    closed, _ = sample(seasonal.parse_args([*base, "--continual", "--mut-add-neuron", "0"]))
    override = seasonal.parse_args([*base, "--continual", "--mut-add-neuron", "1", "--mut-del-neuron", "0"])
    opened, _ = sample(override)
    assert parent.brain.config == config
    assert torch.equal(closed.action, opened.action)
    for key, before in parent.genome.items():
        assert torch.equal(opened.brains[key][0], before)
        assert torch.equal(opened.brains[key][1::2], before.expand_as(opened.brains[key][1::2]))
    counts = closed.brains["node_mask"].sum(-1)
    assert (counts <= counts[0]).all()
    assert (opened.brains["node_mask"][2::2].sum(-1) > counts[0]).any()


@pytest.mark.parametrize("rate", ["-0.1", "1.1", "nan", "inf"])
@pytest.mark.parametrize("flag", ["--mut-add-neuron", "--mut-del-neuron"])
def test_seasonal_rejects_invalid_neuron_mutation_probabilities(flag, rate):
    with pytest.raises(SystemExit):
        seasonal.parse_args(["--start", "a", "--out", "b", flag, rate])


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
    assert [row["first"] for row in log] == [810000, 810002]
    assert [(row["trace"]["seed"], row["trace"]["slot"]) for row in log] == [(810000, 0), (810003, 1)]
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


@pytest.mark.parametrize("worlds", [1, 2, 32])
def test_training_trace_visits_each_fresh_map_slot_pair_and_keeps_the_actual_seed(worlds):
    shape = (worlds + 1, 2, 1, 2)
    track = np.zeros((*shape, 17))
    track[..., 5] = 1
    track[:, 1, 0, :, 0] = np.arange(2 * (worlds + 1)).reshape(-1, 2)
    data = {
        "seeds": np.append(np.arange(100, 100 + worlds)[::-1], 999),
        "track": track,
        "edits": np.zeros((*shape, 5)),
        "target": np.zeros((*shape, 4)),
    }
    seen = set()
    expected = {(world, slot) for world in range(worlds) for slot in range(2)}
    for generation in range(1, 4 * worlds + 1):
        trace = seasonal._training_trace(data, 1, generation, worlds)
        world, slot = divmod(trace["route"][0][0], 2)
        assert trace["seed"] == data["seeds"][world]
        assert trace["slot"] == slot
        seen.add((world, slot, generation % 2))
        if generation == 2 * worlds:
            assert {(w, s) for w, s, _ in seen} == expected
    if worlds % 2 == 0:
        assert seen == {(w, s, parity) for w, s in expected for parity in range(2)}
