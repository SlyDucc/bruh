"""Check seasonal lifespan selection, gradual exposure, personal memory and continuous recorded lives."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import (
    checkpoint,
    confirmation,
    credit,
    diversity,
    handling,
    online,
    search,
    seasonal,
    survival,
)
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice
from evolutionary_neural_networks.scenarios.stage_common import world_sequence
from evolutionary_neural_networks.scenarios.world.rollout import cuda_kernel
from evolutionary_neural_networks.viewer import joint, joint_catalog

ARGS = "--start a --out b --survival --side 16 --period 32 --harvest-every 4 --outcrop-cover 1".split()


def _opening(trial):
    return next(trial.ecosystem().worlds(checkpoint.initialize(42), world_sequence(452, 3)))


def test_survival_starts_with_voluntary_heat_and_respects_overrides():
    ordinary = seasonal.parse_args(ARGS[:4])
    assert (ordinary.low, ordinary.max_active, ordinary.max_shiver) == (-30, 0.0, 0.5)
    survival_args = seasonal.parse_args(ARGS)
    assert (survival_args.low, survival_args.max_active, survival_args.max_shiver) == (-25, 0.2, 0.25)
    override = seasonal.parse_args([*ARGS, "--low", "-18", "--max-active", "0", "--max-shiver", "0.4"])
    assert (override.low, override.max_active, override.max_shiver) == (-18, 0, 0.4)


def test_shelves_thin_without_moving_native_food_and_warm_harvest_uses_free_ground():
    trial = seasonal._trial(seasonal.parse_args(ARGS))
    assert trial.crop_range is None
    state, seeds, chem, _ = _opening(trial)
    material = state.cells.material
    rock, air = (chem.names.index(name) for name in ("rock", "air"))
    exposed = _opening(replace(trial, outcrop_cover=0))[0].cells.material
    delta = exposed != material
    assert delta.any() and (exposed[delta] == air).all() and (material[delta] == rock).all()
    partial = _opening(replace(trial, outcrop_cover=0.5))[0].cells.material
    assert (material[partial != exposed] == partial[partial != exposed]).all()
    np.testing.assert_array_equal(material, _opening(trial)[0].cells.material)
    harvest = trial.harvest(trial.ecosystem(), state.cells, chem, seeds)
    assert (harvest.dates[:, 3:5] == -1).all()
    assert (harvest.dates[:, 11:13] == -1).all()
    for step in (2, 14, 18, 30, 34, 46, 50, 62):
        added = harvest.additions(state.replace(step=state.step + step))
        count = 0 if step % 32 in (14, 18) else 2
        assert added.flatten(1).sum(1).tolist() == [count] * 3
        assert (material[added] == air).all()
        assert not added[:, :, :3].any() and not added[:, :, 4:].any()


def test_screen_and_confirmation_prefer_longer_lives_even_at_lower_reserve(tmp_path):
    args = seasonal.parse_args([*ARGS, "--worlds", "2", "--confirmation-batches", "2", "--out", str(tmp_path)])
    track = np.zeros((2, 2, 8, 2, 17))
    track[:, 0, :4, :, 11] = 1
    track[:, 0, :, :, 9] = 75
    track[:, 1, :, :, 11] = 1
    track[:, 1, :, :, 9] = 10
    track[:, 1, 6:, 1, 11] = 0
    np.testing.assert_array_equal(survival.lifespan(track), [[50, 87.5]] * 2)
    stream = online.Stream(args)
    trial = seasonal._trial(args)

    class Family:
        action = (0, 1)

        def member(self, index):
            return index

    for generation in range(1, 4):
        data = {"track": track, "seeds": np.arange(2) + 2 * generation}
        winner, margins, reserve, _, row = seasonal._selection(data, trial, args, Family(), generation, stream)
        assert winner == int(generation == 3)
        assert margins[1] > 0 and reserve[0, 0] > reserve[0, 1]
        assert row["lifespan_pct"] == [50, 87.5]
    assert row["confirmation"]["event"] == "promoted"
    assert row["confirmation"]["gain"] == 37.5
    records = [json.loads(line) for line in stream.scores.path.read_text().splitlines()]
    assert [r["lifespan_pct"] for r in records] == [50] * 6


def test_horizon_advances_only_after_survival_and_retires_old_contests():
    args = seasonal.parse_args(ARGS)
    trial, stream, archive = seasonal._trial(args), online.Stream(args), diversity.Archive()
    agent = checkpoint.initialize(22)
    archive.entries[(0,)] = diversity.Elite(agent, 7, 1, 55)
    stream.contest.pending = confirmation.Nominee(agent, 7, 1, 1)
    assert survival.advance(trial, {"survival": 0.39}, args, archive, stream) is trial
    assert archive.entries and stream.contest.pending is not None
    for years, cover in zip((4, 8, 16, 16), (2 / 3, 1 / 3, 0, 0), strict=True):
        trial = survival.advance(trial, {"survival": 0.4}, args, archive, stream)
        assert trial.years == years and trial.outcrop_cover == pytest.approx(cover)
        assert not archive.entries and stream.contest.pending is None


@pytest.mark.parametrize("option", ["--max-years 1", "--advance-at 0", "--score-from 3", "--habitat forest"])
def test_invalid_progressions_fail_before_training(option):
    with pytest.raises(SystemExit):
        seasonal.parse_args([*ARGS, *option.split()])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.slow)])
def test_private_events_decay_and_follow_displacement_without_access_to_other_bodies(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    with torch.no_grad(), torch.device(device):
        _check_memory(device)


def _check_memory(device):
    remember, read = handling._remember, handling.features
    if device == "cuda":
        remember, read = cuda_kernel(remember), cuda_kernel(read)
    energy = torch.zeros((1, 2))
    history = handling.start(energy, extended=True)
    moved = torch.tensor([[[0, 0, 1], [0, 0, -1]]])
    alive = torch.ones_like(energy, dtype=torch.bool)
    released = torch.tensor([[True, False]])
    gain = torch.tensor([[12.0, -1.0]])
    calmer = torch.tensor([[0.0, 3.0]])
    first = remember(history, moved, released, moved, alive, gain, energy, calmer)
    later = remember(first, moved, ~alive, moved, alive, energy, energy, energy)
    features = read(later, torch.zeros_like(energy), None)
    assert features.shape == (1, 2, handling.EXTENDED)
    assert features[0, 0, :3].tolist() == [0, 0, 0]
    assert features[0, 0, 5:8].tolist() == [0, 0, -1]
    assert features[0, 1, -6:-3].tolist() == [0, 0, 1]
    assert not features[0, 0, 11:].any() and not features[0, 1, :-6].any()
    assert later[0, 0, 8] < first[0, 0, 8]
    assert torch.equal(later, remember(later, moved, alive, moved, ~alive, gain, gain, gain))


def test_slow_trace_preserves_immediate_credit_and_keeps_a_distant_choice():
    rule = credit.extend(credit.initial(torch.empty(0), "energy"))
    trace = credit.start(torch.zeros(1, 2), rule).eligibility
    context = torch.ones((2, credit.FEATURES + credit.AIR))
    active = torch.zeros(trace.shape[:2], dtype=torch.bool)
    active[0, 1] = True
    retain = rule[1].sigmoid()
    trace, effect = credit._eligibility(trace, context, active, retain, rule)
    torch.testing.assert_close(effect[0, 1], context[0])
    for _ in range(160):
        trace, effect = credit._eligibility(trace, context, torch.zeros_like(active), retain, rule)
    assert effect[0, 1, 0] > 0.1 and not effect[1].any()
    assert trace[0, 1, 0] < 0.001
    assert torch.equal(credit.extend(rule), rule)


def test_two_year_stream_retains_feedback_and_replays_new_terrain(tmp_path):
    source, out = tmp_path / "source", tmp_path / "out"
    parent = checkpoint.initialize(37)
    agent = replace(
        parent, lifetime_rate=0.56, voice=Voice(torch.zeros(WIDTH)), feedback=torch.zeros(search.BASE - WIDTH)
    )
    size = handling.width(agent.brain.config.projection_width)
    checkpoint.save(source, replace(agent, handling_weights=torch.arange(size).float() / size), 42)
    argv = [
        *ARGS,
        "--start",
        str(source),
        "--out",
        str(out),
        "--period",
        "8",
        "--wind-turn-steps",
        "2",
        "--years",
        "1",
        "--max-years",
        "2",
        "--every",
        "1",
        "--generations",
        "2",
        "--children",
        "2",
        "--worlds",
        "2",
        "--validation",
        "2",
        "--holdout",
        "2",
        "--continuous",
        "--context-mutation",
        "--confirmation-batches",
        "0",
    ]
    args = seasonal.parse_args(argv)
    assert args.continual and args.native_food
    founder = seasonal._founder(args)
    matrix = founder.handling_weights.view(-1, handling.EXTENDED)
    torch.testing.assert_close(matrix[:, :5].flatten(), torch.arange(size).float() / size)
    assert not matrix[:, 5:].any()
    result = seasonal.fit(args, argv)
    assert result["online_final"]["online_maps"] == 12
    rows = [json.loads(row) for row in (out / "history.jsonl").read_text().splitlines()]
    assert [r["years"] for r in rows] == [1, 2]
    assert all(r["lifespan_pct"] == [100.0] * 3 for r in rows)
    final = checkpoint.initialize(0, out / "final/after")
    assert final.credit_rule.shape[-1] == credit.LONG_WIDTH
    resumed = seasonal._founder(seasonal.parse_args([*argv, "--start", str(out / "final/after")]))
    assert torch.equal(resumed.credit_rule, final.credit_rule)
    assert torch.equal(resumed.handling_weights, final.handling_weights)
    for path, steps in (("g0000", 8), ("final", 16)):
        folder = out / path / "seasonal"
        meta = json.loads((folder / "manifest.json").read_text())
        assert meta["settings"]["climate"]["wind_turn_steps"] == 2
        assert meta["neighbor_faces"] == ["-x", "+x", "-z", "+z", "above", "below", "two_above"]
        with np.load(folder / "live.npz") as tape:
            assert tape["neighbors"].shape == (2, steps, 2, 7)
        for winter in meta["summary"]["winters"]:
            counts = winter["enclosure"]
            assert sum(counts["open_top_steps"] + counts["roofed_steps"]) == winter["live_steps"]
        replay = joint.load(joint_catalog.describe(out / path), 0)
        replay.reset_state()
        for _ in range(steps):
            replay.step_once()
        assert replay.status()["step"] == steps
