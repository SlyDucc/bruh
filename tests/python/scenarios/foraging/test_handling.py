"""Check private release displacement, neutral expansion, inherited responses and preview loading."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import (
    checkpoint,
    climate,
    credit,
    diversity,
    handling,
    lineage,
    mobility,
    partners,
    search,
    seasonal,
    seasonal_evaluation,
    variation,
)
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice
from evolutionary_neural_networks.sim_adapter.fields import POSE_WIDTH
from evolutionary_neural_networks.viewer import joint, joint_catalog


def _parent():
    agent = checkpoint.initialize(37)
    return replace(
        agent,
        lifetime_rate=0.56,
        voice=Voice(torch.zeros(WIDTH)),
        feedback=torch.zeros(search.BASE - WIDTH),
    )


def test_only_live_releases_write_and_subsequent_displacements_move_the_memory():
    initial = handling.start(torch.ones(2, 2))
    facing = torch.tensor([[0, 1], [2, 3]])
    alive = torch.tensor([[True, True], [False, True]])
    released = torch.tensor([[True, False], [True, True]])
    moved = torch.ones(2, 2, 3, dtype=torch.int32)
    offset = torch.tensor([[[1, 0, 0], [1, 0, 0]], [[1, 0, 0], [0, 1, 0]]])
    first = handling.learn(initial, moved, released, offset, alive)
    assert not initial.any()
    features = handling.describe(first, facing, None)
    assert not features[~(alive & released)].any()
    torch.testing.assert_close(features[0, 0], torch.tensor([1, 0, 0, 0.8, 1]))
    torch.testing.assert_close(features[1, 1], torch.tensor([0, 1, 0, 0.8, 1]))
    # Later movement keeps the previous release through any pickup or failed attempt.
    alive[1, 1] = False
    second = handling.learn(first, moved, torch.zeros_like(released), offset * 99, alive)
    assert second[0, 0].tolist() == [0, -1, -1, 2]
    assert torch.equal(second[1, 1], first[1, 1])
    assert not second[0, 1].any()
    third = handling.learn(second, moved, released, -offset, alive)
    assert third[0, 0].tolist() == [-1, 0, 0, 1]


def test_body_frame_tracks_facing_fractional_motion_and_independent_aim():
    history = torch.tensor([[[1.0, 0, 0, 1], [0, 0, 1, 2], [0, 0, 0, 0]]])
    facing = torch.tensor([[1, 0, 0]])
    pose = torch.zeros(1, 3, POSE_WIDTH)
    pose[0, 0, 0] = 0.25
    pose[0, 1, 6] = 0.5
    pose[0, 2, 0] = -0.1
    seen = handling.describe(history, facing, pose)
    torch.testing.assert_close(seen[0, 0], torch.tensor([0, 0, -0.75, 4 / 4.75, 1]))
    torch.testing.assert_close(seen[0, 1], torch.tensor([2**-0.5, 0, 2**-0.5, 0.8, 16 / 17]))
    assert not seen[0, 2].any()
    pose[..., 7:9] = 1
    assert torch.equal(seen, handling.describe(history, facing, pose))


@pytest.mark.parametrize("width", [0, 8])
def test_hidden_motion_and_tool_projection_accumulates_independently_per_body(width):
    history = torch.tensor([[[1.0, 0, 0, 1], [0, 1, 0, 1]]])
    facing = torch.zeros(1, 2, dtype=torch.int32)
    params = {"input_bias": torch.ones(1, 2, width)} if width else {}
    original = torch.ones(2, credit.MOTORS), torch.ones(2, credit.TOOLS)
    weights = torch.zeros(2, handling.width(width))
    fresh, scores = handling.project(weights, history, facing, None, params, original)
    assert all(torch.equal(value, fresh[k]) for k, value in params.items())
    assert all(torch.equal(a, b) for a, b in zip(scores, original, strict=True))
    if width:
        weights[0, 0] = 1
    weights[0, width * len(handling.CHANNELS)] = -2
    weights[1, -1] = 2
    adjusted, (motion, tools) = handling.project(weights, history, facing, None, params, original)
    assert motion[:, 0].tolist() == [-1, 1]
    assert tools[:, -1].tolist() == [1, 3]
    if width:
        assert adjusted["input_bias"][0, :, 0].tolist() == [2, 1]
        assert params["input_bias"].eq(1).all()


def test_neutral_expansion_preserves_training_and_recorded_histories(tmp_path):
    checkpoint.save(tmp_path / "parent", _parent(), 0)
    args = ["--start", str(tmp_path / "parent"), "--out", str(tmp_path / "run"), "--place-memory", "--continuous"]
    old = seasonal._founder(seasonal.parse_args(args))
    new = seasonal._founder(seasonal.parse_args([*args, "--handling-memory"]))
    assert old.handling_weights is None and not new.handling_weights.any()
    trial = climate.Trial(climate.Climate(8), years=1, habitat="wind_plain")
    with torch.no_grad():
        previous = climate.collect(old, trial, 4201, 2, record=True, detail=False)
        expanded = climate.collect(new, trial, 4201, 2, record=True, detail=False)
        trained = lineage.simulate(lineage.Family.sample(new, 418, 1), trial, 4201, 2)
    for key, values in previous.items():
        np.testing.assert_array_equal(expanded[key], values, err_msg=key)
    np.testing.assert_array_equal(trained["track"][:, 0], previous["track"])


def test_inheritance_pairing_and_context_draws_include_the_release_sensor():
    old = _parent()
    size = handling.width(old.brain.config.projection_width)
    parent = replace(old, handling_weights=torch.zeros(size))
    family = lineage.Family.sample(parent, 110, 4, context_mutation=0.5)
    assert not family.handling[0].any()
    child = family.member(2)
    assert child.handling_weights.any()
    assert torch.equal(child.handling_weights, family.handling[2])
    reference = family.with_reference(child, keep_parent=True)
    rows, _ = reference.broadcast(2, 2)
    assert torch.equal(rows.handling_weights, reference.handling.repeat(2, 1).repeat_interleave(2, dim=0))
    other = replace(parent, handling_weights=child.handling_weights)
    pair = partners.expand(partners.pair(parent, other), 3)
    assert torch.equal(pair.handling_weights, torch.stack([parent.handling_weights, child.handling_weights] * 3))
    with pytest.raises(ValueError, match="handling_weights"):
        partners.pair(parent, old)
    rng = np.random.default_rng(29)
    release = np.zeros(size, dtype=np.float32)
    for _ in range(64):
        variation.draw(parent.policy.layout, np.zeros_like(parent.weights), None, None, rng, 0.1, release=release)
    assert release.any()


def test_checkpoint_resume_and_viewer_require_the_right_projection_width(tmp_path):
    agent = _parent()
    size = handling.width(agent.brain.config.projection_width)
    agent = replace(agent, handling_weights=torch.linspace(-0.8, 0.3, size))
    path = tmp_path / "g0001"
    checkpoint.save(path, agent, 1)
    args = seasonal.parse_args(["--start", str(path), "--out", str(tmp_path / "resume")])
    restored = seasonal._founder(args)
    assert args.handling_memory
    assert torch.equal(restored.handling_weights, agent.handling_weights)
    sim = joint.load(joint_catalog.describe(path), 0)
    sim.reset_state()
    assert not sim._state.brain_carry["handling"].any()
    sim.step_once()
    assert sim.status()["step"] == 1
    with np.load(path / "values.npz") as saved:
        values = dict(saved)
    np.savez(path / "values.npz", **{**values, "handling_weights": np.zeros(size - 1)})
    assert "handling_weights" in joint_catalog.readouts(path / "values.npz")[1]
    with pytest.raises(ValueError, match="handling_weights"):
        checkpoint.initialize(0, path)


def test_solar_heat_draw_changes_only_heating_and_keeps_release_memory_in_the_replay(tmp_path):
    source = tmp_path / "parent"
    checkpoint.save(source, _parent(), 0)
    options = (
        "--period 16 --years 1 --high 30 --solar-peak 0.75 --daylight-period 48 --max-active 0.15 "
        "--children 2 --heat-mutation --handling-memory --inventory-mask --continuous"
    )
    args = seasonal.parse_args(["--start", str(source), "--out", str(tmp_path / "out"), *options.split()])
    parent = seasonal._founder(args)
    parent = replace(parent, handling_weights=torch.linspace(-0.2, 0.2, parent.handling_weights.numel()))
    trial = replace(seasonal._trial(args), explore=1.0, density=0.2)
    with torch.no_grad():
        initial = lineage.simulate(lineage.Family.sample(parent, 182, 1), trial, 45130, 2, capture_inputs=True)
        sample = mobility.Sample()
        sample.refresh(initial["mobility"], initial["track"][..., 5], 2, 38)
        family, _, _ = seasonal._offspring(
            parent, diversity.Archive(), 1, np.random.default_rng(22), args, observations=sample.rows
        )
        assert not torch.equal(family.heating[1], family.heating[0])
        assert torch.equal(family.handling[1], parent.handling_weights)
        assert not torch.equal(family.handling[2], parent.handling_weights)
        batch = lineage.simulate(family, trial, 45130, 6, record=True, capture_inputs=True)
        path = tmp_path / "g0001"
        seasonal_evaluation.record(path, family.member(1), 1, trial, 45130, 6)
    assert torch.equal(checkpoint.initialize(0, path).handling_weights, parent.handling_weights)
    with np.load(path / "seasonal/live.npz") as saved:
        for name in ("track", "solar", "heat", "heating", "edits", "pose", "target", "actions"):
            np.testing.assert_array_equal(batch[name][:, 1], saved["command" if name == "actions" else name])
        assert saved["solar"][..., 1].any()
        assert saved["heating"][..., 0].any()
        assert saved["edits"][..., 1].any()
    replay = joint.load(joint_catalog.describe(path), 5)
    replay.reset_state()
    for _ in range(replay.limit):
        replay.step_once()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.slow)])
def test_focused_responses_share_inputs_and_preserve_live_records(tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    path = tmp_path / "parent"
    checkpoint.save(path, _parent(), 0)
    options = (
        "--period 16 --years 1 --max-active 0.2 --max-shiver 0.25 --inventory-mask --credit-mode energy "
        "--heat-mutation --handling-memory --conditional-actions --mobility-gain recenter --context-mutation 2"
    )
    args = seasonal.parse_args(["--start", str(path), "--out", str(tmp_path / "out"), *options.split()])
    with torch.no_grad(), torch.device(device):
        founder = seasonal._founder(args)
        parent = replace(
            founder,
            mobility_weights=torch.nn.functional.pad(torch.ones(1) * 30, (0, mobility.WIDTH - 1)),
            handling_weights=torch.linspace(-0.2, 0.2, founder.handling_weights.numel()),
            conditional_weights=torch.linspace(0.2, -0.2, founder.conditional_weights.numel()),
        )
        trial = seasonal._trial(args)
        controls = lineage.simulate(lineage.Family.sample(parent, 38, 1), trial, 4212, 3, record=True)
        sample = mobility.Sample()
        sample.refresh(controls["mobility"], controls["track"][..., 5], 3, 56)
        family, _, _ = seasonal._offspring(
            parent, diversity.Archive(), 1, np.random.default_rng(11), args, observations=sample.rows
        )
        for tensor in (family.conditional, family.handling, family.action):
            assert torch.equal(tensor[0], tensor[1]) and torch.equal(tensor[0], tensor[3])
        assert torch.equal(family.heating[0], family.heating[1])
        assert not torch.equal(family.heating[0], family.heating[3])
        assert torch.equal(family.mobility[0], family.mobility[3])
        assert not torch.equal(family.mobility[0], family.mobility[1])
        recorded = climate.collect(parent, trial, 4212, 3, record=True, detail=False)
        for key in ("track", "actions", "pose", "heat", "heating", "edits", "target"):
            np.testing.assert_array_equal(controls[key][:, 0], recorded[key], err_msg=key)
