"""Keep the training color distinct from each agent's own recognition, estimates and memory."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import checkpoint, evolve, memory, rollout, search, templates
from evolutionary_neural_networks.scenarios.foraging.benchmark import Ecosystem
from evolutionary_neural_networks.scenarios.stage_common import train_worlds


def test_pool_gives_each_body_one_vote_including_missing_and_opposing_observations():
    colors = torch.zeros(4, 2, 3)
    colors[:3, 0] = torch.tensor([1.0, 0.25, 0.0])
    colors[1, 0, 1] += 0.02
    colors[:, 1, 2] = 1
    effects = torch.tensor([[-100.0, 300.0], [-10.0, -10.0], [-6.0, 15.0], [0.0, -100.0]])
    prior = templates.pool([(colors[:1], effects[:1]), (colors[1:], effects[1:])])
    torch.testing.assert_close(prior[:3], colors[0, 0])
    torch.testing.assert_close(prior[3], 10 * (effects[:, 0] / 10).tanh().mean())
    torch.testing.assert_close(prior, templates.pool([(colors, effects)]))
    assert templates.pool([(colors, torch.zeros_like(effects))]).eq(0).all()


def test_only_the_weaker_camera_query_can_change_and_personal_evidence_overrides_it():
    table = memory.start(torch.zeros(2, 2))
    table.cues[1:, :2, :3] = torch.eye(3)[:2]
    table.last[1:, :2] = torch.tensor([1, 2])
    table.outcomes[1:, :2, 0, 0] = 1
    table.outcomes[1:, :2, 0, 1] = torch.tensor([[7, 2], [5, -6], [-3, 1]])
    # The last agent has experienced the inherited hue and estimated no energy change.
    table.cues[3, 2, :3] = torch.tensor([0.02, 0, 1])
    table.last[3, 2] = 3
    pristine = tuple(t.clone() for t in table)
    original, values = templates.retrieve(table)
    prior = torch.tensor([0.0, 0.0, 1.0, -5.0])
    colors, effects = templates.retrieve(table, prior)
    torch.testing.assert_close(colors[:, 0], original[:, 0])
    torch.testing.assert_close(colors[:2, 1], prior[:3].expand(2, -1))
    torch.testing.assert_close(colors[2:], original[2:])
    torch.testing.assert_close(effects[:, 0], values[:, 0])
    assert effects[:, 1].tolist() == [-5, -5, 5, 1]
    torch.testing.assert_close(tuple(table), pristine)


def test_calibration_uses_only_training_worlds_and_saves_the_estimate(tmp_path):
    flags = "--blocks sight --camera-prior --duration 8 --interval 3 --worlds 2 --eval-worlds 1"
    args = evolve.options(["--start", str(tmp_path), "--out", "unused", *flags.split()])
    base = evolve.prepare(checkpoint.initialize(441), args)
    model = evolve.calibrate(args, base)
    assert model.camera_prior is not None and base.camera_prior is None
    args.eval_worlds = 17
    other = evolve.calibrate(args, base)
    torch.testing.assert_close(model.camera_prior, other.camera_prior, atol=0, rtol=0)
    agent = search.policy(model, search.parameters(model))
    folder = tmp_path / "trained"
    checkpoint.save(folder, agent, 0)
    inherited = checkpoint.initialize(599, folder)
    torch.testing.assert_close(inherited.camera_prior, model.camera_prior)
    assert evolve.calibrate(args, inherited) is inherited
    with np.load(folder / "values.npz") as data:
        values = dict(data)
    values["camera_prior"] = np.ones(4) * 1.5
    np.savez(folder / "values.npz", **values)
    with pytest.raises(ValueError, match="camera prior"):
        checkpoint.initialize(599, folder)


def test_reloaded_color_reaches_the_camera_of_each_body_at_birth(tmp_path, monkeypatch):
    args = evolve.options(["--start", str(tmp_path), "--out", "unused", "--blocks", "sight"])
    base = evolve.prepare(checkpoint.initialize(71), args)
    prior = torch.tensor([0.25, 1.0, 0.125, -4.0])
    agent = replace(search.policy(base, search.parameters(base)), camera_prior=prior)
    checkpoint.save(tmp_path / "color", agent, 0)
    loaded = checkpoint.initialize(19, tmp_path / "color")
    observed = []
    query = rollout.camera_query

    def record(*args, **kwargs):
        observed.append(args[-1].clone())
        return query(*args, **kwargs)

    monkeypatch.setattr(rollout, "camera_query", record)
    pairs = train_worlds(94, 0, 3, 0, evolve.TRAIN_SEED_MOD)
    next(Ecosystem(3, 2, 0.0).episodes(loaded, pairs, 0.08, False))
    assert observed[0].shape == (3, 2, 2, 3)
    assert observed[0][:, :, 0].eq(0).all()
    torch.testing.assert_close(observed[0][:, :, 1], prior[:3].expand(3, 2, 3))


def test_camera_required_and_legacy_checkpoints_stay_unchanged(tmp_path):
    args = evolve.options(["--start", str(tmp_path), "--out", "unused"])
    agent = evolve.prepare(checkpoint.initialize(3), args)
    assert evolve.calibrate(args, agent) is agent
    args.camera_prior = True
    with pytest.raises(ValueError, match="sight"):
        evolve.calibrate(args, agent)
    invalid = replace(agent, camera_prior=torch.ones(4))
    checkpoint.save(tmp_path / "invalid", invalid, 0)
    with pytest.raises(ValueError, match="camera responses"):
        checkpoint.initialize(7, tmp_path / "invalid")
