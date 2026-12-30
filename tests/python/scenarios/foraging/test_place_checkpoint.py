"""Keep optional place readouts intact in saved policies, mixed pairs and viewer previews."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import checkpoint, partners, places, voice
from evolutionary_neural_networks.viewer import joint, joint_catalog


@pytest.fixture(scope="module")
def base():
    return checkpoint.initialize(27)


def _weights():
    return torch.linspace(-1, 1, places.WIDTH)


def test_legacy_policy_and_bare_genome_have_no_place_readout(base, tmp_path):
    folder = tmp_path / "original"
    checkpoint.save(folder, base, 0)
    with np.load(folder / "values.npz") as values:
        assert set(values.files) == {"weights", "active"}
    assert checkpoint.initialize(7, folder).place_weights is None
    assert checkpoint.initialize(7, folder / "body.npz").place_weights is None


def test_place_readout_transfers_independently_and_loads_as_a_live_preview(base, tmp_path):
    folder = tmp_path / "g0001"
    agent = replace(base, place_weights=_weights())
    checkpoint.save(folder, agent, 1)
    with np.load(folder / "values.npz") as values:
        np.testing.assert_array_equal(values["place_weights"], agent.place_weights.numpy())
    loaded = checkpoint.initialize(8, folder)
    torch.testing.assert_close(loaded.place_weights, agent.place_weights, rtol=0, atol=0)
    assert loaded.voice is None and loaded.feedback is None and loaded.lifetime_rate is None
    item = joint_catalog.describe(folder)
    sim = joint.load(item, 0)
    assert isinstance(sim, joint.JointForaging)
    torch.testing.assert_close(sim._decision.keywords["agent"].place_weights, agent.place_weights)
    sim.reset_state()
    sim.step_once()
    assert sim.status()["step"] == 1
    assert sim._state.brain_carry["places"].any()
    sim.reset_state()
    assert not sim._state.brain_carry["places"].any()


@pytest.mark.parametrize("kind", ["short", "row", "nan", "infinity", "overflow", "text"])
def test_invalid_place_readouts_are_rejected(base, tmp_path, kind):
    folder = tmp_path / "bad"
    checkpoint.save(folder, base, 1)
    path = folder / "values.npz"
    with np.load(path) as values:
        payload = dict(values)
    invalid = {
        "short": np.zeros(places.WIDTH - 1),
        "row": np.zeros((1, places.WIDTH)),
        "nan": np.full(places.WIDTH, np.nan),
        "infinity": np.full(places.WIDTH, np.inf),
        "overflow": np.full(places.WIDTH, 1e100),
        "text": np.full(places.WIDTH, "x"),
    }
    np.savez(path, **payload, place_weights=invalid[kind])
    with pytest.raises(ValueError, match="place_weights"):
        checkpoint.initialize(8, folder)
    if kind in ("row", "short"):
        assert "place_weights" in joint_catalog.describe(folder)["playback_error"]


def test_partner_place_readouts_follow_body_order_and_cannot_be_dropped(base, tmp_path):
    speaker = replace(base, voice=voice.Voice(torch.zeros(voice.WIDTH)))
    left = replace(speaker, place_weights=_weights())
    right = replace(speaker, place_weights=-_weights())
    folder = tmp_path / "partner"
    checkpoint.save(folder, right, 1)
    partners.check_checkpoint(folder)
    paired = partners.pair(left, checkpoint.initialize(9, folder))
    expected = torch.stack((left.place_weights, right.place_weights))
    torch.testing.assert_close(paired.place_weights, expected)
    torch.testing.assert_close(partners.expand(paired, 3).place_weights, expected.repeat(3, 1))
    for other in (speaker, replace(right, place_weights=right.place_weights[:-1])):
        with pytest.raises(ValueError, match="place_weights"):
            partners.pair(left, other)
