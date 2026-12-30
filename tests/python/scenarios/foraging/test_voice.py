"""Test native hearing, individual histories and checkpoint transfer in ordinary foraging worlds."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.evaluation.foraging import ForagingEvaluator, holdout_pairs
from evolutionary_neural_networks.scenarios.foraging import voice
from evolutionary_neural_networks.scenarios.foraging.benchmark import CONFIG, Ecosystem, evaluate
from evolutionary_neural_networks.scenarios.foraging.checkpoint import initialize, save
from evolutionary_neural_networks.scenarios.foraging.mismatched import RecordedVoice
from evolutionary_neural_networks.scenarios.foraging.rollout import play
from evolutionary_neural_networks.scenarios.stage_common import eval_keys
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.viewer.replay import RecordedForaging
from evolutionary_neural_networks.viewer.runs import RECORDING, discover


def _pair():
    base = replace(initialize(251), lifetime_rate=0.8)
    weights = torch.randn(voice.WIDTH, generator=torch.Generator().manual_seed(810))
    return replace(base, voice=voice.Voice(weights))


def test_active_calls_do_not_change_the_first_motion_and_use_native_delay():
    live = _pair()
    deaf = replace(live, voice=replace(live.voice, mode="deaf"))
    silent = replace(live, voice=replace(live.voice, mode="mute"))
    cfg = replace(CONFIG, body=replace(CONFIG.body, signal_channels=1))
    chem = compile_catalog()
    env = ForagingEvaluator(chem, cfg, 8, spawn="cluster")
    state, seeds, _ = next(env.world_batches(live.brain, 1, holdout_pairs(4)))
    outputs = [
        play(state, seeds, a, chem, cfg, steps=8, interval=0, epsilon=1.0, training=False) for a in [live, deaf, silent]
    ]
    active, blocked, off = outputs
    assert not active["heard"][:, 0].any()
    assert not blocked["heard"].any()
    assert not off["actions"][..., 6].any()
    torch.testing.assert_close(active["actions"][:, 0], blocked["actions"][:, 0])
    heard = active["heard"][:, 1:, :, 0]
    assert heard.count_nonzero()
    sent = active["actions"][:, :-1, :, 6].flip(-1)
    assert (heard[heard != 0].sign() == sent[heard != 0]).all()
    replay = RecordedVoice.from_live(live.voice, active["heard"], 10)
    for step, expected in enumerate(active["heard"].unbind(1)):
        actual = replay.hear(None, torch.full((len(seeds),), step))
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert not replay.recording[:, 8:].any()


def test_zero_voice_is_silent_even_with_random_movement():
    agent = replace(_pair(), voice=voice.Voice(torch.zeros(voice.WIDTH)))
    _, result = next(Ecosystem(8, 0, 0.0).episodes(agent, holdout_pairs(3), 1.0, False))
    assert result["actions"][..., :3].any()
    assert not result["actions"][..., 6].any()
    assert not result["heard"].any()


def test_replay_preserves_evaluation_order_physics_and_listener_inputs(tmp_path):
    agent = _pair()
    env = Ecosystem(44, 16, 0.0)
    # Take two worlds out of order. In world 10010 the agents walk into hearing range.
    full = eval_keys(20261228, 16)
    seeds = [10012, 10010]
    keys = [full[12], full[10]]
    pairs = list(zip(seeds, keys, strict=True))
    start, _, _, _ = next(env.worlds(agent, pairs))
    dest = tmp_path / "validation"
    evaluate(agent, env, pairs, 1.0, dest, recording=True)
    with np.load(dest / RECORDING) as archive:
        np.testing.assert_array_equal(archive["world_seeds"], np.asarray(seeds, np.int64), strict=True)
        np.testing.assert_array_equal(archive["world_keys"], torch.stack(keys).numpy(), strict=True)
    item = discover([dest])[str(dest)]
    assert item["seed"] == seeds[0] and item["world_seeds"] == seeds
    with np.load(dest / "trace.npz") as trace:
        frames, heard = trace["frames"][1], trace["heard"][1]
    assert heard[..., 0].any()
    sim = RecordedForaging(item, 1)
    assert sim.info()["seed"] == seeds[1]
    assert torch.equal(sim.initial.key, start.key[1])
    assert torch.equal(sim.initial.cells.material, start.cells.material[1])
    sim.reset_state()
    for step in range(sim.limit):
        calls = json.loads(sim.state()[1])["foraging"]["calls"]
        sensed = np.stack([calls[k] for k in ("heard", "forward", "right")], axis=-1)
        np.testing.assert_array_equal(sensed, heard[step])
        sim.step_once()
        np.testing.assert_array_equal(sim._state.bodies.pos, frames[step, :, 15:18])


def test_voice_transfer_round_trip_and_legacy_recording(tmp_path):
    agent = _pair()
    save(tmp_path / "agent", agent, 1)
    loaded = initialize(0, tmp_path / "agent")
    torch.testing.assert_close(loaded.voice.weights, agent.voice.weights)
    env = Ecosystem(6, 3, 0.0)
    seeds = holdout_pairs(2)
    for name, policy in [("active", loaded), ("old", replace(loaded, voice=None))]:
        evaluate(policy, env, seeds, 0.08, tmp_path / name, recording=True)
        with np.load(tmp_path / name / "foraging-replay.npz") as z:
            assert ("signal_channels" in z) == (name == "active")
            if name == "active":
                assert z["signal_channels"].item() == 1
    path = tmp_path / "agent/values.npz"
    with np.load(path) as z:
        data = dict(z)
    np.savez(path, **{**data, "voice": np.full(voice.WIDTH, np.nan)})
    with pytest.raises(ValueError, match="voice"):
        initialize(0, tmp_path / "agent")
