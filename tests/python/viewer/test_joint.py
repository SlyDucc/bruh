"""Compare live joint playback with the foraging benchmark's own validation worlds and decisions."""

import json
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.evaluation.foraging import EVAL_SEED_BASE
from evolutionary_neural_networks.scenarios.foraging import checkpoint, evolve, search
from evolutionary_neural_networks.scenarios.foraging.benchmark import Ecosystem, evaluate
from evolutionary_neural_networks.scenarios.foraging.rollout import FIELDS
from evolutionary_neural_networks.scenarios.stage_common import eval_keys
from evolutionary_neural_networks.sim_adapter.agents import N_ACTIONS
from evolutionary_neural_networks.tensors import tree_leaves
from evolutionary_neural_networks.viewer import joint, runs, training
from evolutionary_neural_networks.viewer.joint import JointForaging, UnsupportedCheckpoint
from evolutionary_neural_networks.viewer.joint_catalog import describe


@pytest.fixture(scope="module")
def agent():
    return checkpoint.initialize(91)


def _manifest(directory, **args):
    settings = dict(seed=37, eval_worlds=3, steps=5, explore=0.0, interval=2, extra_food_density=0.05)
    manifest = {"config": {"arguments": {**settings, **args}}}
    (directory.parent / "manifest.json").write_text(json.dumps(manifest))
    return describe(directory)


@pytest.mark.parametrize(("stage", "batch", "density"), [(1, 6, 0.0), (2, 7, 0.05)])
def test_batch_validation_keeps_fixed_keys_supply_and_food_schedule(tmp_path, agent, stage, batch, density):
    directory = tmp_path / f"b{batch:02d}"
    checkpoint.save(directory, agent, batch)
    item = _manifest(directory, stage=stage, standard_batches=6, eval_explore=0.31)
    assert item["stage"] == f"stage{stage}" and item["batch"] == batch
    assert item["joint"] and item["checkpoint"] is None and item["preview_type"] == "validation"
    assert item["density"] == density and item["options"]["epsilon"] == 0.31
    assert item["world_seeds"] == list(range(EVAL_SEED_BASE, EVAL_SEED_BASE + 3))

    sim = JointForaging(item, 2)
    game = Ecosystem(5, 0 if stage == 1 else 2, density)
    pairs = [(EVAL_SEED_BASE + 2, eval_keys(20261228, 3)[2])]
    start, _, _, _ = next(game.worlds(agent, pairs))
    assert torch.equal(sim.initial.key, start.key)
    assert torch.equal(sim.initial.cells.material, start.cells.material)
    sim.reset_state()
    first = _snapshot(sim)["foraging"]
    assert "calls" not in first
    sim.step_once()
    sim.step_once()
    second = _snapshot(sim)["foraging"]
    assert (first["food_values"] != second["food_values"]) == (stage == 2)


def _snapshot(sim):
    return json.loads(sim.state()[1])


def _check_step(sim, trace, t):
    before = _snapshot(sim)["foraging"]["calls"]
    ears = np.stack([before[name] for name in ("heard", "forward", "right")], -1)
    np.testing.assert_array_equal(ears, trace["heard"][0, t])
    sim.step_once()
    after = _snapshot(sim)
    frames = trace["frames"][0]
    command = trace["actions"][0, t]
    carry = sim._state.brain_carry
    assert torch.equal(carry["state"][0, :, -N_ACTIONS:], command)
    assert torch.equal(sim._state.bodies.energy[0], frames[t, :, FIELDS.index("after_energy")])
    position = frames[t, :, [FIELDS.index(name) for name in ("end_x", "end_y", "end_z")]]
    assert torch.equal(sim._state.bodies.pos[0], position)
    data = after["foraging"]
    assert data["calls"]["sent"] == command[:, 6].tolist()
    assert data["meals"] == (frames[: t + 1, :, FIELDS.index("food")] > 0).sum(0).tolist()
    assert data["energy_delta"] == frames[t, :, FIELDS.index("reward")].tolist()
    return after


def test_live_policy_repeats_mixed_validation_commands_hearing_and_memory_after_reset(tmp_path, agent):
    body = evolve.prepare(agent, SimpleNamespace(context=True, blocks=["sight", "valuation"]))
    values = search.parameters(body)
    values[0] = 2.0
    vocal = search.policy(body, values)
    directory = tmp_path / "g0000"
    checkpoint.save(directory, vocal, 0)
    item = _manifest(directory, eval_steps=4, habitat="forest,wetland", spawn="cluster")
    assert item["generation"] == 0 and item["density"] == 0 and item["seeds"] == 3
    assert item["world_habitats"] == ["forest", "wetland", "forest"]
    sim = JointForaging(item, 1)
    assert sim.details["joint"] and sim.details["index"] == 1 and sim.details["steps"] == 4
    assert sim.details["habitat"] == "wetland" and sim.details["spawn"] == "cluster"
    assert sim.info()["seed"] == EVAL_SEED_BASE + 1 and sim.info()["num_agents"] == 2
    assert sim.initial.key.device.type == "cpu"
    assert sim.initial.brain_carry["hearing"].shape == (1, 2, 10)
    initial = [t.clone() for t in tree_leaves(sim.initial)]
    pairs = [(EVAL_SEED_BASE + 1, eval_keys(37, 3)[1])]
    game = Ecosystem(4, 2, 0.0, habitat="forest,wetland", spawn="cluster")
    _, trace = next(game.episodes(vocal, pairs, 0.0, False))
    assert trace["heard"].any()
    sim.reset_state()
    first = _snapshot(sim)
    assert sim.status()["paused"]
    sim.control({"action": "resume"})
    observed = [_check_step(sim, trace, t) for t in range(4)]
    assert sim.status()["paused"] and sim.status()["episode_steps"] == 4
    sim.step_once()
    assert _snapshot(sim) == observed[-1]
    assert all(torch.equal(a, b) for a, b in zip(initial, tree_leaves(sim.initial), strict=True))
    sim.reset_state()
    assert _snapshot(sim) == first
    assert [_check_step(sim, trace, t) for t in range(4)] == observed


def test_standalone_checkpoint_identifies_example_worlds_and_rejects_unknown_indices(tmp_path, agent):
    directory = tmp_path / "copied"
    checkpoint.save(directory, agent, 0)
    item = describe(directory)
    assert item["preview_type"] == "example" and item["seed"] == EVAL_SEED_BASE
    assert item["habitat"] == "ecosystem" and item["spawn"] == "spread"
    assert JointForaging(item, 0).details["preview_type"] == "example"
    for index in (True, -1, item["seeds"]):
        with pytest.raises(ValueError, match="world"):
            JointForaging(item, index)


def test_custom_world_settings_survive_discovery(tmp_path, agent):
    directory = tmp_path / "g0001"
    checkpoint.save(directory, agent, 1)
    item = _manifest(directory, eval_steps=4, grid=[48, 16, 48], season_steps=2)
    assert item["grid"] == item["options"]["grid"] == (48, 16, 48)
    assert item["season_steps"] == item["options"]["season_steps"] == 2
    standard = _manifest(directory, eval_steps=4, grid=[32, 16, 32], season_steps=0)
    sim = JointForaging(standard, 0)
    assert sim.details["grid"] == (32, 16, 32) and sim.details["season_steps"] == 0
    with pytest.raises(ValueError, match="season"):
        _manifest(directory, eval_steps=4, season_steps=-1)


@pytest.mark.parametrize(("key", "message"), [("weights", "Action values"), ("unknown", "Unsupported joint")])
def test_incompatible_joint_values_cannot_run_as_a_different_policy(tmp_path, agent, key, message):
    directory = tmp_path / "old"
    checkpoint.save(directory, agent, 7)
    path = directory / "values.npz"
    with np.load(path, allow_pickle=False) as saved:
        values: dict[str, Any] = dict(saved)
    values[key] = np.zeros(3)
    np.savez(path, **values)
    with pytest.raises(UnsupportedCheckpoint, match=message):
        JointForaging(describe(directory), 0)


def test_missing_or_linked_joint_files_are_not_playable(tmp_path, agent):
    directory = tmp_path / "g0002"
    checkpoint.save(directory, agent, 2)
    item = describe(directory)
    original = directory / "values.npz"
    moved = original.rename(tmp_path / original.name)
    assert describe(directory) is None
    original.symlink_to(moved)
    assert describe(directory) is None
    with pytest.raises(ValueError, match="local"):
        JointForaging(item, 0)


def _old_checkpoint(directory, agent):
    checkpoint.save(directory, agent, 2)
    _manifest(directory, eval_steps=4, eval_worlds=4, habitat="forest,wetland", spawn="cluster")
    path = directory / "values.npz"
    with np.load(path, allow_pickle=False) as saved:
        data: dict[str, Any] = dict(saved)
    data["feedback"] = np.zeros(105, dtype=np.float32)
    np.savez(path, **data)


@pytest.fixture
def archived(tmp_path, agent):
    directory = tmp_path / "g0002"
    body = evolve.prepare(agent, SimpleNamespace(context=True, blocks=["valuation"]))
    values = search.parameters(body)
    values[0] = 2.0
    vocal = search.policy(body, values)
    _old_checkpoint(directory, vocal)
    game = Ecosystem(4, 2, 0.0, habitat="forest,wetland", spawn="cluster")
    pairs = [(EVAL_SEED_BASE + i, key) for i, key in enumerate(eval_keys(37, 4))]
    evaluate(vocal, game, pairs, 0.0, directory / "standard")
    return directory


def test_incompatible_policy_uses_only_verified_saved_worlds(archived, monkeypatch):
    def reject(*args):
        pytest.fail("Recorded playback attempted to evaluate the unavailable model")

    monkeypatch.setattr(checkpoint, "initialize", reject)
    item = runs.discover([archived])[str(archived)]
    assert item["joint"] and item["recorded_trace"] and item["preview_type"] == "recorded"
    assert item["seeds"] == 3 and item["world_seeds"] == [EVAL_SEED_BASE + i for i in range(3)]
    assert item["world_habitats"] == ["forest", "wetland", "forest"]
    with pytest.raises(ValueError, match="world"):
        joint.load(item, 3)
    sim = training._load_world(item, {"index": 1}, False)
    assert sim.details["recorded_trace"] and sim.details["habitat"] == "wetland"
    assert sim.details["steps"] == 4 and sim.status()["paused"]
    sim.reset_state()
    first = _snapshot(sim)
    with np.load(archived / "standard/trace.npz", allow_pickle=False) as trace:
        for t, frame in enumerate(trace["frames"][1]):
            sim.step_once()
            snapshot = _snapshot(sim)
            assert snapshot["foraging"]["calls"]["sent"] == trace["actions"][1, t, :, 6].tolist()
            np.testing.assert_array_equal(sim._state.bodies.energy, frame[:, FIELDS.index("after_energy")])
    sim.reset_state()
    assert _snapshot(sim) == first


def test_missing_trace_explains_incompatibility_without_loading_a_replacement(tmp_path, agent):
    directory = tmp_path / "g0002"
    _old_checkpoint(directory, agent)
    manifest = tmp_path / "manifest.json"
    record = json.loads(manifest.read_text())
    record["commit"] = "0123456789abcdef"
    manifest.write_text(json.dumps(record))
    item = runs.discover([directory])[str(directory)]
    assert item["joint"] is True and "recorded_trace" not in item
    assert "feedback" in item["playback_error"] and "01234567" in item["playback_error"]
    with pytest.raises(UnsupportedCheckpoint, match="No saved validation trace"):
        joint.load(item, 0)


def _rewrite(path, name, index, value):
    with np.load(path, allow_pickle=False) as saved:
        arrays: dict[str, Any] = dict(saved)
    arrays[name][index] = value
    np.savez(path, **arrays)


def test_validation_trace_rejects_unknown_seed_and_untrusted_files(archived):
    path = archived / "standard/trace.npz"
    _rewrite(path, "seeds", 1, EVAL_SEED_BASE + 4)
    item = describe(archived)
    assert "outside" in item["playback_error"] and "recorded_trace" not in item
    moved = path.rename(archived / "trace.npz")
    path.symlink_to(moved)
    assert "local" in describe(archived)["playback_error"]


def test_trace_physics_are_checked_before_each_publication(archived):
    path = archived / "standard/trace.npz"
    _rewrite(path, "frames", (0, 1, 0, FIELDS.index("food")), 1000)
    sim = joint.load(describe(archived), 0)
    sim.reset_state()
    sim.step_once()
    first = _snapshot(sim)
    with pytest.raises(ValueError, match="food differs at step 2"):
        sim.step_once()
    assert _snapshot(sim) == first
    _rewrite(path, "frames", (0, 0, 0, FIELDS.index("x")), -1)
    with pytest.raises(ValueError, match="x differs at step 1"):
        joint.load(describe(archived), 0)


def test_trace_cannot_substitute_malformed_actions_or_sounds(archived):
    path = archived / "standard/trace.npz"
    _rewrite(path, "heard", (0, 0, 0, 0), 1.0)
    with pytest.raises(ValueError, match="hearing differs"):
        joint.load(describe(archived), 0)
    _rewrite(path, "actions", (0, 0, 1, 3), np.nan)
    with pytest.raises(ValueError, match="finite"):
        joint.load(describe(archived), 0)


def test_recorded_batch_uses_training_validation_keys_and_the_batch_food_supply(tmp_path, agent):
    directory = tmp_path / "b07"
    checkpoint.save(directory, agent, 7)
    _manifest(directory, stage=2, standard_batches=6, eval_explore=0.31)
    path = directory / "values.npz"
    with np.load(path, allow_pickle=False) as saved:
        values: dict[str, Any] = dict(saved)
    np.savez(path, **values, reach_weighted=True)
    game = Ecosystem(5, 2, 0.05)
    pairs = [(EVAL_SEED_BASE + i, key) for i, key in enumerate(eval_keys(20261228, 3))]
    evaluate(agent, game, pairs, 0.31, directory / "validation")
    item = describe(directory)
    sim = joint.load(item, 2)
    assert item["recorded_trace"] and item["batch"] == 7
    initial, _, _, _ = next(game.worlds(agent, pairs))
    assert torch.equal(sim.initial.key, initial.key[2])
    assert torch.equal(sim.initial.cells.material, initial.cells.material[2])
    sim.reset_state()
    assert "calls" not in _snapshot(sim)["foraging"]
    for _ in range(5):
        sim.step_once()
    assert sim.status()["step"] == 5
    _rewrite(directory / "validation/scores.npz", "seeds", 0, EVAL_SEED_BASE + 3)
    assert "scores disagree" in describe(directory)["playback_error"]
