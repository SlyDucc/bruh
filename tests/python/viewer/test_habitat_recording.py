"""Check habitat selection, terrain and body trajectories in recorded foraging worlds."""

import hashlib

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.environments import ENVIRONMENTS, SPAWN_LAYOUTS
from evolutionary_neural_networks.scenarios.evaluation.foraging import holdout_pairs
from evolutionary_neural_networks.scenarios.foraging import rollout
from evolutionary_neural_networks.scenarios.foraging.benchmark import Ecosystem, evaluate
from evolutionary_neural_networks.scenarios.foraging.checkpoint import initialize
from evolutionary_neural_networks.tensors import tree_leaves
from evolutionary_neural_networks.viewer import runs
from evolutionary_neural_networks.viewer.replay import RecordedForaging
from evolutionary_neural_networks.viewer.training import TrainingViewer


@pytest.mark.parametrize("habitat", sorted(ENVIRONMENTS))
def test_each_recorded_habitat_matches_the_original_world(tmp_path, habitat):
    env = Ecosystem(4, 2, 0.05, habitat=habitat)
    agent = initialize(91)
    pairs = holdout_pairs(1, offset=25000)
    start, _, _, _ = next(env.worlds(agent, pairs))
    directory = tmp_path / "recording"
    evaluate(agent, env, pairs, 0.08, directory, recording=True)
    item = runs.discover([directory])[str(directory)]
    sim = RecordedForaging(item, 0)
    with np.load(directory / runs.RECORDING, allow_pickle=False) as recording:
        if habitat == "ecosystem":
            assert "habitat" not in recording and "habitat" not in item and "habitat" not in sim.details
            assert "layout_sha256" not in recording
        else:
            assert recording["habitat"].item() == item["habitat"] == sim.details["habitat"] == habitat
            assert recording["layout_sha256"].shape == (1, 32)
        assert "spawn" not in recording and "spawn" not in item and "spawn" not in sim.details
        assert "world_habitats" not in item
    for actual, batch in zip(tree_leaves(sim.initial.cells), tree_leaves(start.cells), strict=True):
        assert torch.equal(actual, batch[0])
    assert torch.equal(sim.initial.key, start.key[0])
    assert torch.equal(sim.initial.bodies.pos, start.bodies.pos[0])
    sim.reset_state()
    first = sim.state()[1]
    with np.load(directory / "trace.npz") as trace:
        by_name = dict(zip(trace["fields"], np.moveaxis(trace["frames"][0], -1, 0), strict=True))
    positions = np.stack([by_name[name] for name in ("end_x", "end_y", "end_z")], axis=-1)
    for step, position in enumerate(positions):
        sim.step_once()
        np.testing.assert_array_equal(sim._state.bodies.energy, by_name["after_energy"][step])
        np.testing.assert_array_equal(sim._state.bodies.pos, position)
    sim.reset_state()
    assert sim.state()[1] == first


def test_large_seasonal_replay_matches_all_final_cell_fields(tmp_path, monkeypatch):
    env = Ecosystem(24, 6, 0, grid=(64, 16, 64), season_steps=32, habitat="valleys", spawn="random")
    final = []
    run_steps = rollout.run_steps

    def remember(*args, **kwargs):
        state, data = run_steps(*args, **kwargs)
        final.append(state)
        return state, data

    monkeypatch.setattr(rollout, "run_steps", remember)
    directory = tmp_path / "moving"
    evaluate(initialize(91), env, holdout_pairs(1), 0.08, directory, recording=True)
    item = runs.discover([directory])[str(directory)]
    sim = RecordedForaging(item, 0)
    assert item["grid"] == sim.details["grid"] == env.grid
    assert item["season_steps"] == sim.details["season_steps"] == 32
    assert sim._world_cfg == env.config
    sim.reset_state()
    for _ in range(sim.limit):
        sim.step_once()
    assert sim._state.cells.light[:, -1, :].amin() < 0.5
    for actual, batch in zip(tree_leaves(sim._state.cells), tree_leaves(final[-1].cells), strict=True):
        assert torch.equal(actual, batch[0])
    assert torch.equal(sim._state.bodies.energy, final[-1].bodies.energy[0])


@pytest.mark.parametrize("spawn", SPAWN_LAYOUTS)
def test_mixed_worlds_replay_the_recorded_spawn_layout(tmp_path, spawn):
    env = Ecosystem(2, 0, 0.0, habitat="forest,wetland", spawn=spawn)
    agent = initialize(91)
    pairs = holdout_pairs(2, offset=25000)[::-1]
    start, _, _, _ = next(env.worlds(agent, pairs))
    directory = tmp_path / "recording"
    evaluate(agent, env, pairs, 0.08, directory, recording=True)
    item = runs.discover([directory])[str(directory)]
    assert item["world_habitats"] == ["wetland", "forest"]
    for index, name in enumerate(item["world_habitats"]):
        sim = RecordedForaging(item, index)
        replay = TrainingViewer(sim).info()["replay"]
        assert replay["habitat"] == name
        assert item.get("spawn") == replay.get("spawn") == (None if spawn == "spread" else spawn)
        assert torch.equal(sim.initial.bodies.pos, start.bodies.pos[index])


def _archive(directory, habitat, **options):
    pairs = holdout_pairs(3, offset=25000)[::-1]
    seeds, keys = zip(*pairs, strict=True)
    commands = {str(seed): np.zeros((1, 2, 13), np.int8) for seed in seeds}
    np.savez(
        directory / runs.RECORDING,
        habitat=habitat,
        world_seeds=seeds,
        world_keys=torch.stack(keys),
        **options,
        **commands,
    )


def test_mixed_habitat_names_follow_the_seed_not_the_position_in_the_archive(tmp_path):
    _archive(tmp_path, "forest, wetland, forest")
    item = runs.discover([tmp_path])[str(tmp_path)]
    assert item["habitat"] == "forest,wetland,forest"
    assert item["world_seeds"] == [56002, 56001, 56000]
    assert item["world_habitats"] == ["wetland", "forest", "forest"]
    for index, name in enumerate(item["world_habitats"]):
        sim = RecordedForaging(item, index)
        seed = item["world_seeds"][index]
        assert sim.details["habitat"] == name
        assert sim.info()["seed"] == seed
        expected = ENVIRONMENTS[name](sim._world_cfg.grid, sim._chem, seed)
        assert torch.equal(sim.initial.cells.material, expected.material)


@pytest.mark.parametrize("value", [1, True, b"forest", ["forest"], "", "unknown", "forest,,wetland", "forest,"])
def test_invalid_habitat_is_rejected_during_discovery_and_reload(tmp_path, value):
    _archive(tmp_path, "ecosystem")
    item = runs.discover([tmp_path])[str(tmp_path)]
    _archive(tmp_path, value)
    assert str(tmp_path) not in runs.discover([tmp_path])
    with pytest.raises(ValueError):
        RecordedForaging(item, 0)


@pytest.mark.parametrize(
    "options",
    [
        {"grid": [16, 16]},
        {"grid": [16.0, 16.0, 16.0]},
        {"grid": [32, 15, 32]},
        {"grid": [65536, 16, 65536]},
        {"season_steps": True},
        {"season_steps": -1},
        {"season_steps": [2]},
        {"season_steps": 2**31},
    ],
)
def test_invalid_grid_or_clock_is_rejected_during_discovery_and_reload(tmp_path, options):
    _archive(tmp_path, "ecosystem")
    item = runs.discover([tmp_path])[str(tmp_path)]
    assert "grid" not in item and "season_steps" not in item
    _archive(tmp_path, "ecosystem", **options)
    assert str(tmp_path) not in runs.discover([tmp_path])
    with pytest.raises(ValueError):
        RecordedForaging(item, 0)


@pytest.mark.parametrize("value", [0, False, b"cluster", ["cluster"], "", "unknown", "spread,cluster", " spread "])
def test_invalid_spawn_is_rejected_during_discovery_and_reload(tmp_path, value):
    _archive(tmp_path, "ecosystem", spawn="spread")
    item = runs.discover([tmp_path])[str(tmp_path)]
    assert "spawn" not in item and "spawn" not in RecordedForaging(item, 0).details
    _archive(tmp_path, "ecosystem", spawn=value)
    assert str(tmp_path) not in runs.discover([tmp_path])
    with pytest.raises(ValueError, match="spawn"):
        RecordedForaging(item, 0)


@pytest.mark.parametrize(
    ("shape", "dtype"),
    [((32,), np.uint8), ((2, 32), np.uint8), ((3, 31), np.uint8), ((3, 32), np.int8), ((3, 32), np.float32)],
)
def test_invalid_layout_hashes_fail_during_discovery_and_reload(tmp_path, shape, dtype):
    _archive(tmp_path, "forest")
    item = runs.discover([tmp_path])[str(tmp_path)]
    _archive(tmp_path, "forest", layout_sha256=np.zeros(shape, dtype=dtype))
    assert str(tmp_path) not in runs.discover([tmp_path])
    with pytest.raises(ValueError, match="layout_sha256"):
        RecordedForaging(item, 0)


@pytest.mark.parametrize("drift", ["material", "positions"])
def test_layout_check_blocks_only_the_world_that_changed(tmp_path, drift):
    _archive(tmp_path, "forest", spawn="cluster")
    item = runs.discover([tmp_path])[str(tmp_path)]
    rows = []
    for index in range(3):
        initial = RecordedForaging(item, index).initial
        material = initial.cells.material.numpy().astype(np.uint8)
        positions = initial.bodies.pos.numpy().astype("<i4")
        if index == 1:
            if drift == "material":
                material[0, 0, 0] ^= 1
            else:
                positions = positions[::-1]
        digest = hashlib.sha256(material.tobytes() + positions.tobytes()).digest()
        rows.append(np.frombuffer(digest, dtype=np.uint8))
    _archive(tmp_path, "forest", spawn="cluster", layout_sha256=np.stack(rows))
    item = runs.discover([tmp_path])[str(tmp_path)]
    assert "layout_sha256" not in item
    assert RecordedForaging(item, 0).info()["seed"] == 56002
    with pytest.raises(ValueError, match="layout.*56001.*Sim"):
        RecordedForaging(item, 1)
    assert RecordedForaging(item, 2).info()["seed"] == 56000


def test_nested_recording_is_discovered_below_comparison_summaries(tmp_path):
    root = tmp_path / "runs"
    parent = root / "habitats/final/forest"
    directory = parent / "standard/live"
    directory.mkdir(parents=True)
    (parent / "summary.json").write_text('{"standard":{"habitat":"forest","scores":{}}}')
    _archive(directory, "forest")
    found = runs.discover([root])
    assert str(parent) not in found
    assert found[str(directory)]["world_seeds"] == [56002, 56001, 56000]
