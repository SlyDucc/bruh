"""Verify mixed seasonal terrain, paired selection, map-specific scores and replay."""

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import (
    checkpoint,
    climate,
    lineage,
    mixed_terrain,
    search,
    seasonal,
    seasonal_evaluation,
)
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice
from evolutionary_neural_networks.scenarios.stage_common import world_sequence
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.viewer import joint, joint_catalog


def _trial():
    return climate.Trial(climate.Climate(8), 1, 16, "ecosystem", crop_range=(20, 80), map_mix=(1, 1, 1, 1))


def test_reduced_weights_assign_every_seed_independently_of_batch_size():
    args = seasonal.parse_args("--start p --out r --map-mix 50 25 15 10".split())
    game = seasonal._trial(args).ecosystem()
    assert game.weights == (10, 5, 3, 2)
    assert game.layout["spawn"] == "mixed"
    assert replace(game, weights=(0, 2, 0, 0)).layout["habitat"] == "cliff"
    assert replace(game, weights=(0, 0, 0, 1)).layout["spawn"] == "lowland"
    for start in (0, 15, 1149):
        assert Counter(game.kind(i) for i in range(start, start + 20)) == dict(ecosystem=10, cliff=5, slope=3, strict=2)


@pytest.mark.parametrize("params", ["1 1 1 -1", "0 0 0 0", "2 1 1 1 --footholds 0", "1 1 1 1 --habitat valleys"])
def test_invalid_mixes_fail_before_training(params):
    with pytest.raises(SystemExit):
        seasonal.parse_args(f"--start p --out r --map-mix {params}".split())


@pytest.mark.parametrize("side", [12, 16, 32])
def test_raised_food_preserves_the_surrounding_ecosystem_and_steps_only_change_the_approach(side):
    chem = compile_catalog()
    grid = Config(side, 16, side)
    for seed in range(8):
        regular, _ = mixed_terrain.ecosystem_map(grid, chem, seed, "ecosystem")
        cliff, starts = mixed_terrain.ecosystem_map(grid, chem, seed, "cliff")
        slope, same = mixed_terrain.ecosystem_map(grid, chem, seed, "slope")
        np.testing.assert_array_equal(starts, same)
        assert len(np.unique(starts, axis=0)) == 2
        m = cliff.material.numpy()
        margin = mixed_terrain._margin(side, seed)
        valid = set(map(tuple, mixed_terrain.safe_spawn_spots(cliff, chem)))
        assert all(tuple(start) in valid for start in starts)
        assert np.all(margin[starts[:, 0], starts[:, 2]] > 1)
        exterior = margin > 2
        np.testing.assert_array_equal(
            m.transpose(0, 2, 1)[exterior], regular.material.numpy().transpose(0, 2, 1)[exterior]
        )
        x, y, z = np.nonzero(m != slope.material.numpy())
        assert len(x) == 2 and (margin[x, z] == 1).all()
        assert (m[x, y, z] == chem.names.index("air")).all()
        assert (slope.material.numpy()[x, y, z] == chem.names.index("rock")).all()
        assert (m[:, y[0], :][margin == 2] == chem.names.index("brick")).any()
        assert (m[:, y[0] + 2, :][margin < 0] == chem.names.index("fruit")).any()
        assert (m[:, y[0] + 1, :][margin == 0] == chem.names.index("rock")).all()


def test_same_worlds_and_physics_as_unmixed_controls():
    trial = _trial()
    agent = checkpoint.initialize(71)
    pairs = world_sequence(6000, 4)
    for i, settings in ((0, {}), (3, dict(footholds=0, fixed=True, separate=True))):
        pure = replace(trial, map_mix=None, **settings)
        state, seeds, chem, cfg = next(trial.ecosystem().worlds(agent, [pairs[i]]))
        other, ids, expected, config = next(pure.ecosystem().worlds(agent, [pairs[i]]))
        assert cfg == config and seeds == ids and torch.equal(state.key, other.key)
        assert torch.equal(state.cells.material, other.cells.material)
        assert torch.equal(state.bodies.pos, other.bodies.pos)
        assert torch.equal(chem.max_age, expected.max_age)
        assert torch.equal(chem.energy, expected.energy)


@pytest.mark.parametrize("every,jitter", [(0, 0), (4, 1)])
def test_grouping_does_not_mix_panel_seeds_or_change_trajectories(every, jitter):
    parent = replace(
        checkpoint.initialize(13),
        lifetime_rate=0.56,
        voice=Voice(torch.zeros(WIDTH)),
        feedback=torch.zeros(search.BASE - WIDTH),
    )
    trial = replace(_trial(), harvest_every=every, harvest_jitter=jitter)
    family = lineage.Family.sample(parent, 19, 2)
    data = lineage.simulate(family, trial, 63, 4, panel=(31, 4), record=True)
    assert data["seeds"].tolist() == [63, 64, 65, 66, 31, 32, 33, 34]
    for start, section in ((63, slice(4)), (31, slice(4, 8))):
        single = climate.collect(parent, trial, start, 4, detail=False, record=True)
        for key in ("track", "actions", "edits", "target"):
            np.testing.assert_array_equal(data[key][section, 0], single[key])


@pytest.mark.parametrize("width", [1, 2])
def test_recorded_worlds_keep_their_own_map_labels_physics_and_selection_scores(tmp_path, width):
    out = tmp_path / "winner"
    flags = "--start p --out r --period 8 --years 1 --side 16 --map-mix 2 1 1 1"
    trial = seasonal._trial(seasonal.parse_args(f"{flags} --apron-width {width} --harvest-every 4".split()))
    assert trial.ecosystem().strict().apron_width == width
    scores = seasonal_evaluation.record(out, checkpoint.initialize(71), 8, trial, 14, 5, score_from=3)
    info = joint_catalog.describe(out)
    assert info["world_habitats"] == ["strict", "ecosystem", "ecosystem", "cliff", "slope"]
    with np.load(out / "seasonal/live.npz") as z:
        assert z["seeds"].tolist() == list(range(14, 19))
        scores_by_world = seasonal_evaluation.reserve(z["track"], trial.ecosystem().config.body.max_energy, 3)
        assert scores["selection_reserve"] == scores_by_world.mean()
        assert scores["by_map"]["ecosystem"]["selection_reserve"] == scores_by_world[1:3].mean()
        assert scores["by_map"]["ecosystem"]["agents"] == 4
        assert not z["plateau"][1:3].any() and z["plateau"][3:].any()
        assert z["plateau_y"][0] == 5
    for i in range(5):
        replay = joint.load(info, i)
        assert replay.details["spawn"] == ("lowland" if i == 0 else "random")
        replay.reset_state()
        for _ in range(replay.limit):
            replay.step_once()
        assert replay.status()["step"] == 8
