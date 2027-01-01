"""Check that the two native ledge heights keep the same task, access measurements and viewer physics."""

from dataclasses import replace

import numpy as np
import pytest

from evolutionary_neural_networks.scenarios.foraging import checkpoint, climate, seasonal, seasonal_evaluation, terraces
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.viewer import joint, joint_catalog


def test_taller_orchards_move_the_ridge_and_crops_with_the_ledge():
    chem = compile_catalog()
    grid = Config(16, 16, 16)
    rock, brick, fruit = [chem.names.index(k) for k in ("rock", "brick", "fruit")]
    rotations = set()
    for seed in range(24):
        args = (grid, chem, seed, 0, 0, True, True)
        low, starts, meta = terraces.orchard(*args, apron_width=2)
        high, same, tall = terraces.orchard(*args, apron_width=2, ledge_height=3)
        rotations.add(meta["side"])
        np.testing.assert_array_equal(starts, same)
        np.testing.assert_array_equal(tall["plateau_mask"], meta["plateau_mask"])
        a, b = low.material.numpy(), high.material.numpy()
        np.testing.assert_array_equal(a == brick, b == brick)
        np.testing.assert_array_equal(a[:, 5] == rock, b[:, 6] == rock)
        np.testing.assert_array_equal(a[:, 5:7] == fruit, b[:, 6:8] == fruit)
        assert (b == fruit).sum() == 18 and not (b[:, :6] == fruit).any()
        assert (b[:, 5][tall["plateau_mask"]] == rock).all()
    assert rotations == {0, 1, 2, 3}


def test_soil_tracks_the_cliff_in_a_growing_orchard():
    chem = compile_catalog()
    cells, _, meta = terraces.orchard(Config(16, 16, 16), chem, 17, 0, 0, False, ledge_height=3)
    upper = meta["plateau_mask"]
    surface = cells.material.numpy()[:, 5]
    assert (surface[upper] == chem.names.index("soil")).any()
    assert (surface[upper] == chem.names.index("rock")).any()
    assert (cells.material.numpy()[:, 4][upper] == chem.names.index("rock")).all()


@pytest.mark.parametrize("flags", ["--footholds 0 --separate", "--map-mix 1 1 1 1 --apron-width 2"])
def test_heights_survive_grouping_and_recorded_playback(tmp_path, flags):
    options = "--start a --out b --period 8 --years 1 --side 16 --tall-ledge-fraction 0.5"
    trial = seasonal._trial(seasonal.parse_args((options + " " + flags).split()))
    game = trial.ecosystem()
    mixed = trial.map_mix is not None
    orchard = game.strict() if mixed else game
    assert orchard.tall_ledge_fraction == 0.5
    root = tmp_path / "winner"
    agent = checkpoint.initialize(4)
    seasonal_evaluation.record(root, agent, 1, trial, 15, 5)
    info = joint_catalog.describe(root)
    assert info["options"]["trial"].tall_ledge_fraction == 0.5
    chem = compile_catalog()
    with np.load(root / "seasonal/live.npz") as z:
        assert z["seeds"].tolist() == list(range(15, 20))
        assert z["plateau_y"][[0, 4]].tolist() == [5, 6]
        for i in (0, 4):
            _, _, meta = terraces.orchard(
                orchard.config.grid,
                chem,
                15 + i,
                0,
                0,
                mixed,
                True,
                ledge_height=2 + i // 4,
            )
            np.testing.assert_array_equal(z["plateau"][i], meta["plateau_mask"])
            replay = joint.load(info, i)
            replay.reset_state()
            for _ in range(replay.limit):
                replay.step_once()
            assert replay.status()["step"] == 8


def test_regular_ecosystem_cliff_and_slope_do_not_change():
    base = climate.Trial(climate.Climate(8), 1, 16, "ecosystem", map_mix=(1, 1, 1, 1))
    agent = checkpoint.initialize(2)
    a, b = [climate.collect(agent, t, 8, 4, record=True) for t in (base, replace(base, tall_ledge_fraction=1))]
    for key in ("terrain", "track", "plateau", "plateau_y"):
        np.testing.assert_array_equal(a[key][:3], b[key][:3])
    assert a["plateau_y"][3] == 5 and b["plateau_y"][3] == 6


@pytest.mark.parametrize("fraction", [-0.01, 1.01, float("nan"), True])
def test_invalid_heights_cannot_enter_recording_metadata(fraction):
    with pytest.raises(ValueError, match="tall ledge fraction"):
        climate.Trial(climate.Climate(8), 1, 16, "ecosystem", footholds=0, tall_ledge_fraction=fraction).ecosystem()


@pytest.mark.parametrize("flags", ["", "--map-mix 1 1 1 0"])
def test_reject_height_without_a_matching_orchard(flags):
    with pytest.raises(SystemExit):
        seasonal.parse_args(("--start a --out b --tall-ledge-fraction 1 " + flags).split())
