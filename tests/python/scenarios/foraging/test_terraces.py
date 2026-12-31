"""Check seasonal orchards, independent lowland starts and paired evaluation on the same terrain."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import checkpoint, climate, seasonal, seasonal_evaluation, terraces
from evolutionary_neural_networks.scenarios.stage_common import world_sequence
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.viewer import joint, joint_catalog


@pytest.mark.parametrize("separate", [False, True])
def test_footholds_change_only_the_strip_below_the_rock_face(separate):
    chem = compile_catalog()
    grid = Config(16, 16, 16)
    sides = set()
    for seed in range(24):
        bare, starts, meta = terraces.orchard(grid, chem, seed, 0, 2, False, separate)
        easy, same, _ = terraces.orchard(grid, chem, seed, 4, 2, False, separate)
        sides.add(meta["side"])
        np.testing.assert_array_equal(starts, same)
        assert len(np.unique(starts, axis=0)) == 2 and (starts[:, 1] == 3).all()
        material = bare.material.numpy()
        assert np.all(material[tuple(starts.T)] == chem.names.index("air"))
        assert np.sum(material == chem.names.index("seed")) == 2
        assert np.sum(material == chem.names.index("fruit")) == 18
        assert not np.any(material[:, :5, :] == chem.names.index("fruit"))
        x, y, z = np.nonzero(material != easy.material.numpy())
        assert len(x) == 4 and np.all(meta["apron_mask"][x, z]) and np.all(y == 3)
        assert np.all(easy.material.numpy()[x, y, z] == chem.names.index("brick"))
        assert np.all(material[x, y, z] == chem.names.index("air"))
    assert sides == {0, 1, 2, 3}


def test_rock_divides_the_lower_ground_and_leaves_the_upper_orchard_connected():
    chem = compile_catalog()
    rock = chem.names.index("rock")
    for seed in range(32):
        cells, spawn, meta = terraces.orchard(Config(16, 16, 16), chem, seed, 0, 0, False, True)
        m = cells.material.numpy()
        x, z = np.nonzero(m[:, 5, :] == rock)
        assert np.all(m[x, 1:6, z] == rock)
        assert not meta["plateau_mask"][x, z].any()
        assert np.count_nonzero(meta["apron_mask"][x, z]) == 1
        axis = int(np.ptp(z) == 0)
        cut = (x, z)[axis][0]
        assert np.prod(spawn[:, 2 * axis] - cut) < 0
        assert len(x) == np.count_nonzero(~meta["plateau_mask"][1:-1, 1:-1]) // 14
        assert not (m[:, 3, :][meta["apron_mask"]] == chem.names.index("brick")).any()


def test_only_the_interior_of_a_living_orchard_can_regrow_and_the_fixed_one_never_does():
    chem = compile_catalog()
    soil, seed, rock = (chem.names.index(k) for k in ("soil", "seed", "rock"))
    for number in range(8):
        cells, _, meta = terraces.orchard(Config(16, 16, 16), chem, number, 0, 2, False)
        layer = cells.material.numpy()[:, terraces.TOP - 1, :]
        x, z = np.nonzero(meta["apron_mask"])
        rim = np.zeros_like(meta["plateau_mask"])
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rim[(x + dx) % 16, (z + dz) % 16] = True
        upper = meta["plateau_mask"]
        assert np.all(layer[upper & rim] == rock) and np.all(layer[upper & ~rim] == soil)
        # A seed on this ground could give a step without placing a brick.
        firm = terraces.orchard(Config(16, 16, 16), chem, number, 0, 0, True)[0].material.numpy()
        assert np.all(firm[:, terraces.TOP - 1, :][upper] == rock) and not np.any(firm == seed)
    agent, trial = checkpoint.initialize(0), climate.Trial(climate.Climate(8), 1, 16, "ecosystem", footholds=0)
    state, *_ = next(replace(trial, fixed=True).ecosystem().worlds(agent, world_sequence(1231, 2)))
    assert not torch.any(state.cells.material[:, :, terraces.TOP - 1][:, 1:-1, 1:-1] == soil)


def test_seasonal_control_changes_placement_alone_and_fixed_orchard_keeps_fruit():
    agent = checkpoint.initialize(0)
    trial = climate.Trial(climate.Climate(8), 1, 16, "ecosystem", footholds=0, separate=True)
    pairs = world_sequence(1231, 3)
    state, seeds, chem, cfg = next(trial.ecosystem().worlds(agent, pairs))
    control = replace(trial, allow_place=False)
    other, ids, _, disabled = next(control.ecosystem().worlds(agent, pairs))
    assert cfg.max_agents == 2 and state.bodies.alive.all()
    assert seeds == ids and torch.equal(state.key, other.key)
    assert torch.equal(state.cells.material, other.cells.material) and torch.equal(state.bodies.pos, other.bodies.pos)
    assert cfg.body.allow_place and disabled == replace(cfg, body=replace(cfg.body, allow_place=False))
    _, _, fixed, _ = next(replace(trial, fixed=True).ecosystem().worlds(agent, pairs))
    assert chem.max_age[chem.names.index("fruit")] > 0 and fixed.max_age[chem.names.index("fruit")] == 0
    assert not fixed.emit_chance[fixed.names.index("fruit")].any()
    rock = fixed.names.index("rock")
    for material in ("soil", "brick"):
        i = fixed.names.index(material)
        assert fixed.mass[i] == fixed.mass[rock] and fixed.hardness[i] == fixed.hardness[rock]
    assert chem.energy[chem.names.index("plant")] == fixed.energy[chem.names.index("plant")] == -1


def test_energy_window_counts_dead_bodies_and_scores_batched_and_single_policies_identically():
    track = np.zeros((3, 2, 4, 2, 17))
    track[..., 11] = 1
    track[:, :, :2, :, 9] = 100
    track[:, :, 2:, :, 9] = 40
    track[:, 1, 2:, 1, 11] = 0
    result = seasonal_evaluation.reserve(track, 100, 2)
    np.testing.assert_array_equal(result, [[40, 20]] * 3)
    np.testing.assert_array_equal(result[:, 1], seasonal_evaluation.reserve(track[:, 1], 100, 2))


@pytest.mark.parametrize(
    "option",
    [
        "--separate",
        "--lowland 1",
        "--footholds -1",
        "--footholds 0 --lowland -1",
        "--footholds 1 --fixed-orchard --lowland 2",
        "--score-from 1600",
    ],
)
def test_invalid_overrides_do_not_silently_change_the_trial(option):
    with pytest.raises(SystemExit):
        seasonal.parse_args(["--start", "agent", "--out", "run", *option.split()])


def test_every_orchard_option_reaches_the_trial():
    base = ["--start", "a", "--out", "r", "--footholds", "2"]
    trial = seasonal._trial(seasonal.parse_args([*base, "--separate", "--lowland", "1"]))
    assert (trial.footholds, trial.separate, trial.lowland, trial.fixed) == (2, True, 1, False)
    trial = seasonal._trial(seasonal.parse_args([*base, "--fixed-orchard"]))
    assert (trial.footholds, trial.separate, trial.lowland, trial.fixed) == (2, False, 0, True)


def test_terrace_recording_reconstructs_both_bodies_and_their_physics(tmp_path):
    args = seasonal.parse_args(
        [
            "--start",
            "a",
            "--out",
            "r",
            "--period",
            "8",
            "--years",
            "1",
            "--side",
            "16",
            "--footholds",
            "0",
            "--separate",
            "--score-from",
            "3",
        ]
    )
    trial = seasonal._trial(args)
    out = tmp_path / "winner"
    result = seasonal_evaluation.record(out, checkpoint.initialize(71), 8, trial, 7041, 2, score_from=3)
    with np.load(out / "seasonal/live.npz") as z:
        score = seasonal_evaluation.reserve(z["track"], trial.ecosystem().config.body.max_energy, 3)
        assert result["selection_reserve"] == score.mean()
        assert "worlds_fed_on_plateau" in result
        game = trial.ecosystem()
        for seed, mask in zip(z["seeds"], z["plateau"], strict=True):
            _, _, native = terraces.orchard(game.config.grid, compile_catalog(), int(seed), 0, 0, False, True)
            np.testing.assert_array_equal(mask, native["plateau_mask"])
    info = joint_catalog.describe(out)
    assert info["habitat"] == "terraces" and info["preview_type"] == "recorded"
    replay = joint.load(info, 1)
    replay.reset_state()
    for _ in range(replay.limit):
        replay.step_once()
    assert replay.status()["step"] == 8


def test_access_counts_both_agents_once_and_excludes_jumps_outside_the_orchard():
    mask = np.zeros((2, 16, 16), dtype=bool)
    mask[:, 8:13, 1:12] = True
    track = np.zeros((2, 4, 2, len(climate.FIELDS)))
    track[..., 5] = 1
    track[..., 6:9] = [4, 5, 6]
    track[..., 13] = 20
    track[0, 1:, 0, 6] = 8
    track[0, 2:, 1, 6] = 11
    track[1, :, 0, 6:9] = [8, 4, 2]
    track[1, :, 1, 6] = 8
    track[1, :, 1, 13] = 0
    # This agent eats on the lower ground and only then climbs. That is no meal on the plateau.
    track[1, 0, 1, 6:9], track[1, 0, 1, 13] = [4, 3, 6], 20
    assert seasonal_evaluation.orchard_access(track, mask) == {
        "reached_plateau": 3,
        "ate_on_plateau": 2,
        "worlds_fed_on_plateau": 1,
    }
