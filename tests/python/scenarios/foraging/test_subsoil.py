"""Check that water in a buried strip changes the reserve under an otherwise paired starting plain."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import (
    benchmark,
    checkpoint,
    recording,
    seasonal,
    seasonal_evaluation,
    steering,
)
from evolutionary_neural_networks.scenarios.stage_common import world_sequence
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.sim_adapter.generation import generate_world
from evolutionary_neural_networks.viewer import joint, joint_catalog

ARGS = ["--start", "input", "--out", "output", "--period", "16", "--years", "1", "--compacted-soil"]


def _trial():
    args = seasonal.parse_args([*ARGS, "--subsoil-saturation", "1", "--subsoil-width", "15"])
    return seasonal._trial(args)


def _opening(trial):
    agent = checkpoint.initialize(0)
    state, _, chem, _ = next(trial.ecosystem().worlds(agent, world_sequence(463000, 2)))
    return state.cells, state.bodies.pos, chem


def test_stored_water_leaves_random_spawn_crops_and_wood_unchanged():
    trial = _trial()
    wet, spawns, chem = _opening(trial)
    dry, dry_spawns, _ = _opening(replace(trial, subsoil_saturation=0))
    rock, plain_spawns, _ = _opening(seasonal._trial(seasonal.parse_args(ARGS)))
    mask = wet.material == chem.names.index("clay")
    assert mask.sum(dim=(1, 2, 3)).tolist() == [450, 450]
    assert mask[:, :, 1, :].sum().item() == 900
    assert torch.equal(wet.material, dry.material)
    assert torch.equal(wet.material[~mask], rock.material[~mask])
    assert torch.equal(wet.moisture[~mask], rock.moisture[~mask])
    assert torch.equal(wet.age, rock.age)
    assert dry.moisture[mask].eq(0).all()
    clay = chem.names.index("clay")
    assert wet.moisture[mask].eq(torch.round(chem.water_capacity[clay] * 255)).all()
    assert torch.equal(spawns, dry_spawns) and torch.equal(spawns, plain_spawns)


def test_benchmark_action_archive_retains_a_dry_clay_strip(tmp_path):
    game = replace(_trial().ecosystem(), subsoil_saturation=0, compacted_soil=False)
    commands = {"463000": np.zeros((3, 2, 13), dtype=np.float32)}
    benchmark.write_recording(tmp_path, game, commands, None, pairs=world_sequence(463000, 1))
    with np.load(tmp_path / recording.RECORDING) as archive:
        mix, *_ = recording.recorded_food(archive, game.habitat)
        assert mix.subsoil_saturation == 0 and mix.subsoil_width == 15
        assert recording.SUBSOIL_SATURATION in recording.METADATA_KEYS
        assert recording.SUBSOIL_WIDTH in recording.METADATA_KEYS


def test_width_can_be_omitted_for_a_whole_plain():
    grid, chem = Config(16, 16, 8), compile_catalog()
    result = generate_world(grid, chem, 1, preset="flat_forage", subsoil_saturation=0.5)
    cells = result.cells
    assert cells.material[1:-1, 1, 1:-1].eq(chem.names.index("clay")).all()
    with pytest.raises(ValueError, match="width requires"):
        generate_world(grid, chem, 1, preset="flat_forage", subsoil_width=1)


@pytest.mark.parametrize(
    "options",
    [
        ["--subsoil-width", "1"],
        ["--subsoil-saturation", "nan"],
        ["--subsoil-saturation", "-0.1"],
        ["--subsoil-saturation", "1.5"],
        ["--subsoil-saturation", "0", "--subsoil-width", "0"],
        ["--subsoil-saturation", "1", "--subsoil-width", "31"],
        ["--subsoil-saturation", "1", "--habitat", "wind_plain,wetland"],
        ["--subsoil-saturation", "1", "--footholds", "2"],
    ],
)
def test_invalid_layer_fails_before_training(options):
    with pytest.raises(SystemExit):
        seasonal.parse_args([*ARGS, *options])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.slow)])
def test_seasonal_replay_restores_the_buried_water(tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    path = tmp_path / "g0001"
    trial = _trial()
    with torch.no_grad(), torch.device(device):
        agent = replace(checkpoint.initialize(9), steering=torch.zeros(steering.WIDTH))
        seasonal_evaluation.record(path, agent, 1, trial, 463000, 2)
    item = joint_catalog.describe(path)
    assert item["options"]["trial"].subsoil_saturation == 1
    assert item["options"]["trial"].subsoil_width == 15
    replay = joint.load(item, 1)
    initial, _, _ = _opening(trial)
    assert torch.equal(replay.initial.cells.moisture[0], initial.moisture[1])
    replay.reset_state()
    for _ in range(replay.limit):
        replay.step_once()
