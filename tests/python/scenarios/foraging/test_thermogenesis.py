"""Check voluntary heating, physical energy costs, compacted ground and replay of body decisions."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import (
    checkpoint,
    climate,
    seasonal,
    seasonal_evaluation,
    steering,
    thermogenesis,
    wind,
)
from evolutionary_neural_networks.scenarios.foraging.weather import Climate, Weather
from evolutionary_neural_networks.scenarios.stage_common import world_sequence
from evolutionary_neural_networks.scenarios.world import resolve_step
from evolutionary_neural_networks.viewer import joint, joint_catalog


def _plain(**options):
    trial = climate.Trial(Climate(16, max_active=0.25), years=1, habitat="wind_plain", **options)
    agent = checkpoint.initialize(27)
    state, seeds, chem, cfg = next(trial.ecosystem().worlds(agent, world_sequence(7111, 1)))
    heat = Weather.prepare(trial.climate, state.cells, chem, seeds).apply(state)[1]
    return state, heat, chem, cfg


def test_compaction_only_changes_soil_hardness_and_mass():
    state, _, chem, _ = _plain()
    compact, _, modified, _ = _plain(compacted_soil=True)
    assert torch.equal(compact.cells.material, state.cells.material)
    soil, rock = chem.names.index("soil"), chem.names.index("rock")
    assert torch.equal(chem.energy, modified.energy)
    for original, current in ((chem.mass, modified.mass), (chem.hardness, modified.hardness)):
        assert current[soil] == original[rock]
        expected = original.clone()
        expected[soil] = original[rock]
        assert torch.equal(current, expected)


def test_unfunded_or_missing_control_never_produces_extra_heat():
    state, heat, chem, cfg = _plain()
    heat = thermogenesis.command(heat, state, None, cfg.body)
    assert heat.effort.eq(0).all()
    controls = torch.zeros((1, 2, 13))
    quiet = resolve_step(state, controls, None, chem, cfg, heat=heat)[0]
    assert heat.active_cost.eq(0).all()
    weights = torch.zeros(2, thermogenesis.width(state.brain_carry["state"].shape[-1]))
    weights[:, 0] = torch.tensor([0.5, 2])
    warmed = thermogenesis.command(replace(heat, readings=torch.empty_like(heat.readings)), state, weights, cfg.body)
    active = resolve_step(state, controls, None, chem, cfg, heat=warmed)[0]
    cost = torch.tensor([[0.125, 0.25]])
    torch.testing.assert_close(warmed.active_cost, cost)
    torch.testing.assert_close(quiet.bodies.energy - active.bodies.energy, cost)
    losses = warmed.readings[..., 4] - heat.readings[..., 4]
    torch.testing.assert_close(active.bodies.body_temp - quiet.bodies.body_temp, cost - losses, atol=3e-6, rtol=0)
    state.bodies.energy.zero_()
    resolve_step(state, controls, None, chem, cfg, heat=warmed)
    assert warmed.active_cost.eq(0).all()


def test_senses_and_neural_activity_can_set_independent_commands():
    state, _, _, cfg = _plain()
    activity = state.brain_carry["state"]
    weights = torch.zeros(thermogenesis.width(activity.shape[-1]))
    assert thermogenesis.effort(state, weights, cfg.body).eq(0).all()
    weights[thermogenesis.BODY.index("temperature")] = -1
    state.bodies.body_temp[0] = torch.tensor([10, 25])
    assert thermogenesis.effort(state, weights, cfg.body).tolist() == [[0.5, 0]]
    activity.zero_()
    activity[0, 1, -1] = 1
    weights[-1] = 1
    assert thermogenesis.effort(state, weights, cfg.body).tolist() == [[0.5, 0.75]]
    weights[len(thermogenesis.BODY)] = -0.25
    state.brain_carry["wind"] = torch.tensor([[[wind.REFERENCE_SPEED, 0, 0], [0, 0, 0]]])
    state.bodies.alive[0, 1] = False
    assert thermogenesis.effort(state, weights, cfg.body).tolist() == [[0.25, 0]]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.slow)])
def test_viewer_replays_heating_and_checks_actual_energy_spent(tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    path = tmp_path / "g0012"
    trial = climate.Trial(Climate(16, max_active=0.25), years=1, habitat="wind_plain", compacted_soil=True)
    with torch.no_grad(), torch.device(device):
        old = checkpoint.initialize(28)
        weights = torch.zeros(thermogenesis.width(old.brain.m))
        weights[0] = 0.5
        agent = replace(old, steering=torch.zeros(steering.WIDTH), heat_weights=weights)
        stats = seasonal_evaluation.record(path, agent, 12, trial, 1123, 2)
    assert stats["active_energy"] == 2 and stats["winters"][0]["mean_effort"] == 0.5
    item = joint_catalog.describe(path)
    replay = joint.load(item, 1)
    replay.reset_state()
    for _ in range(replay.limit):
        replay.step_once()
        heat = json.loads(replay.state(-1)[1])["foraging"]["heat"]
        assert heat["heating"] == [[0.5, 0.125], [0.5, 0.125]]
    file = path / "seasonal/live.npz"
    with np.load(file) as saved:
        data = dict(saved)
    np.testing.assert_array_equal(data["track"][..., 14], data["track"][..., 9] - data["track"][..., 3])
    data["heating"][1, 0, 0, 1] = 0
    np.savez(file, **data)
    with pytest.raises(ValueError, match="heating cost differs at step 1"):
        joint.load(item, 1)
    np.savez(file, **{**data, "heating": data["heating"][..., :1]})
    assert joint_catalog.describe(path)["preview_type"] == "unavailable"


@pytest.mark.parametrize(
    "extra", [["--max-active", "inf"], ["--max-active", "-1"], ["--max-active", "1", "--heat-model", "legacy"]]
)
def test_invalid_effort_limits_fail_before_training(extra):
    with pytest.raises(SystemExit):
        seasonal.parse_args(["--start", "in", "--out", "out", *extra])
