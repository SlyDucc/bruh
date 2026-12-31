"""Check that seasonal options, the sensed wind and each sibling's heating weights reach the physical step."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import (
    checkpoint,
    climate,
    credit,
    lineage,
    search,
    seasonal,
    thermogenesis,
    wind,
)
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice
from evolutionary_neural_networks.scenarios.foraging.weather import Climate, Weather
from evolutionary_neural_networks.scenarios.stage_common import world_sequence

ARGS = ["--start", "agent", "--out", "run"]
SPEED = len(thermogenesis.BODY) + wind.CHANNELS.index("speed")


def _forager():
    agent = checkpoint.initialize(27)
    return replace(
        agent,
        lifetime_rate=0.56,
        voice=Voice(torch.zeros(WIDTH)),
        feedback=torch.zeros(search.BASE - WIDTH),
        credit_rule=credit.initial(agent.weights),
        wind_weights=torch.zeros(wind.width(agent.brain.config.projection_width)),
        heat_weights=torch.zeros(thermogenesis.width(agent.brain.m)),
    )


@pytest.mark.parametrize(
    ("model", "expected"),
    [("exchange-v5", (True, True)), ("exchange-v4", (True, False)), ("exchange-v3", (False, False))],
)
def test_options_and_heat_model_reach_sim(model, expected):
    options = ["--max-active", "0.375", "--summer-steps", "8", "--compacted-soil", "--heat-model", model]
    trial = seasonal._trial(seasonal.parse_args([*ARGS, *options]))
    assert trial.compacted_soil and trial.climate.summer_steps == 8
    state, seeds, chem, _ = next(trial.ecosystem().worlds(checkpoint.initialize(27), world_sequence(1, 1)))
    assert chem.hardness[chem.names.index("soil")] == chem.hardness[chem.names.index("rock")]
    heat = Weather.prepare(trial.climate, state.cells, chem, seeds).apply(state)[1]
    assert (heat.loss_response, heat.simultaneous) == expected and heat.max_active == 0.375


def test_each_decision_uses_the_wind_of_the_previous_step():
    agent = _forager()
    agent.heat_weights[SPEED] = 1
    trial = climate.Trial(Climate(16, max_active=0.25), years=1, habitat="wind_plain")
    data = climate.collect(agent, trial, 1123, 2, detail=False, record=True)
    effort, speed = data["heating"][..., 0], data["heat"][..., wind.SPEED]
    assert not effort[:, 0].any() and effort[:, 1:].any()
    np.testing.assert_allclose(effort[:, 1:], np.clip(speed[:, :-1] / wind.REFERENCE_SPEED, 0, 1), rtol=1e-6)


def test_siblings_inherit_mutate_and_use_their_own_heating_weights():
    family = lineage.Family.sample(_forager(), 19, 3)
    for rows in (family.wind, family.heating):
        assert not rows[0].any() and rows[1:].any(-1).all() and not torch.equal(rows[1], rows[2])
    heating = torch.zeros_like(family.heating)
    heating[:, 0] = torch.tensor([0.0, 0.5, 1.0])
    trial = climate.Trial(Climate(8, max_active=0.25), years=1, habitat="wind_plain")
    data = lineage.simulate(replace(family, heating=heating), trial, 88, 2, record=True)
    for sibling, effort in enumerate((0, 0.5, 1)):
        assert (data["heating"][:, sibling, ..., 0] == effort).all()


def test_the_founder_gets_the_requested_learning_rule_and_heating(tmp_path):
    source = tmp_path / "source"
    checkpoint.save(source, replace(_forager(), wind_weights=None, heat_weights=None), 3)
    argv = ["--start", str(source), "--out", str(tmp_path / "out")]
    plain = seasonal._founder(seasonal.parse_args(argv))
    assert plain.credit_rule.numel() == credit.WIDTH and plain.heat_weights is None
    asked = seasonal._founder(seasonal.parse_args([*argv, "--credit-mode", "energy", "--max-active", "0.5"]))
    assert asked.credit_rule.numel() == credit.ENERGY_WIDTH
    assert asked.heat_weights is not None and not asked.heat_weights.any()
