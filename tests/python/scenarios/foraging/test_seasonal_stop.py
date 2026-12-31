"""Check that stopping extinct seasonal batches preserves paired selection, archive bins and life histories."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import (
    benchmark,
    checkpoint,
    climate,
    credit,
    diversity,
    lineage,
    search,
    seasonal_evaluation,
    steering,
    wind,
)
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice
from evolutionary_neural_networks.scenarios.world import rollout


@pytest.fixture(scope="module", params=["cpu", pytest.param("cuda", marks=pytest.mark.slow)])
def family(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    with torch.device(request.param), torch.no_grad():
        agent = checkpoint.initialize(37)
        parent = replace(
            agent,
            lifetime_rate=0.56,
            voice=Voice(torch.zeros(WIDTH)),
            feedback=torch.zeros(search.BASE - WIDTH),
            credit_rule=credit.initial(agent.weights),
            wind_weights=torch.zeros(wind.width(agent.brain.config.projection_width)),
            steering=torch.zeros(steering.WIDTH),
        )
        return lineage.Family.sample(parent, 19, 2)


def _period(family, monkeypatch):
    if family.action.is_cuda:
        return 65
    monkeypatch.setattr(rollout, "_EXTINCTION_INTERVAL", 2)
    return 13


def _decisions(data, start):
    reserve = seasonal_evaluation.reserve(data["track"], benchmark.CONFIG.body.max_energy, start)
    winner, margins = diversity.paired_winner(reserve[:2], 1.5)
    bins = diversity.niches(data, 2)
    traces = []
    for child in range(reserve.shape[1]):
        group = {name: data[name][:, child] for name in ("track", "edits", "target")}
        for world in range(len(reserve)):
            for slot in range(2):
                traces.append(seasonal_evaluation.trace({**group, "seeds": data["seeds"]}, world, slot))
    return reserve.tobytes(), margins.tobytes(), winner, bins, traces


def test_extinct_siblings_preserve_selection_and_the_fatal_step(monkeypatch, family):
    # Start near winter with little health so death leaves a positive reserve.
    body = replace(benchmark.CONFIG.body, temp_comfort_lo=18.0, max_health=3.0, temp_harm_rate=0.7)
    monkeypatch.setattr(benchmark, "CONFIG", replace(benchmark.CONFIG, body=body))
    clock = climate.Climate(_period(family, monkeypatch), low=-30, offset=3, max_shiver=0.5)
    trial = climate.Trial(clock, years=1, side=12, habitat="wind_plain", explore=1)
    played = []

    def observed(*args, **kwargs):
        final, data = rollout.run_steps(*args, **kwargs)
        played.append(data["track"].shape[1])
        return final, data

    monkeypatch.setattr(lineage, "run_steps", observed)
    with torch.device(family.action.device), torch.no_grad():
        full = lineage.simulate(family, trial, 28, 2, panel=(70, 1), record=True)
        shorter = lineage.simulate(family, trial, 28, 2, panel=(70, 1), record=True, stop_on_extinction=True)
    length, cutoff = played
    assert cutoff < length == clock.period
    assert full["track"][:, :, cutoff:, :, 9].any()  # Death can leave energy in the body.
    assert not full["track"][:, :, cutoff:, :, 5].any()
    np.testing.assert_array_equal(full["seeds"], shorter["seeds"])
    for key in full.keys() - {"seeds"}:
        assert full[key].shape == shorter[key].shape
        np.testing.assert_array_equal(full[key][:, :, :cutoff], shorter[key][:, :, :cutoff])
        assert not shorter[key][:, :, cutoff:].any()
    for start in (0, 3, cutoff, length - 1):
        assert _decisions(full, start) == _decisions(shorter, start)


def test_one_remaining_panel_body_keeps_the_batch_and_its_odd_tail(monkeypatch, family):
    trial = climate.Trial(climate.Climate(_period(family, monkeypatch), low=20), years=1, side=12, habitat="wind_plain")

    def survivor(state, *args, **kwargs):
        alive = torch.zeros_like(state.bodies.alive)
        alive[-1, -1] = True
        state = state.replace(bodies=state.bodies.replace(alive=alive))
        return rollout.run_steps(state, *args, **kwargs)

    monkeypatch.setattr(lineage, "run_steps", survivor)
    with torch.device(family.action.device), torch.no_grad():
        full = lineage.simulate(family, trial, 28, 2, panel=(70, 1), record=True)
        actual = lineage.simulate(family, trial, 28, 2, panel=(70, 1), record=True, stop_on_extinction=True)
    assert full["track"][:, :, -1, :, 11].sum() == 1
    for key in full:
        np.testing.assert_array_equal(actual[key], full[key])
