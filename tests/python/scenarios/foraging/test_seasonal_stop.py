"""Check that stopping extinct seasonal batches preserves paired selection, archive bins and life histories."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import (
    benchmark,
    checkpoint,
    climate,
    continual,
    credit,
    diversity,
    lineage,
    search,
    seasonal,
    seasonal_evaluation,
    steering,
    thermogenesis,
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
        heating = torch.zeros(thermogenesis.width(agent.brain.m))
        heating[0] = 0.25
        parent = replace(
            agent,
            lifetime_rate=0.56,
            voice=Voice(torch.zeros(WIDTH)),
            feedback=torch.zeros(search.BASE - WIDTH),
            credit_rule=credit.initial(agent.weights),
            wind_weights=torch.zeros(wind.width(agent.brain.config.projection_width)),
            steering=torch.zeros(steering.WIDTH),
            heat_weights=heating,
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
    bins = diversity.niches(data, 2), diversity.fresh_niches(data)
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
    clock = climate.Climate(_period(family, monkeypatch), low=-30, offset=3, max_shiver=0.5, max_active=0.25)
    trial = climate.Trial(clock, years=1, side=12, habitat="wind_plain", explore=1)
    played = []

    def observed(requests):
        results = rollout.run_batches(requests)
        played.extend(data["track"].shape[1] for _, data in results)
        return results

    monkeypatch.setattr(lineage, "run_batches", observed)
    with torch.device(family.action.device), torch.no_grad():
        full = lineage.simulate(family, trial, 28, 2, panel=(70, 1), record=True)
        shorter = lineage.simulate(family, trial, 28, 2, panel=(70, 1), record=True, stop_on_extinction=True)
    length, cutoff = played
    assert cutoff < length == clock.period
    assert full["heating"][..., 1].sum() > 0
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

    def survivor(requests):
        (request,) = requests
        state = request.state
        alive = torch.zeros_like(state.bodies.alive)
        alive[-1, -1] = True
        state = state.replace(bodies=state.bodies.replace(alive=alive))
        return rollout.run_batches([replace(request, state=state)])

    monkeypatch.setattr(lineage, "run_batches", survivor)
    with torch.device(family.action.device), torch.no_grad():
        full = lineage.simulate(family, trial, 28, 2, panel=(70, 1), record=True)
        actual = lineage.simulate(family, trial, 28, 2, panel=(70, 1), record=True, stop_on_extinction=True)
    assert full["track"][:, :, -1, :, 11].sum() == 1
    for key in full:
        np.testing.assert_array_equal(actual[key], full[key])


def _empty_rollout(device):
    bodies = SimpleNamespace(alive=torch.zeros((1, 2), device=device, dtype=torch.bool))
    state = SimpleNamespace(tick=torch.zeros(1, device=device), bodies=bodies)

    def transition(current, *args, **kwargs):
        return current, {"alive": current.bodies.alive}

    return rollout.run_steps(state, {}, None, None, None, 65, transition=transition, stop_on_extinction=True)[1]


def test_outer_compilation_preserves_a_static_time_axis(monkeypatch):
    assert _empty_rollout("cpu")["alive"].shape == (1, 64, 2)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert _empty_rollout("cpu")["alive"].shape == (1, 65, 2)


@pytest.mark.slow
def test_outer_capture_never_reads_a_host_scalar():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    assert _empty_rollout("cuda")["alive"].shape == (1, 64, 2)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        data = _empty_rollout("cuda")
    graph.replay()
    assert data["alive"].shape == (1, 65, 2) and not data["alive"].any()


def test_selection_keeps_edits_and_inputs_without_the_viewer_history(family):
    steps = 65 if family.action.is_cuda else 4
    clock = climate.Climate(steps, low=20, high=30, solar_peak=0.75, max_active=0.15)
    trial = climate.Trial(clock, years=1, side=12, habitat="ecosystem", map_mix=(1, 1, 1, 1), harvest_every=4)
    settings = dict(panel=(29, 2), stop_on_extinction=True, capture_inputs=True)
    with torch.device(family.action.device), torch.no_grad():
        full = lineage.simulate(family, trial, 63, 2, record=True, **settings)
        selected = lineage.simulate(family, trial, 63, 2, capture_edits=True, streams=2, **settings)
    assert selected.keys() == {"seeds", "track", "target", "edits", "mobility"}
    assert {"actions", "heat", "heating", "pose", "solar"}.issubset(full)
    for key, values in selected.items():
        assert values.shape == full[key].shape and values.dtype == full[key].dtype
        assert values.tobytes() == full[key].tobytes(), key
    assert _decisions(full, 1) == _decisions(selected, 1)


def test_independent_batches_keep_private_updates_and_finish_on_their_own_clock(family, monkeypatch):
    body = replace(benchmark.CONFIG.body, temp_comfort_lo=18.0, max_health=3.0, temp_harm_rate=0.7)
    monkeypatch.setattr(benchmark, "CONFIG", replace(benchmark.CONFIG, body=body))
    period = _period(family, monkeypatch)
    cold = climate.Climate(period, low=-30, offset=3, max_shiver=0.5, max_active=0.25)
    warm = climate.Climate(period + 2, low=20, max_active=0.25)
    trials = [
        lineage.TrialBatch(climate.Trial(cold, years=1, side=12, habitat="wind_plain", explore=1), 28, 2, (70, 1)),
        lineage.TrialBatch(climate.Trial(warm, years=1, side=12, habitat="wind_plain", explore=1), 91, 2),
    ]
    streams = []
    advance = rollout._advance

    def check_independence(replays):
        streams.append(len({r.stream for r in replays}))
        return advance(replays)

    monkeypatch.setattr(rollout, "_advance", check_independence)
    with torch.device(family.action.device), torch.no_grad():
        parent = replace(family.parent, credit_rule=credit.initial(family.parent.weights, "energy"))
        policies = lineage.Family.sample(parent, 19, 2)
        learning = continual.Batch()
        options = dict(stop_on_extinction=True, record=True, learning=learning)
        serial = lineage.simulate_many(policies, trials, **options)
        reference = learning.finish()
        concurrent = lineage.simulate_many(policies, trials, streams=2, **options)
        actual = learning.finish()
    if family.action.is_cuda and rollout._can_compile_cuda():
        assert streams == [1, 1, 2]
    assert not concurrent[0]["track"][:, :, -1, :, 5].any()
    assert concurrent[1]["track"][:, :, -1, :, 5].any()
    assert reference.steps == actual.steps == sum(result["track"][..., 5].sum() for result in concurrent)
    assert reference.bodies == actual.bodies == 20
    assert torch.equal(actual.action, reference.action)
    assert torch.equal(actual.steering, reference.steering)
    for expected, found in zip(serial, concurrent, strict=True):
        assert expected.keys() == found.keys()
        for name, values in expected.items():
            np.testing.assert_array_equal(values, found[name], err_msg=name)


def test_stream_count_must_be_positive(family):
    with pytest.raises(ValueError, match="at least one world stream"):
        lineage.simulate_many(family, [], streams=0)
    with pytest.raises(SystemExit):
        seasonal.parse_args("--start a --out b --world-streams 0".split())
