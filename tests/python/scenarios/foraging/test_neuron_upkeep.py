"""Verify the metabolic cost of recurrent neurons, including inheritance, death and archived playback."""

import json
from dataclasses import replace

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
    rollout,
    search,
    seasonal,
    seasonal_evaluation,
    steering,
)
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice
from evolutionary_neural_networks.scenarios.stage_common import world_sequence
from evolutionary_neural_networks.viewer import joint, joint_catalog


def _parent():
    agent = checkpoint.initialize(37)
    return replace(
        agent,
        lifetime_rate=0.56,
        voice=Voice(torch.zeros(WIDTH)),
        feedback=torch.zeros(search.BASE - WIDTH),
        credit_rule=credit.initial(agent.weights, "energy"),
        steering=torch.zeros(steering.WIDTH),
    )


def _grow(parent):
    return lineage.Family.sample(parent, 19, 2, mut_add_neuron=1, mut_del_neuron=0)


def _trial(price):
    return climate.Trial(climate.Climate(8, low=20), years=1, side=12, hidden_cost=price)


def test_deleting_one_hidden_neuron_leaves_archive_and_reference_intact():
    parent = _grow(_parent()).member(1)
    family = _grow(parent)
    archive = diversity.Archive()
    archive.refresh(family, 1, [(0, 0), (0, 0)], np.array([[1.0, 2.0]]))
    base = "--start a --out b --continual --children 3 --mut-add-neuron 0 --hidden-cost 0".split()
    args = seasonal.parse_args([*base, "--mut-del-neuron", "1"])
    assert seasonal._trial(args).hidden_cost == 0
    assert args.mut_add_neuron == 0
    group, _, source = seasonal._offspring(parent, archive, 2, np.random.default_rng(3), args)
    assert source["index"] == 1
    assert _trial(1).upkeep(group.brains).tolist() == [1, 2, 1, 1]
    assert _trial(1).upkeep(archive.entries[(0, 0)].agent.genome).item() == 2
    args = seasonal.parse_args([*base, "--mut-del-neuron", "0"])
    untouched, _, _ = seasonal._offspring(parent, archive, 2, np.random.default_rng(3), args)
    assert _trial(1).upkeep(untouched.brains).tolist() == [1, 2, 2, 2]
    assert torch.equal(group.action, untouched.action)


def test_incumbent_parent_gives_the_donor_slot_to_another_mutation():
    parent = _grow(_parent()).member(1)
    archive = diversity.Archive()
    archive.refresh(_grow(parent), 1, [(0, 0), (0, 0)], np.array([[1.0, 2.0]]))
    flags = "--start a --out b --continual --children 3 --mut-add-neuron 0 --mut-del-neuron 1"
    args = seasonal.parse_args([*flags.split(), "--incumbent-parent"])
    assert args.fresh_archive and not args.archive_worlds
    for generation in (1, 2):
        group, _, source = seasonal._offspring(parent, archive, generation, np.random.default_rng(3), args)
        assert source is None
        assert _trial(1).upkeep(group.brains).tolist() == [1, 0, 0, 0]
    assert _trial(1).upkeep(archive.entries[(0, 0)].agent.genome).item() == 2


def test_wiring_only_children_can_replace_the_donor_but_cannot_replace_a_pending_nominee():
    flags = "--start a --out b --continual --children 2 --wiring-edits 1 --incumbent-parent".split()
    with pytest.raises(SystemExit):
        seasonal.parse_args(flags)
    assert seasonal.parse_args([*flags, "--confirmation-batches", "0"]).children == 2


@pytest.mark.parametrize("invalid", ["-0.01", "nan", "inf"])
def test_invalid_hidden_cost_cannot_start_a_run(invalid):
    with pytest.raises(SystemExit):
        seasonal.parse_args(["--start", "a", "--out", "b", "--hidden-cost", invalid])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.slow)])
def test_upkeep_reaches_learning_and_reserve_for_each_sibling_and_partner(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    with torch.device(device), torch.no_grad():
        family = _grow(_parent())
        trial = _trial(0.125)
        if device == "cuda":
            trial = replace(trial, climate=replace(trial.climate, period=68))
        batch = continual.Batch()
        free = lineage.simulate(family, replace(trial, hidden_cost=0), 7, 2, learning=batch, record=True)
        before = batch.finish()
        paid = lineage.simulate(family, trial, 7, 2, learning=batch, record=True)
        change = batch.finish()
    a, b = free["track"], paid["track"]
    np.testing.assert_array_equal(a[:, 0], b[:, 0])
    np.testing.assert_array_equal(free["actions"][:, :, 0], paid["actions"][:, :, 0])
    np.testing.assert_array_equal(a[:, :, 0, :, 3], b[:, :, 0, :, 3])
    np.testing.assert_allclose(a[:, 1, 0, :, 9] - b[:, 1, 0, :, 9], 0.125, atol=1e-5)
    np.testing.assert_array_equal(b[..., 14], (b[..., 9] - b[..., 3]) * b[..., 5])
    assert change.steps == b[..., 5].sum()
    assert not torch.equal(before.action, change.action)


def test_charge_only_living_bodies_and_settle_starvation_before_scoring(monkeypatch):
    body = replace(benchmark.CONFIG.body, initial_energy=15.0, max_health=1.0)
    monkeypatch.setattr(benchmark, "CONFIG", replace(benchmark.CONFIG, body=body))
    agent = _grow(_parent()).member(1)
    trial = _trial(200)
    initial, *_ = next(trial.ecosystem().worlds(agent, world_sequence(7, 1)))
    alive = torch.tensor([[True, False]])
    state = initial.replace(bodies=initial.bodies.replace(alive=alive))
    assert rollout.pay_upkeep(state, None) is state
    charged = rollout.pay_upkeep(state, torch.tensor([[0.25, 2.0]]))
    assert charged.bodies.energy.tolist() == [[14.75, 15.0]]
    assert state.bodies.energy.tolist() == [[15.0, 15.0]]
    batch = continual.Batch()
    data = climate.collect(agent, trial, 7, 1, learning=batch)
    track = data["track"][0]
    assert not track[0, :, 11].any()
    np.testing.assert_array_equal(track[0, :, 14], -15)
    assert not track[1:, :, 14].any()
    assert batch.finish().steps == 2


@pytest.mark.parametrize("cost", [0.0, 0.0025])
def test_viewer_replays_original_and_charged_recordings(tmp_path, cost):
    agent = _grow(_parent()).member(1)
    folder = tmp_path / "g0000"
    seasonal_evaluation.record(folder, agent, 0, _trial(cost), 80, 1, learning=continual.Batch())
    path = folder / "seasonal/manifest.json"
    manifest = json.loads(path.read_text())
    assert manifest["settings"]["hidden_cost"] == cost
    if not cost:
        del manifest["settings"]["hidden_cost"]
        path.write_text(json.dumps(manifest))
    item = joint_catalog.describe(folder)
    assert item["options"]["trial"].hidden_cost == cost
    scene = joint.load(item, 0)
    state = scene.initial
    for step in range(scene.limit):
        state, _ = scene._checked_step(state, step)
