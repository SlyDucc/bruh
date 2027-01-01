"""Check nested starting connectivity and offspring whose only mutation changes sparse wiring."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import (
    checkpoint,
    climate,
    continual,
    credit,
    diversity,
    lineage,
    search,
    seasonal,
    steering,
    wiring,
)
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice


def _parent():
    a = checkpoint.initialize(37)
    child = replace(
        a,
        lifetime_rate=0.56,
        voice=Voice(torch.zeros(WIDTH)),
        feedback=torch.zeros(search.BASE - WIDTH),
        steering=torch.zeros(steering.WIDTH),
        credit_rule=credit.initial(a.weights, "energy"),
    )
    return lineage.Family.sample(child, 327, 2, mut_add_neuron=1, mut_del_neuron=0).member(1)


def _args(*tokens):
    return seasonal.parse_args(["--start", "a", "--out", "b", "--continual", "--children", "6", *tokens])


def test_initial_fan_in_adds_nested_zero_weights_only_to_active_nodes(tmp_path):
    agent = _parent()
    original = agent.genome["conn_mask"].clone()
    assert wiring.expand(agent, 0, 1) is agent
    assert _args().initial_fan_in == _args().wiring_edits == 0
    checkpoint.save(tmp_path / "source", agent, 0)
    args = _args("--start", str(tmp_path / "source"), "--initial-fan-in", "8")
    small = seasonal._founder(args)
    large = wiring.expand(agent, 16, args.seed)
    for x, n in ((small, 8), (large, 16)):
        mask = x.genome["conn_mask"]
        assert torch.equal(mask.sum(-1), torch.maximum(original.sum(-1), agent.genome["node_mask"] * n))
        assert torch.equal(x.weights, agent.weights)
        for key, value in agent.genome.items():
            if key != "conn_mask":
                assert torch.equal(x.genome[key], value), key
    assert torch.equal(agent.genome["conn_mask"], original)
    assert (original <= small.genome["conn_mask"]).all()
    assert (small.genome["conn_mask"] <= large.genome["conn_mask"]).all()
    assert not torch.equal(wiring.expand(agent, 16, args.seed + 1).genome["conn_mask"], large.genome["conn_mask"])
    checkpoint.save(tmp_path / "larger", large, 1)
    assert torch.equal(checkpoint.initialize(0, tmp_path / "larger").genome["conn_mask"], large.genome["conn_mask"])
    with pytest.raises(ValueError, match="fan-in"):
        wiring.expand(agent, original.shape[-1] + 1, 1)


@pytest.mark.parametrize("with_donor", [False, True])
def test_wiring_challengers_copy_the_incumbent_even_on_archive_rounds(with_donor):
    agent = _parent()
    archive = diversity.Archive()
    if with_donor:
        source = lineage.Family.sample(agent, 19, 2, mut_add_neuron=1, mut_del_neuron=0)
        archive.refresh(source, 1, [(0, 0), (0, 0)], np.array([[1.0, 2.0]]))

    def sample(n):
        args = _args("--wiring-edits", str(n), "--context-mutation")
        return seasonal._offspring(agent, archive, 2, np.random.default_rng(11), args)[0]

    base = sample(0)
    altered = sample(4)
    repeated = sample(4)
    for name, values in vars(altered).items():
        if torch.is_tensor(values):
            assert torch.equal(values[:-2], getattr(base, name)[:-2])
            assert torch.equal(values[-2:], values[:1].expand_as(values[-2:]))
    for k, v in altered.brains.items():
        assert torch.equal(v, repeated.brains[k])
        assert torch.equal(v[:-2], base.brains[k][:-2])
        if k not in ("conn_mask", "w0"):
            assert torch.equal(v[-2:], v[:1].expand_as(v[-2:]))
    links = altered.brains["conn_mask"]
    assert (links[-2:] - links[0]).sum((-1, -2)).tolist() == [4, -4]
    assert (links[-1] <= links[0]).all() and (links[0] <= links[-2]).all()
    assert not links[-2, agent.genome["node_mask"] == 0].any()
    assert torch.equal(altered.brains["w0"][-2], agent.genome["w0"])
    assert torch.equal(altered.brains["w0"][-1], agent.genome["w0"] * links[-1])
    assert torch.equal(links[0], agent.genome["conn_mask"])


def test_edits_stop_at_available_connections():
    agent = _parent()
    group = lineage.Family.sample(agent, 12, 3)
    wiring.challenge(group, group.brains["conn_mask"][0].numel(), 31)
    mask = group.brains["conn_mask"]
    assert torch.equal(mask[1], agent.genome["node_mask"][:, None].expand_as(mask[1]))
    assert not mask[2].any() and not group.brains["w0"][2].any()
    wiring.challenge(group, 4, 33)
    assert mask[1].sum() == mask[0].sum() + 4


@pytest.mark.parametrize("bad", ["--initial-fan-in -1", "--wiring-edits -2", "--wiring-edits 2 --children 2"])
def test_invalid_wiring_settings_fail_before_training(bad):
    with pytest.raises(SystemExit):
        _args(*bad.split())


def test_new_connections_preserve_the_first_action_then_learn_from_real_steps(monkeypatch):
    agent = _parent()
    larger = wiring.expand(agent, 8, 5)
    active = larger.genome["conn_mask"].bool() & ~agent.genome["conn_mask"].bool()
    observed = []
    transition = climate._step

    def capture(*args, **kwargs):
        after, data = transition(*args, **kwargs)
        observed.append(after.brain_carry["w"][..., active].clone())
        return after, data

    trial = climate.Trial(climate.Climate(8, low=20), years=1, side=12, hidden_cost=0.0025)
    controls = climate.collect(agent, trial, 7, 2, record=True, learning=continual.Batch())
    monkeypatch.setattr(climate, "_step", capture)
    batch = continual.Batch()
    expanded = climate.collect(larger, trial, 7, 2, record=True, learning=batch)
    np.testing.assert_array_equal(controls["actions"][:, 0], expanded["actions"][:, 0])
    assert not observed[0].any()
    assert observed[-1].abs().max() > 0
    assert batch.finish().steps == expanded["track"][..., 5].sum()
