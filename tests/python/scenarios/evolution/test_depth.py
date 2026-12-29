"""Check inherited depth and per-child mutation at fixed hidden width."""

import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.mutate.mutation import perturb
from evolutionary_neural_networks.scenarios.evolution.depth import DepthMutation, DepthTrial
from evolutionary_neural_networks.scenarios.evolution.evolve import evolve_with_elites


def _projected(depth=1, pop=4):
    return {
        "node_mask": torch.ones(pop, 2),
        "input_w": torch.zeros(pop, 3, 5),
        "layer_count": torch.full((pop,), depth),
        "layer_gate": torch.ones(pop, depth),
        "layer_w": torch.ones(pop, depth, 3, 3),
        "bias": torch.arange(pop, dtype=torch.float32),
    }


def _breed(batch, depth, *, std=0.0, winners=(0,)):
    def mutate(key, genome, std):
        return perturb(key, genome, std, ("node_mask",), None)

    scores = torch.zeros(len(batch["bias"]))
    for rank, winner in enumerate(winners):
        scores[winner] = len(winners) - rank
    return evolve_with_elites(batch, scores, rng.key(7), len(winners), std, mutate, prepare_children=depth)[0]


def test_qualification_uses_population_indices_and_addition_wins_over_deletion():
    batch = _projected(depth=2, pop=8)
    depth = DepthMutation(1, 1)
    depth.eligible = [i == 5 for i in range(8)]
    children = _breed(batch, depth, winners=(5, 4))
    assert children["bias"].tolist() == [5, 4, 4, 5, 4, 4, 4, 5]
    assert children["layer_count"].tolist() == [2, 2, 1, 3, 1, 1, 1, 1]
    assert depth.trial == DepthTrial(child=3, parent=5, capacity=2)
    assert not children["layer_gate"][:, -1].any()
    assert torch.equal(children["layer_w"][:, -1], torch.eye(3).expand(8, 3, 3))
    assert batch["layer_gate"].shape == (8, 2)

    for eligible in (None, [True, True] + [False] * 6):
        depth.eligible = eligible
        unchanged = _breed(batch, depth, winners=(5, 4))
        assert depth.trial is None
        assert unchanged["layer_count"].tolist() == [2, 2, 1, 1, 1, 1, 1, 1]
        assert unchanged["layer_gate"].shape == (8, 2)


@pytest.mark.parametrize("initial", [0, 1, 2])
def test_control_keeps_the_same_mutations_except_for_the_new_layer(initial):
    batch = _projected(depth=initial)
    depth = DepthMutation(1, 0, eligible=[True] * 4)
    grown = _breed(batch, depth, std=0.1, winners=(2,))
    trial = depth.trial
    assert trial == DepthTrial(child=3, parent=2, capacity=initial)
    control = trial.control(grown)
    assert grown["layer_count"].tolist() == [initial] * 3 + [initial + 1]
    assert grown["layer_gate"][3, -1] != 0
    assert (grown["layer_w"][3, -1] != torch.eye(3)).any()
    assert control["layer_count"].tolist() == [initial] * 4
    assert not control["layer_gate"][:, -1].any()
    assert torch.equal(control["layer_w"][:, -1], torch.eye(3).expand(4, 3, 3))
    for name in grown:
        assert control[name].shape == grown[name].shape
        assert torch.equal(control[name][:3], grown[name][:3])
        if name not in ("layer_count", "layer_gate", "layer_w"):
            assert torch.equal(control[name], grown[name])
    baseline = _breed(batch, DepthMutation(0, 0), std=0.1, winners=(2,))
    torch.testing.assert_close(trial.discard(control), baseline, rtol=0, atol=0)
    inherited = _breed(grown, DepthMutation(0, 0), winners=(3,))
    for name in grown:
        assert torch.equal(inherited[name], grown[name][3].expand_as(grown[name]))


def test_depth_varies_between_siblings_while_padding_stays_closed():
    depth = DepthMutation(0.4, 0.5, eligible=[True] * 32)
    batch = _breed(_projected(depth=2, pop=32), depth, std=0.1)
    assert set(batch["layer_count"].tolist()) == {1, 2, 3}
    assert batch["layer_count"].dtype == torch.int64
    for count in (1, 2):
        rows = batch["layer_count"] == count
        weights = batch["layer_w"][rows, count:]
        assert torch.equal(weights, torch.eye(3).expand_as(weights))
        assert not batch["layer_gate"][rows, count:].any()


def test_deletion_discards_weights_and_regrowth_reuses_the_slot():
    batch = _projected(depth=2)
    depth = DepthMutation(1, 1)
    shallow = _breed(batch, depth)
    assert shallow["layer_count"].tolist() == [2, 1, 1, 1]
    assert torch.equal(shallow["layer_w"][0], batch["layer_w"][0])
    assert torch.equal(shallow["layer_gate"][0], batch["layer_gate"][0])
    minimum = _breed(shallow, depth, winners=(1,))
    assert minimum["layer_count"].tolist() == [1] * 4
    depth.eligible = [True] * 4
    restored = _breed(minimum, depth)
    assert restored["layer_count"].tolist() == [1, 1, 1, 2]
    assert torch.equal(restored["layer_w"][:, :1], minimum["layer_w"])
    assert torch.equal(restored["layer_gate"][:, :1], minimum["layer_gate"])
    assert torch.equal(restored["layer_w"][:, 1], torch.eye(3).expand(4, 3, 3))
    assert not restored["layer_gate"][:, 1].any()
    trial = depth.trial
    assert trial is not None
    torch.testing.assert_close(trial.discard(trial.control(restored)), minimum)


@pytest.mark.parametrize("initial", [0, 2])
def test_legacy_parents_without_counts_inherit_the_full_old_depth(initial):
    batch = {"bias": torch.zeros(4), "node_mask": torch.ones(4, 2)}
    if initial:
        batch.update(layer_gate=torch.ones(4, initial), layer_w=torch.ones(4, initial, 2, 2))
    depth = DepthMutation(1, 0, eligible=[True] * 4)
    grown = _breed(batch, depth)
    assert grown["layer_count"].tolist() == [initial] * 3 + [initial + 1]
    assert torch.equal(grown["layer_w"][:, -1], torch.eye(2).expand(4, 2, 2))
    assert not grown["layer_gate"][:, -1].any()
    trial = depth.trial
    assert trial is not None
    restored = trial.discard(trial.control(grown))
    if initial:
        batch["layer_count"] = torch.full((4,), initial)
    torch.testing.assert_close(restored, batch)


def test_depth_mutation_skips_other_architectures_and_failed_add_draws():
    comparison = {"bias": torch.zeros(4)}
    depth = DepthMutation(1, 1, eligible=[True] * 4)
    torch.testing.assert_close(_breed(comparison, depth, std=0.1), _breed(comparison, DepthMutation(0, 0), std=0.1))
    assert depth.trial is None
    frozen = _breed(_projected(), DepthMutation(0.01, 0, eligible=[True] * 4))
    assert frozen["layer_count"].tolist() == [1] * 4
    assert frozen["layer_gate"].shape == (4, 1)


def test_effect_limit_sees_only_inherited_noise():
    def limit(genome, noise):
        assert "layer_count" not in noise
        assert not noise["layer_gate"][1:].any()
        assert not noise["layer_w"][1:].any()
        return 1.0

    genome = {name: value[0] for name, value in _projected(depth=3).items()}
    genome["layer_count"] = torch.tensor(1)
    genome["output_bias"] = torch.zeros(3)
    key = rng.key(5)
    child = perturb(key, genome, 0.1, ("node_mask",), limit)
    assert child["layer_gate"][0] != genome["layer_gate"][0]
    assert child["layer_gate"][1] == genome["layer_gate"][1]
    original = {name: genome[name] for name in ("bias", "output_bias")}
    plain = perturb(key, original, 0.1, (), None)
    for name in original:
        assert torch.equal(child[name], plain[name])


def test_surviving_elites_set_storage_even_if_depth_mutations_are_off():
    batch = _projected(depth=4)
    batch["layer_count"] = torch.tensor([1, 1, 2, 4])
    winners = _breed(batch, DepthMutation(0, 0), winners=(0, 2))
    assert winners["layer_gate"].shape == (4, 2)
    assert winners["layer_w"].shape == (4, 2, 3, 3)
    assert winners["layer_count"][:2].tolist() == [1, 2]
    assert torch.equal(winners["layer_w"][1, 0], batch["layer_w"][2, 0])
