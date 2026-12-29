"""Check how growing brains inherit and mutate residual matrices and gates."""

from dataclasses import replace

import pytest
import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_crosser, growing_mutator

CONFIG = matter_brain_config(hidden_max=4, n_outputs=3, residual_layers=0, projection_width=0)
KEYS = randomness.split(randomness.key(7), 48)


def test_crossover_inherits_each_matrix_and_gate_together():
    parent = GrowingBrain(CONFIG).init(randomness.key(1), None, None)
    other = {k: v if k.endswith("_mask") else v + 1 for k, v in parent.items()}
    cross = torch.vmap(growing_crosser(CONFIG), in_dims=(0, None, None))
    baseline = cross(KEYS, parent, other)
    m = CONFIG.hidden_max + CONFIG.n_outputs
    matrices = torch.arange(2 * m * m, dtype=torch.float32).reshape(2, m, m) + 1
    gates = torch.tensor([0.25, 0.5])
    one = dict(parent, layer_w=matrices, layer_gate=gates)
    two = dict(other, layer_w=-matrices, layer_gate=-gates)
    children = cross(KEYS, one, two)

    signs = children["layer_gate"].sign()
    assert set(map(tuple, signs.tolist())) == {(-1, -1), (-1, 1), (1, -1), (1, 1)}
    assert torch.equal(children["layer_gate"], signs * gates)
    assert torch.equal(children["layer_w"], signs[..., None, None] * matrices)
    for name in baseline:
        assert torch.equal(children[name], baseline[name]), name


def test_mutation_perturbs_identity_matrices_and_zero_gates_without_shifting_other_draws():
    key = randomness.key(2)
    parent = GrowingBrain(CONFIG).init(key, None, None)
    layered = GrowingBrain(replace(CONFIG, residual_layers=2)).init(key, None, None)
    mutate = torch.vmap(growing_mutator(CONFIG), in_dims=(0, None, None))
    children = mutate(KEYS, layered, 0.05)
    baseline = mutate(KEYS, parent, 0.05)
    for name in baseline:
        assert torch.equal(children[name], baseline[name]), name
    for name in ("layer_gate", "layer_w"):
        noise = children[name] - layered[name]
        assert (noise.std(dim=0) > 0).all()
        assert not torch.equal(noise[:, 0], noise[:, 1])
        assert noise.std() == pytest.approx(0.05, rel=0.3)
    archived = mutate(KEYS, dict(sorted(layered.items())), 0.05)
    for name in children:
        assert torch.equal(children[name], archived[name]), name
