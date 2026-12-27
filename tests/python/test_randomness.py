"""Pin seeded PyTorch tensor streams across individual, flattened and nested brain batches."""

import pytest
import torch

from evolutionary_neural_networks import randomness as rng


def test_world_seed_words_and_folds():
    key = rng.key(0)
    expected = torch.tensor([[1797259609, -1715843330], [928981903, -841280227]], dtype=torch.int32)
    assert torch.equal(rng.split(key), expected)
    assert torch.equal(rng.fold_in(key, 1), expected[1])
    assert torch.equal(rng.key(0xFFFFFFFF), torch.tensor([0, -1], dtype=torch.int32))


@pytest.mark.parametrize(
    "draw",
    [
        lambda k: rng.normal(k, (7, 3)),
        lambda k: rng.randint(k, (4,), -3, 11),
        lambda k: rng.fold_in(k, 31),
        lambda k: rng.permutation(k, 2000),
        lambda k: rng.uniform(k, ()),
    ],
)
def test_nested_batch_replays_same_streams(draw):
    keys = rng.split(rng.key(2), 6)
    single = torch.stack([draw(k) for k in keys])
    assert torch.equal(single, torch.vmap(draw)(keys))
    nested = torch.vmap(torch.vmap(draw))(keys.reshape(2, 3, 2))
    assert torch.equal(single, nested.flatten(0, 1))


def test_key_shape_and_dtype_are_checked():
    with pytest.raises(ValueError, match="int32"):
        rng.split(torch.zeros(2))
    with pytest.raises(ValueError, match="final dimension"):
        rng.split(torch.zeros(3, dtype=torch.int32))
