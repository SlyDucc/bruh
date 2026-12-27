"""Compare tensor trees from seeded replays, including float32 and bfloat16 bit patterns."""

import torch
from torch.utils._pytree import tree_flatten


def _raw(x: torch.Tensor) -> torch.Tensor:
    if x.dtype == torch.bfloat16:
        return x.view(torch.uint16)
    if x.dtype == torch.float32:
        return x.view(torch.int32)
    return x


def _assert_same_tree(first, second, label: str) -> None:
    """Assert two trees have the same structure and contain identical tensor data."""
    left, left_spec = tree_flatten(first)
    right, right_spec = tree_flatten(second)
    assert left_spec == right_spec, label
    for index, (a, b) in enumerate(zip(left, right, strict=True)):
        assert a.dtype == b.dtype, f"{label}, leaf {index}"
        torch.testing.assert_close(
            _raw(a), _raw(b), rtol=0, atol=0, msg=lambda msg, index=index: f"{label}, leaf {index}: {msg}"
        )
