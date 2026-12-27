"""Batch immutable state records and transfer results to host memory for storage or display."""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Self, dataclass_transform

import numpy as np
import torch
from torch.utils._pytree import register_dataclass, tree_leaves, tree_map

__all__ = ["TensorRecord", "as_numpy", "tensor_record", "tree_leaves", "tree_map", "tree_stack"]


@dataclass(frozen=True)
class TensorRecord:
    """A record whose tensor fields can be updated independently."""

    def replace(self, **changes) -> Self:
        return replace(self, **changes)


@dataclass_transform(frozen_default=True, field_specifiers=(field,))
def tensor_record[T: TensorRecord](cls: type[T]) -> type[T]:
    """Register a dataclass so vmap treats its values as separate inputs."""
    record = dataclass(frozen=True)(cls)
    register_dataclass(record)
    return record


def tree_stack[T](items: Sequence[T], dim: int = 0) -> T:
    """Stack corresponding tensors of records with the same structure."""
    return tree_map(lambda *xs: torch.stack(xs, dim=dim), *items)


def as_numpy(value, dtype=None) -> np.ndarray:
    """Convert for display or NumPy I/O, expanding bfloat16 when NumPy has no native type for it."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        if value.dtype == torch.bfloat16:
            value = value.float()
        value = value.numpy()
    return np.asarray(value, dtype=dtype)


def updated(source: torch.Tensor, index, value) -> torch.Tensor:
    """Edit a copy so parents and previous frames still hold their original data."""
    result = source.clone()
    result[index] = value
    return result
