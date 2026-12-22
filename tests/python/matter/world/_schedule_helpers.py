"""Shared helpers for the rate-schedule contract tests: bit-exact tree compare and jaxpr primitive counts."""

import jax
import jax.numpy as jnp
import numpy as np


def _raw(arr) -> np.ndarray:
    """Return raw integer bits for one host leaf, so bf16 and float32 compare exactly."""
    leaf = jnp.asarray(arr)
    if leaf.dtype == jnp.bfloat16:
        return np.asarray(leaf.view(jnp.uint16))
    if leaf.dtype == jnp.float32:
        return np.asarray(leaf.view(jnp.uint32))
    return np.asarray(leaf)


def _assert_same_tree(first, second, label: str) -> None:
    """Assert two pytrees match bit for bit leaf by leaf, with shape checks."""
    first_leaves, second_leaves = jax.tree.leaves(first), jax.tree.leaves(second)
    assert len(first_leaves) == len(second_leaves), f"{label}: leaf count differs"
    for index, (leaf_first, leaf_second) in enumerate(zip(first_leaves, second_leaves, strict=True)):
        first_raw, second_raw = _raw(leaf_first), _raw(leaf_second)
        msg = f"{label}: leaf {index} shape {first_raw.shape} != {second_raw.shape}"
        assert first_raw.shape == second_raw.shape, msg
        np.testing.assert_array_equal(first_raw, second_raw, err_msg=f"{label}: leaf {index}")


def _count_primitives(jaxpr, counts: dict, times: int = 1) -> dict:
    """Count every primitive run by a jaxpr, with nested sub-jaxprs. A scan body counts once for each iteration."""
    for eqn in jaxpr.eqns:
        counts[eqn.primitive.name] = counts.get(eqn.primitive.name, 0) + times
        inner = times * eqn.params["length"] if eqn.primitive.name == "scan" else times
        stack = list(eqn.params.values())
        while stack:
            value = stack.pop()
            if hasattr(value, "eqns"):
                _count_primitives(value, counts, inner)
            elif isinstance(value, dict):
                stack.extend(value.values())
            elif isinstance(value, (list, tuple)):
                stack.extend(value)
    return counts
