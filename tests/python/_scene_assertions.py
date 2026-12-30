"""Compare sandbox scenes and their concrete tensor records across the headless and viewer tests."""

from dataclasses import fields

import torch


def _assert_bits_equal(left, right, label):
    if left is None or right is None:
        assert left is right, label
        return
    assert left.shape == right.shape and left.dtype == right.dtype, label
    a = left.contiguous().view(torch.uint8)
    b = right.contiguous().view(torch.uint8)
    assert torch.equal(a.cpu(), b.cpu()), label


def assert_record_equal(left, right, label="", *, skip=()):
    assert type(left) is type(right), label
    for field in fields(left):
        name = field.name
        if name not in skip:
            _assert_bits_equal(getattr(left, name), getattr(right, name), f"{label}.{name}")


def assert_scene_equal(left, right, name="scene"):
    assert_record_equal(left.cells, right.cells, f"{name}.cells")
    assert_record_equal(left.bodies, right.bodies, f"{name}.bodies")
    _assert_bits_equal(left.rng_key, right.rng_key, f"{name}.rng_key")
    for key in ("seed", "tick", "step", "physics_ticks", "preset"):
        assert getattr(left, key) == getattr(right, key), f"{name}.{key}"
    for key in ("pass_enabled", "pass_rates", "agent_kinds"):
        assert tuple(getattr(left, key)) == tuple(getattr(right, key)), f"{name}.{key}"
