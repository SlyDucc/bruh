"""Prove that the unrolled generator returns the random words of the JAX generator (ADR 0027).

The claim holds for every key and every counter. `tests/python/matter/test_draws.py` replays whole grids, which
checks the part outside this proof: the counter that each cell gets.
"""

import sys

import numpy as np
import pytest
from _jaxpr_z3 import symbols, translate
from _prover import counterexample, equal
from jax.extend import random as jax_generator

from evolutionary_neural_networks.matter import draws

INPUTS = [symbols(name, (), np.uint32) for name in ("key_0", "key_1", "x", "y")]


def _jax_rounds(*words):
    """Run the loop that JAX compiles on CPU. Only a private function of the generator's module holds it."""
    module = sys.modules[jax_generator.threefry_2x32.__module__]
    return module._threefry2x32_lowering(*words, use_rolled_loops=True)


def _claims() -> list:
    ours, _ = translate(draws.threefry, *INPUTS)
    reference, _ = translate(_jax_rounds, *INPUTS)
    return [claim for pair in zip(ours, reference, strict=True) for claim in equal(*pair)]


def test_unrolled_rounds_equal_the_jax_loop():
    claims = _claims()
    assert len(claims) == 2
    assert counterexample(claims) is None


@pytest.mark.parametrize(
    "name, wrong",
    [("_ROTATIONS", ((13, 15, 26, 6), (17, 29, 16, 25))), ("_KEY_PARITY", 0x1BD11BDB)],
)
def test_proof_rejects_a_wrong_constant(monkeypatch, name, wrong):
    monkeypatch.setattr(draws, name, wrong)
    assert counterexample(_claims()) is not None
