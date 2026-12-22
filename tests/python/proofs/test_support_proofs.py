"""Prove that the bit-packed support pass follows its reference for every column and neighborhood (ADR 0012)."""

import types

import jax.numpy as jnp
import numpy as np
import pytest
import z3
from _jaxpr_z3 import symbols, translate
from _prover import counterexample, equal, permutation

from evolutionary_neural_networks.matter.cells import Cells
from evolutionary_neural_networks.matter.physics import support
from evolutionary_neural_networks.matter.schema.base import SOLID

# Height 16 is the Stage 1 world. Its longer proofs run in the weekly suite.
HEIGHTS = [8, pytest.param(16, marks=pytest.mark.slow)]


def _fallen_rows(height: int):
    """Return the source rows of the reference and the packed fall. Each row has its own material."""

    def rows(fall):
        def run(state, density, temp, falls):
            material = jnp.arange(height, dtype=jnp.uint8)[None, :, None]
            ids = jnp.arange(height, dtype=jnp.int32)[None, :, None]
            chem = types.SimpleNamespace(state=state, density=density)
            return fall(Cells(material, temp, *[ids] * 6), chem, falls).charge

        return run

    state = symbols("state", (height,), np.uint8)
    falls = symbols("falls", (1, height, 1), np.bool_)
    column = (
        state,
        symbols("density", (height,), np.float32),
        symbols("temp", (1, height, 1), jnp.bfloat16),
        falls,
    )
    (slow,), slow_range = translate(rows(support._fall_solids), *column)
    (fast,), fast_range = translate(rows(support._fall_solids_bitpacked), *column)
    only_solids = [z3.Implies(fall, kind == SOLID) for fall, kind in zip(falls.flat, state.flat, strict=True)]
    return slow, fast, slow_range + fast_range, only_solids


@pytest.mark.parametrize("height", HEIGHTS)
def test_falling_solids_match_the_reference_and_conserve_cells(height):
    slow, fast, in_range, only_solids = _fallen_rows(height)
    claims = [z3.And(*equal(slow, fast)), *permutation(list(slow.ravel()))]
    assert counterexample([*claims, *in_range], *only_solids, floats=True) is None


def _flood(height: int) -> list:
    """Compare the cells within distance `k` after the reference scan and after the packed flood."""

    def scan(distance, solid, k):
        return support._vertical_up(distance, solid) <= k

    def flood(distance, solid, k):
        word = support._pack_columns(solid)
        seed = support._pack_columns(distance <= k)
        return support._unpack_columns(support._upward_flood_u32(seed, *support._run_masks(word, height), word), height)

    column = (
        symbols("distance", (1, height, 1), np.int16),
        symbols("solid", (1, height, 1), np.bool_),
        symbols("k", (), np.int16),
    )
    return equal(translate(scan, *column)[0][0], translate(flood, *column)[0][0])


@pytest.mark.parametrize("height", HEIGHTS)
def test_packed_flood_matches_the_reference_scan(height):
    assert counterexample(_flood(height)) is None


def _step(height: int):
    """Compare one cost-1 step. A 3 by 3 plan holds a cell and all the neighbors that can support it."""

    def relax(distance, solid, k):
        return support._step_cost1(distance, solid) <= k

    def packed(distance, solid, k):
        word = support._pack_columns(solid)
        nearer, near = support._pack_columns(distance <= k - 1), support._pack_columns(distance <= k)
        return support._unpack_columns(near | support._step_cost1_u32(nearer, word), height)

    distance = symbols("distance", (3, height, 3), np.int16)
    k = symbols("k", (), np.int16)
    plan = (distance, symbols("solid", (3, height, 3), np.bool_), k)
    limits = [z3.And(cell >= 0, cell <= support._INF) for cell in distance.flat]
    limits.append(z3.And(k.flat[0] >= 1, k.flat[0] < support._INF))
    return equal(translate(relax, *plan)[0][0], translate(packed, *plan)[0][0]), limits


@pytest.mark.parametrize("height", [2, pytest.param(16, marks=pytest.mark.slow)])
def test_packed_step_matches_the_reference_step(height):
    claims, limits = _step(height)
    assert counterexample(claims, *limits) is None


def test_proof_rejects_a_flood_that_stops_early(monkeypatch):
    flood = support._upward_flood_u32
    monkeypatch.setattr(
        support, "_upward_flood_u32", lambda seed, s1, s2, s4, s8, w: flood(seed, s1, s2, s4 * 0, s8, w)
    )
    assert counterexample(_flood(16)) is not None


def test_proof_rejects_a_step_that_supports_empty_cells(monkeypatch):
    step = support._step_cost1_u32
    monkeypatch.setattr(support, "_step_cost1_u32", lambda reach, word: step(reach, word) | (reach >> jnp.uint32(1)))
    claims, limits = _step(4)
    assert counterexample(claims, *limits) is not None


def test_proof_rejects_a_fall_from_the_wrong_row(monkeypatch):
    flood = support._upward_flood_u32
    monkeypatch.setattr(support, "_upward_flood_u32", lambda *words: flood(*words) & ~jnp.uint32(1 << 5))
    slow, fast, _, only_solids = _fallen_rows(8)
    assert counterexample(equal(slow, fast), *only_solids, floats=True) is not None
