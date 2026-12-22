"""Prove that the packed neighbor flags of the moisture pass equal one lookup for each neighbor (ADR 0029).

A cell reads itself and six neighbors, so a 3 by 3 by 3 grid covers every position in a grid of any size.
Seven cells hold at most seven materials, so tables with seven rows cover every catalog.
"""

import numpy as np
import pytest
import z3
from _jaxpr_z3 import symbols, translate
from _prover import counterexample

from evolutionary_neural_networks.matter.physics import moisture

MATERIALS = 7
ABOVE = (1, 2, 1)
AROUND = ((0, 1, 1), (2, 1, 1), (1, 0, 1), ABOVE, (1, 1, 0), (1, 1, 2))


def _claims():
    """Compare the flags of the center cell with the rule: a flag is set when a neighbor's material has it."""
    grid = symbols("material", (3, 3, 3), np.uint8)
    source = symbols("source", (MATERIALS,), np.bool_)
    empty = symbols("empty", (MATERIALS,), np.bool_)
    outputs, in_range = translate(moisture._neighbor_flags, grid, source, empty)
    has_source, source_above, exposed = (output.item() for output in outputs)

    def holds(cell, table):
        return z3.Or(*(z3.And(grid.terms[cell] == row, table.flat[row]) for row in range(MATERIALS)))

    claims = [
        has_source == z3.Or(*(holds(cell, source) for cell in AROUND)),
        source_above == holds(ABOVE, source),
        exposed == z3.Or(*(holds(cell, empty) for cell in AROUND)),
    ]
    return claims + in_range, [z3.ULT(cell, MATERIALS) for cell in grid.flat]


def test_packed_flags_equal_a_lookup_for_each_neighbor():
    claims, known = _claims()
    assert counterexample(claims, *known) is None


@pytest.mark.parametrize("neighbor", range(6))
def test_proof_rejects_a_missing_neighbor(monkeypatch, neighbor):
    slices = list(moisture.FACE_NEIGHBOR_SLICES)
    slices[neighbor] = (slice(1, -1),) * 3
    monkeypatch.setattr(moisture, "FACE_NEIGHBOR_SLICES", tuple(slices))
    claims, known = _claims()
    assert counterexample(claims, *known) is not None
