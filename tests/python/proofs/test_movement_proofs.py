"""Prove that movement and vertical fluid exchange never lose, copy or misplace matter (ADR 0012, ADR 0020)."""

import types

import jax.numpy as jnp
import numpy as np
import pytest
import z3
from _jaxpr_z3 import symbols, translate
from _prover import counterexample, permutation

from evolutionary_neural_networks.matter.cells import Cells
from evolutionary_neural_networks.matter.fluids import parcels
from evolutionary_neural_networks.matter.physics import move
from evolutionary_neural_networks.matter.schema.base import SOLID

CORNERS = 8


def _block(powders_only: bool):
    """Translate one block. Eight cells hold at most eight materials, so tables with eight rows cover every case."""

    def rules(material, temp, state, density, spread, draws, gates, blocked):
        chem = types.SimpleNamespace(state=state, density=density, spread_chance=spread)
        return move._movement_rules(
            tuple(material), tuple(temp), chem, draws, tuple(gates), powders_only, list(blocked)
        )

    material = symbols("material", (CORNERS, 1), np.uint8)
    state = symbols("state", (CORNERS,), np.uint8)
    gates = symbols("gates", (3,), np.bool_)
    blocked = symbols("blocked", (CORNERS, 1), np.bool_)
    (sources,), in_range = translate(
        rules,
        material,
        symbols("temp", (CORNERS, 1), jnp.bfloat16),
        state,
        symbols("density", (CORNERS,), np.float32),
        symbols("spread", (CORNERS,), np.float32),
        symbols("draws", (CORNERS, 1), np.float32),
        gates,
        blocked,
    )
    known = [z3.ULT(cell, CORNERS) for cell in material.flat]
    return types.SimpleNamespace(
        sources=list(sources.ravel()), in_range=in_range, known=known,
        material=material.flat, state=state.flat, gates=gates.flat, blocked=blocked.flat,
    )  # fmt: skip


@pytest.mark.parametrize("powders_only", [False, True])
def test_block_movement_conserves_matter(powders_only):
    """Every block of every world follows these rules, so the proof covers all world sizes."""
    block = _block(powders_only)
    source = block.sources
    pairs = [(i, j) for i in range(CORNERS) for j in range(CORNERS) if i != j]
    solid = [
        z3.Implies(z3.And(block.material[i] == row, block.state[row] == SOLID), source[i] == i)
        for i in range(CORNERS)
        for row in range(CORNERS)
    ]
    blocked = [z3.Implies(block.blocked[i], source[i] == i) for i in range(CORNERS)]
    swaps = [z3.Implies(source[i] == j, source[j] == i) for i, j in pairs]
    gates = dict(zip((4, 2, 1), block.gates, strict=True))
    closed = [z3.Implies(source[i] == j, gate) for i, j in pairs for bit, gate in gates.items() if (i ^ j) & bit]
    groups = [block.in_range, permutation(source), solid, blocked, swaps, closed]
    assert counterexample([z3.And(*group) for group in groups if group], *block.known, floats=True) is None


def test_proof_rejects_a_cell_that_can_move_twice(monkeypatch):
    def forget_lower(do, a, b, moved, perm):
        perm[a] = jnp.where(do, jnp.uint8(b), perm[a])
        perm[b] = jnp.where(do, jnp.uint8(a), perm[b])
        moved[a] = moved[a] | do

    monkeypatch.setattr(move, "_swap", forget_lower)
    block = _block(False)
    assert counterexample(permutation(block.sources), *block.known, floats=True) is not None


def _exchange(height: int) -> list:
    """Return the source row of each parcel in one column, for any set of pairs that want to trade."""

    def rows(ready):
        ids = jnp.arange(height, dtype=jnp.int32)[None, :, None]
        moved, _ = parcels.exchange_pairs(Cells(*[ids] * 8), parcels.select_disjoint(ready))
        return moved.material

    (sources,), in_range = translate(rows, symbols("ready", (1, height - 1, 1), np.bool_))
    assert not in_range or counterexample(in_range) is None
    return list(sources.ravel())


@pytest.mark.parametrize("height", [8, 16])
def test_vertical_exchange_conserves_parcels(height):
    assert counterexample(permutation(_exchange(height))) is None


def test_proof_rejects_overlapping_exchanges(monkeypatch):
    monkeypatch.setattr(parcels, "select_disjoint", lambda ready: ready)
    assert counterexample(permutation(_exchange(8))) is not None
