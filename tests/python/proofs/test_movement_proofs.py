"""Prove that movement and vertical fluid exchange never lose, copy or misplace matter (ADR 0012, ADR 0020)."""

import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import z3
from _jaxpr_z3 import symbols, translate
from _prover import counterexample, permutation

from evolutionary_neural_networks.matter.cells import Cells, block_offset, block_valid_axes, to_corners
from evolutionary_neural_networks.matter.fluids import parcels
from evolutionary_neural_networks.matter.physics import move
from evolutionary_neural_networks.matter.schema.base import SOLID

CORNERS = 8
MOVED = ("material", "temp", "charge", "burn", "age", "moisture")
FIXED = ("light", "odor", "sound")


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
    """Prove the rules that each block follows once its corners and edge gates are known.

    The tests below check the parts around the rules: the corner addresses, the edge gates and the mirror.
    """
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


def _exchange(height: int):
    """Return the ready pairs, the accepted pairs, and the source row that each field and the change mask report."""

    def rows(ready):
        ids = jnp.arange(height, dtype=jnp.int32)[None, :, None]
        accepted = parcels.select_disjoint(ready)
        moved, changed = parcels.exchange_pairs(Cells(*[ids] * 8, moisture=ids), accepted)
        return accepted, changed, [getattr(moved, name) for name in MOVED], [getattr(moved, name) for name in FIXED]

    ready = symbols("ready", (1, height - 1, 1), np.bool_)
    outputs, in_range = translate(rows, ready)
    accepted, changed, *fields = (list(output.ravel()) for output in outputs)
    return ready.flat, accepted, changed, fields[: len(MOVED)], fields[len(MOVED) :], in_range


def _exchange_claims(height: int) -> list:
    """Claim the lower pair wins, and every field follows the accepted pairs while the grid fields stay."""
    ready, accepted, changed, moved, fixed, in_range = _exchange(height)
    no = z3.BoolVal(False)
    below, above = [no, *accepted], [*accepted, no]
    row = [z3.BitVecVal(i, 32) for i in range(height)]
    source = [z3.If(above[i], row[i] + 1, z3.If(below[i], row[i] - 1, row[i])) for i in range(height)]
    claims = [accepted[i] == z3.And(ready[i], z3.Not(below[i])) for i in range(height - 1)]
    claims += [changed[i] == z3.Or(above[i], below[i]) for i in range(height)]
    claims += [field[i] == source[i] for field in moved for i in range(height)]
    claims += [field[i] == row[i] for field in fixed for i in range(height)]
    return [*claims, *permutation(moved[0]), *in_range]


@pytest.mark.parametrize("height", [8, 16])
def test_vertical_exchange_follows_the_lowest_ready_pairs(height):
    assert counterexample([z3.And(*_exchange_claims(height))]) is None


def test_proof_rejects_overlapping_exchanges(monkeypatch):
    monkeypatch.setattr(parcels, "select_disjoint", lambda ready: ready)
    assert counterexample(permutation(_exchange(8)[3][0])) is not None


def test_proof_rejects_a_solver_that_never_exchanges(monkeypatch):
    monkeypatch.setattr(parcels, "select_disjoint", jnp.zeros_like)
    assert counterexample(_exchange_claims(8)) is not None


@pytest.mark.parametrize("shape", [(4, 4, 4), (8, 6, 4)])
def test_sparse_blocks_address_the_same_cells_and_edges(shape):
    """Check every block, offset and corner of two worlds against the full-grid split."""
    cells = int(np.prod(shape))
    labels = jnp.arange(2 * cells, dtype=jnp.int32).reshape(2, *shape)
    blocks = jnp.arange(2 * cells // CORNERS)
    for phase in range(8):
        offset = block_offset(phase)
        corners = [jnp.stack(to_corners(world, offset)).reshape(CORNERS, -1) for world in labels]
        indices, gates = move._block_cells(blocks, shape, offset)
        np.testing.assert_array_equal(indices, jnp.concatenate(corners, axis=1))
        half = tuple(size // 2 for size in shape)
        for gate, valid in zip(gates, block_valid_axes(shape, offset), strict=True):
            np.testing.assert_array_equal(gate, jnp.tile(jnp.broadcast_to(valid, half).ravel(), 2))


def test_mirror_undoes_itself_for_both_choices():
    corners = tuple(jnp.full((2,), i) for i in range(CORNERS))
    bit = jnp.array([False, True])
    mirrored = move._mirror_corners(corners, bit)
    np.testing.assert_array_equal(jnp.stack(mirrored)[:, 1], np.arange(CORNERS) ^ 5)
    np.testing.assert_array_equal(jnp.stack(move._mirror_corners(mirrored, bit)), jnp.stack(corners))


@pytest.mark.parametrize("phase", range(8))
def test_move_pass_carries_every_field_and_respects_blocked_cells(chem, phase):
    """Replay one mixed world. This test connects the block proof to the full pass and is not itself a proof."""
    rng = np.random.default_rng(phase)
    shape = (8, 8, 8)
    material = jnp.asarray(rng.integers(0, len(chem.names), shape), jnp.uint8)
    temp = jnp.asarray(rng.uniform(0, 500, shape), jnp.bfloat16)
    blocked = jnp.asarray(rng.random(shape) < 0.3)
    ids = jnp.arange(material.size, dtype=jnp.int32).reshape(shape)
    cells = Cells(material, temp, *[ids] * 6, moisture=ids)
    result = move.move_pass(cells, chem, jax.random.PRNGKey(phase), phase, blocked=blocked)
    source = result.charge
    assert (source != ids).any()
    np.testing.assert_array_equal(np.sort(source, axis=None), ids.ravel())
    np.testing.assert_array_equal(source[blocked], ids[blocked])
    for name in MOVED:
        np.testing.assert_array_equal(getattr(result, name), getattr(cells, name).ravel()[source], err_msg=name)
    for name in FIXED:
        np.testing.assert_array_equal(getattr(result, name), ids, err_msg=name)
