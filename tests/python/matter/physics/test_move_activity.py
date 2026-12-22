"""Check movement inactivity against the full pass across shifted blocks."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _cells_move_helpers import _cells_with_fields, _random_field_cells

from evolutionary_neural_networks.matter.cells import block_offset, to_corners
from evolutionary_neural_networks.matter.physics.move import idle_move_blocks

pytestmark = pytest.mark.xdist_group("passes")


def test_activity_changes_with_phase_and_temperature(chem):
    """A hot lower gas cell and a liquid across a shifted face both need work."""
    cells = _cells_with_fields(chem, 8, {(4, 2, 2): "water"})
    assert idle_move_blocks(cells, chem, 0)[1, 1, 1]
    assert not idle_move_blocks(cells, chem, 1)[1, 1, 1]
    hot = cells.replace(temp=cells.temp.at[2, 2, 2].set(100))
    assert not idle_move_blocks(hot, chem, 0)[1, 1, 1]


def test_idle_blocks_preserve_payloads(chem, canonical_pass_jits):
    """Check mixed solids, air, random matter and the shell under every offset."""
    cells = _random_field_cells(chem)
    cells = cells.replace(material=cells.material.at[:4].set(chem.names.index("rock")))
    mask = jax.jit(lambda c, phase: idle_move_blocks(c, chem, phase))
    for phase in range(8):
        p = jnp.asarray(phase, jnp.int32)
        idle = np.asarray(mask(cells, p))
        assert idle.any() and not idle.all()
        out = canonical_pass_jits["move"](cells, jax.random.PRNGKey(phase), p)
        for name in ("material", "temp", "charge", "burn", "age"):
            changed = getattr(cells, name) != getattr(out, name)
            assert not np.asarray(to_corners(changed, block_offset(p)))[:, idle].any()


def test_uniform_liquid_with_solid_corners(chem, canonical_pass_jits):
    """Liquid temperature and distinct payloads do not cause a swap around rock."""
    cells = _random_field_cells(chem)
    material = cells.material.at[1:-1, 1:-1, 1:-1].set(chem.names.index("water"))
    cells = cells.replace(material=material.at[3, 3, 3].set(chem.names.index("rock")))
    for phase in range(8):
        p = jnp.asarray(phase, jnp.int32)
        assert idle_move_blocks(cells, chem, p).all()
        out = canonical_pass_jits["move"](cells, jax.random.PRNGKey(phase), p)
        for before, after in zip(jax.tree.leaves(cells), jax.tree.leaves(out), strict=True):
            np.testing.assert_array_equal(before, after)
