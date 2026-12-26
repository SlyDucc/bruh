"""The paired interact scatter equals two chained scatters, also when both cells clip to one site."""

import jax.numpy as jnp
import numpy as np
import pytest
from _bodies_helpers import _cells

from evolutionary_neural_networks.matter.agents.bodies import BodyConfig
from evolutionary_neural_networks.matter.agents.interact import _interact_scatter
from evolutionary_neural_networks.matter.agents.signals import _add_sound
from evolutionary_neural_networks.matter.chemistry import Chemistry

FIELDS = ("material", "temp", "burn", "age", "charge", "moisture", "dig_progress")


def _chained(cells, cfg, tx, ty, tz, dig_cond, tvals, bvals):
    """Reference: write the target cell, then the beyond cell, one scatter each."""
    for site, values in ((tvals[:3], tvals[3:]), (bvals[:3], bvals[3:])):
        updates = {name: getattr(cells, name).at[site].set(value) for name, value in zip(FIELDS, values, strict=True)}
        cells = cells.replace(**updates)
    return _add_sound(cells, tx, ty, tz, jnp.float32(cfg.passive_dig_sound), dig_cond)


def _values(cells, seed: int) -> tuple:
    """Return one new value for each field, in `FIELDS` order and field dtype."""
    return tuple(jnp.asarray(seed + offset, getattr(cells, name).dtype) for offset, name in enumerate(FIELDS))


@pytest.mark.parametrize("beyond", [(3, 2, 4), (3, 2, 3), (7, 2, 3)], ids=["apart", "same-site", "shell"])
def test_paired_scatter_matches_chained_scatters(chem: Chemistry, beyond) -> None:
    cells = _cells(chem)
    cfg = BodyConfig()
    target = (3, 2, 3)
    tvals = (*(jnp.int32(v) for v in target), *_values(cells, 10))
    bvals = (*(jnp.int32(v) for v in beyond), *_values(cells, 40))
    args = (cfg, *tvals[:3], jnp.bool_(True), tvals, bvals)
    got, want = _interact_scatter(cells, *args), _chained(cells, *args)
    for name in (*FIELDS, "sound"):
        np.testing.assert_array_equal(np.asarray(getattr(got, name)), np.asarray(getattr(want, name)), err_msg=name)
    assert int(got.material[beyond]) == 40
