"""Check conservative gas mixing independently of bulk motion in ADR 0020."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _cells_move_helpers import _cells_with_fields

from evolutionary_neural_networks.matter.fluids.diffusion import gas_diffusion_pass

pytestmark = pytest.mark.xdist_group("passes")


def _tagged(chem, layout):
    cells = _cells_with_fields(chem, 8, layout)
    tags = np.zeros((8, 8, 8), np.uint8)
    tags[1:-1, 1:-1, 1:-1] = np.arange(1, 217).reshape(6, 6, 6)
    return cells.replace(
        age=jnp.array(tags),
        burn=jnp.array(255 - tags),
        charge=jnp.array(tags, jnp.int8),
        temp=jnp.array(tags + 10, jnp.bfloat16),
        light=jnp.array(tags, cells.light.dtype),
        odor=jnp.arange(cells.odor.size, dtype=cells.odor.dtype).reshape(cells.odor.shape),
        sound=jnp.arange(cells.sound.size, dtype=cells.sound.dtype).reshape(cells.sound.shape),
    )


def _history(cells, chem, key, diffusivity):
    def step(before, draw):
        after = gas_diffusion_pass(before, chem, draw, diffusivity)
        return after, after

    return jax.lax.scan(step, cells, jax.random.split(key, 64))[1]


def test_mixing_conserves_parcels_and_replays(chem):
    layout = {(x, y, z): "steam" for x in range(1, 4) for y in range(1, 7) for z in range(1, 7)}
    cells = _tagged(chem, layout)
    renamed = chem.replace(names=tuple(map(str, range(len(chem.names)))))
    run = jax.jit(lambda key: _history(cells, renamed, key, 0.1))
    first = jax.device_get(run(jax.random.key(1)))
    replay = run(jax.random.key(1))
    original_run = jax.jit(lambda key: _history(cells, chem, key, 0.1))(jax.random.key(1))
    for history in (replay, original_run):
        for a, b in zip(jax.tree.leaves(first), jax.tree.leaves(history), strict=True):
            np.testing.assert_array_equal(a, b)
    assert np.any(first.material[:, 4:-1, 1:-1, 1:-1] == chem.names.index("steam"))
    tags = first.age[:, 1:-1, 1:-1, 1:-1].reshape(64, -1)
    initial = np.arange(1, 217)
    np.testing.assert_array_equal(np.sort(tags), np.broadcast_to(initial, tags.shape))
    for name in ("material", "burn", "temp", "charge"):
        original = np.asarray(getattr(cells, name))[1:-1, 1:-1, 1:-1].ravel()
        np.testing.assert_array_equal(getattr(first, name)[:, 1:-1, 1:-1, 1:-1].reshape(tags.shape), original[tags - 1])
    for name in ("light", "odor", "sound"):
        field = getattr(first, name)
        np.testing.assert_array_equal(field, np.broadcast_to(getattr(cells, name), field.shape))
    positions = np.argsort(np.vstack((initial, tags)), axis=1)
    coords = np.array(np.unravel_index(positions, (6, 6, 6)))
    assert np.max(np.abs(np.diff(coords, axis=1)).sum(axis=0)) == 1


@pytest.mark.parametrize("divider", ["rock", "water"])
def test_sealed_uniform_pockets_do_not_mix(chem, divider):
    layout = {(x, y, z): ("steam" if z < 4 else divider) for x in range(1, 7) for y in range(1, 7) for z in range(1, 5)}
    cells = _tagged(chem, layout)
    history = _history(cells, chem, jax.random.key(2), 1.0)
    for before, after in zip(jax.tree.leaves(cells), jax.tree.leaves(history), strict=True):
        np.testing.assert_array_equal(after, np.broadcast_to(before, after.shape))


def test_face_probability_and_direction_symmetry(chem):
    center = (3, 3, 3)
    cells = _cells_with_fields(chem, 8, {center: "steam"})
    keys = jax.random.split(jax.random.key(3), 4096)

    def destinations(key, spacing, dt, diffusivity):
        model = chem.replace(cell_size_m=spacing, tick_s=dt)
        out = gas_diffusion_pass(cells, model, key, diffusivity)
        return jnp.argmax(out.material.ravel() == chem.names.index("steam"))

    sample = jax.jit(jax.vmap(destinations, in_axes=(0, None, None, None)))
    start = np.ravel_multi_index(center, cells.material.shape)
    assert np.all(sample(keys, 0.25, 0.05, 0.0) == start)
    moved = np.asarray(sample(keys, 0.25, 0.05, 0.125)) - start
    offsets, counts = np.unique(moved, return_counts=True)
    np.testing.assert_array_equal(offsets, [-64, -8, -1, 0, 1, 8, 64])
    np.testing.assert_allclose(counts / len(keys), [0.1] * 3 + [0.4] + [0.1] * 3, atol=0.025)
    np.testing.assert_array_equal(sample(keys, 0.125, 0.0125, 0.125) - start, moved)


def test_gas_on_shell_cannot_exchange_with_interior(chem):
    layout = {(0, y, z): "steam" for y in range(1, 7) for z in range(1, 7)}
    cells = _tagged(chem, layout)
    history = _history(cells, chem, jax.random.key(4), 1.0)
    for before, after in zip(jax.tree.leaves(cells), jax.tree.leaves(history), strict=True):
        np.testing.assert_array_equal(after, np.broadcast_to(before, after.shape))


def test_saturation_and_distant_interfaces(chem):
    cells = _cells_with_fields(chem, 8, {(2, 2, 2): "steam", (4, 5, 5): "steam"})
    model = chem.replace(cell_size_m=jnp.float32(0.25), tick_s=jnp.float32(0.125))
    keys = jax.random.split(jax.random.key(7), 4096)

    def exchanges(key, diffusivity):
        out = gas_diffusion_pass(cells, model, key, diffusivity)
        return out.material == chem.names.index("steam")

    sample = jax.jit(jax.vmap(exchanges, in_axes=(0, None)))
    limit = 0.25**2 / (6 * 0.125)
    at_limit = np.asarray(sample(keys, limit))
    np.testing.assert_array_equal(at_limit, sample(keys, 2 * limit))
    assert not at_limit[:, 2, 2, 2].any()
    assert not at_limit[:, 4, 5, 5].any()
    correlation = np.corrcoef(at_limit[:, 3, 2, 2], at_limit[:, 5, 5, 5])[0, 1]
    assert abs(correlation) < 0.3
