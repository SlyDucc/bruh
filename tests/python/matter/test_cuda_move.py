"""Check CUDA movement in whole ticks and in independent calls on the same GPU (ADR 0019)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _cells_move_helpers import _distinct_field_cells
from _reference_harness_helpers import assert_pass_matches_reference, assert_ticks_match_reference, first_difference
from _reference_scenes_helpers import SCENES, build_dense

from evolutionary_neural_networks.matter.cells import Config, block_offset, initial_cells
from evolutionary_neural_networks.matter.physics.move import DROP_REACH, move_pass
from evolutionary_neural_networks.matter.step import DEFAULT_PASSES, configured_passes
from sim import native

_downhill = native.reference_function("physics.move", "_downhill")

pytestmark = pytest.mark.xdist_group("passes")


def test_cuda_is_explicit_and_excludes_sparse_movement():
    from evolutionary_neural_networks.matter.physics.move.cuda import cuda_move_pass

    assert configured_passes(None) is DEFAULT_PASSES
    assert configured_passes(None, ("move",)) == (cuda_move_pass, *DEFAULT_PASSES[1:])
    with pytest.raises(ValueError, match="sparse"):
        configured_passes(16, ("move",))


@pytest.fixture(scope="module")
def cuda(cuda_library):
    from evolutionary_neural_networks.matter.physics.move import cuda

    return cuda


def _random_payload(cells):
    rng = np.random.default_rng(291)
    shape = cells.material.shape

    def byte_field():
        return jnp.asarray(rng.integers(0, 256, size=shape, dtype=np.uint8))

    return cells.replace(
        temp=jnp.asarray(rng.uniform(-250, 700, size=shape), jnp.bfloat16),
        charge=byte_field().astype(jnp.int8),
        age=byte_field(),
        burn=byte_field(),
        moisture=byte_field(),
        dig_progress=byte_field(),
        light=byte_field().astype(jnp.bfloat16),
    )


def test_downhill_at_reach_and_beyond(cuda, chem):
    """Two isolated channels differ by one cell in the distance to the drop."""
    from evolutionary_neural_networks.matter.physics.move import downhill_weights

    cells = initial_cells(Config(24, 8, 10), chem)
    material = np.full(cells.material.shape, chem.names.index("rock"), np.uint8)
    for z, extra in ((2, 0), (4, 1)):
        end = 2 + DROP_REACH + extra
        material[2, 3, z] = chem.names.index("water")
        material[3 : end + 1, 3, z] = chem.names.index("oil")
        material[end, 2, z] = chem.names.index("air")
    # Leave the top planes open at the edges to catch accidental wraparound on either axis.
    material[:, 5:, :] = np.random.default_rng(9).integers(0, len(chem.names), size=(24, 3, 10), dtype=np.uint8)
    cells = cells.replace(material=jnp.asarray(material))
    weights = downhill_weights(cells, chem)
    reference = jax.jit(lambda c, p: _downhill(c, chem, block_offset(p)))
    candidate = jax.jit(lambda w, p: cuda.cuda_downhill(w, p, DROP_REACH))
    for phase in range(8):
        mask = candidate(weights, phase)
        np.testing.assert_array_equal(mask, reference(cells, phase), strict=True)
        assert int(mask[2, 3, 2]) == (1 if phase % 2 == 0 else 0)
        assert int(mask[2, 3, 4]) == 0


@pytest.mark.parametrize("grid", [Config(32, 16, 32), Config(34, 8, 32)])
def test_mapped_phases_and_large_planes(cuda, chem, grid):
    """Different world phases exercise shifted blocks and per-world downhill directions."""
    cells = _random_payload(build_dense(grid, chem, 7))
    phases = jnp.arange(8, dtype=jnp.int32)
    keys = jax.random.split(jax.random.PRNGKey(49), len(phases))

    def batched(fn):
        return jax.jit(jax.vmap(lambda c, k, p: fn(c, chem, k, p), in_axes=(None, 0, 0)))

    candidate = batched(cuda.cuda_move_pass)
    hlo = candidate.lower(cells, keys, phases).as_text()
    assert hlo.count("stablehlo.custom_call @sim_ticks(") == 1
    assert "enn_downhill" not in hlo

    def individual(c, k, p):
        return jax.lax.map(lambda pair: move_pass(c, chem, *pair), (k, p))

    expected = jax.jit(individual)(cells, keys, phases)
    assert first_difference(candidate(cells, keys, phases), expected) is None


@pytest.mark.parametrize("x64", [False, True])
def test_unbatched_open_edges_without_moisture(cuda, chem, x64):
    """Mobile cells on the outer faces expose illegal swaps across shifted block boundaries."""
    cells = _distinct_field_cells(chem).replace(moisture=None)
    with jax.enable_x64(x64):
        assert_pass_matches_reference(cuda.cuda_move_pass, move_pass, cells, chem, jax.random.PRNGKey(4), scene="open")


def test_mixed_batch_replay(cuda, chem):
    """Replay the same seed over all block offsets with both isolated movement and complete ticks."""
    scenes = [build(Config(16, 12, 18), chem, 3) for build in SCENES.values()]
    cells = jax.tree.map(lambda *arrays: jnp.stack(arrays), *scenes)
    key = jax.random.PRNGKey(18)
    assert_pass_matches_reference(cuda.cuda_move_pass, move_pass, cells, chem, key, batched=True, scene="mixed")
    passes = configured_passes(None, ("move",))
    assert_ticks_match_reference(passes, cells, chem, key, batched=True, scene="mixed")
