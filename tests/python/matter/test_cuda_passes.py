"""Check CUDA pass selection and replay mixed worlds through the complete physics schedule."""

import jax
import jax.numpy as jnp
import pytest
from _reference_harness_helpers import assert_ticks_match_reference, first_difference
from _reference_scenes_helpers import SCENES
from matter_physics import native

from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry.react import cuda_react_pass
from evolutionary_neural_networks.matter.step import (
    CUDA_PASSES,
    DEFAULT_PASSES,
    configured_passes,
    pass_rates_for_ticks,
    run_ticks,
)

pytestmark = pytest.mark.xdist_group("passes")


def test_only_selected_passes_change():
    assert configured_passes(None, ("react",)) == (*DEFAULT_PASSES[:2], cuda_react_pass, *DEFAULT_PASSES[3:])
    assert configured_passes(32, ("react",))[2] is cuda_react_pass
    with pytest.raises(ValueError, match="Unknown CUDA"):
        configured_passes(None, ("unknown",))


def test_mixed_schedule(sim_cuda, chem):
    worlds = [build(Config(16, 12, 18), chem, 3) for build in SCENES.values()]
    cells = jax.tree.map(lambda *fields: jnp.stack(fields), *worlds)
    key = jax.random.PRNGKey(96)
    passes = configured_passes(None, CUDA_PASSES)
    assert_ticks_match_reference(passes, cells, chem, key, batched=True, scene="mixed")
    keys = jax.random.split(key, len(worlds))

    def replay(schedule):
        def run(c, k):
            return run_ticks(c, chem, k, 0, 16, passes=schedule, rates=pass_rates_for_ticks(1))

        return jax.jit(jax.vmap(run))(cells, keys)

    result = replay(passes)
    with native.reference():
        expected = replay(DEFAULT_PASSES)
    assert first_difference(result, expected) is None
