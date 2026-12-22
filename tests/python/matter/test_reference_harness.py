"""Tests for the reference-comparison harness: scenes, self-checks, a negative check, and a mixed batch (ADR 0019)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _reference_harness_helpers import assert_pass_matches_reference, assert_ticks_match_reference
from _reference_scenes_helpers import DEFAULT_GRID, SCENES

from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.step import DEFAULT_PASSES

pytestmark = pytest.mark.xdist_group("passes")

KEY = jax.random.PRNGKey(7)


@pytest.fixture(scope="module")
def ref_chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog()


@pytest.fixture(scope="module")
def scenes(ref_chem: Chemistry) -> dict:
    """Return every scene built once on the default grid."""
    return {name: build(DEFAULT_GRID, ref_chem, 3) for name, build in SCENES.items()}


def _count(cells, chem: Chemistry, name: str) -> int:
    return int(np.sum(np.array(cells.material) == chem.names.index(name)))


def test_scene_character(scenes: dict, ref_chem: Chemistry) -> None:
    """Each scene has the content its name promises."""
    assert set(scenes) == {"empty", "pool", "fire", "dam", "dense"}
    assert _count(scenes["empty"], ref_chem, "water") == 0
    assert _count(scenes["pool"], ref_chem, "water") > 0
    assert _count(scenes["fire"], ref_chem, "fire") > 0
    dam = np.array(scenes["dam"].material)
    water, air = ref_chem.names.index("water"), ref_chem.names.index("air")
    mid = DEFAULT_GRID.size_x // 2
    assert dam[mid, 3, DEFAULT_GRID.size_z // 2] == air
    assert dam[mid - 1, 6, DEFAULT_GRID.size_z // 2] == water
    dense = np.array(scenes["dense"].material)
    assert np.mean(dense != air) >= 0.5


def test_scenes_deterministic_and_other_grids(ref_chem: Chemistry) -> None:
    """A seed gives the same scene twice, a new seed changes dense, and a 24-cell grid builds."""
    for build in SCENES.values():
        a, b = build(DEFAULT_GRID, ref_chem, 5), build(DEFAULT_GRID, ref_chem, 5)
        assert all(
            np.array_equal(np.asarray(x), np.asarray(y))
            for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True)
        )
    other = SCENES["dense"](DEFAULT_GRID, ref_chem, 6)
    assert not np.array_equal(np.array(other.material), np.array(SCENES["dense"](DEFAULT_GRID, ref_chem, 5).material))
    from evolutionary_neural_networks.matter.cells import Config

    assert SCENES["dam"](Config(24, 8, 8), ref_chem, 0).material.shape == (24, 8, 8)


_FAST_SCENE = "dense"
_SCENE_PARAMS = [scene if scene == _FAST_SCENE else pytest.param(scene, marks=pytest.mark.slow) for scene in SCENES]


@pytest.mark.parametrize("scene", _SCENE_PARAMS)
def test_every_pass_matches_itself(scene: str, scenes: dict, ref_chem: Chemistry) -> None:
    """Every default pass matches itself over 8 ticks, so all 8 phases run."""
    for idx, pass_fn in enumerate(DEFAULT_PASSES):
        assert_pass_matches_reference(pass_fn, pass_fn, scenes[scene], ref_chem, KEY, idx=idx, scene=scene)


def test_whole_tick_matches_itself(scenes: dict, ref_chem: Chemistry) -> None:
    """A whole tick with the default passes matches itself on the dense scene."""
    assert_ticks_match_reference(DEFAULT_PASSES, scenes["dense"], ref_chem, KEY, scene="dense")


def _nudged(pass_fn):
    """Return `pass_fn` with one cell's temperature changed in its output."""

    def wrong(cells, chem, key, phase):
        out = pass_fn(cells, chem, key, phase)
        return out.replace(temp=out.temp.at[4, 4, 4].add(jnp.asarray(8, out.temp.dtype)))

    return wrong


def test_wrong_candidate_is_detected(scenes: dict, ref_chem: Chemistry) -> None:
    """A candidate that nudges one temperature fails, and the message names the scene, tick, and field."""
    heat = DEFAULT_PASSES[3]
    with pytest.raises(AssertionError, match=r"scene=pool tick=2 phase=2 field=temp differing_cells=1 .*\(4, 4, 4\)"):
        assert_pass_matches_reference(_nudged(heat), heat, scenes["pool"], ref_chem, KEY, scene="pool", start_tick=2)
    passes = DEFAULT_PASSES[:3] + (_nudged(heat),) + DEFAULT_PASSES[4:]
    with pytest.raises(AssertionError, match="tick=0 .*field=temp"):
        assert_ticks_match_reference(passes, scenes["pool"], ref_chem, KEY, n_ticks=2, scene="pool")


def _batch(scenes: dict):
    """Return the dam and fire scenes stacked as a batch of two worlds."""
    return jax.tree.map(lambda a, b: jnp.stack([a, b]), scenes["dam"], scenes["fire"])


def test_mixed_batch_catches_wrong_candidate(scenes: dict, ref_chem: Chemistry) -> None:
    """Fast sibling of the slow batch test: a batched pass matches itself, and a wrong candidate is caught."""
    batch, heat = _batch(scenes), DEFAULT_PASSES[3]
    assert_pass_matches_reference(heat, heat, batch, ref_chem, KEY, idx=3, n_ticks=1, batched=True)
    with pytest.raises(AssertionError, match="field=temp"):
        assert_pass_matches_reference(_nudged(heat), heat, batch, ref_chem, KEY, idx=3, n_ticks=1, batched=True)


@pytest.mark.slow
def test_mixed_batch(scenes: dict, ref_chem: Chemistry) -> None:
    """A vmapped batch of two scenes matches itself (move, heat, whole tick), and a wrong candidate is caught."""
    batch = _batch(scenes)
    for idx in (0, 3):
        pass_fn = DEFAULT_PASSES[idx]
        assert_pass_matches_reference(pass_fn, pass_fn, batch, ref_chem, KEY, idx=idx, scene="dam+fire", batched=True)
    assert_ticks_match_reference(DEFAULT_PASSES, batch, ref_chem, KEY, n_ticks=1, batched=True)
    heat = DEFAULT_PASSES[3]
    with pytest.raises(AssertionError, match="field=temp"):
        assert_pass_matches_reference(_nudged(heat), heat, batch, ref_chem, KEY, idx=3, n_ticks=1, batched=True)
