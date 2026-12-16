"""Compare parallel action rounds with drawn-order resolution across mixed batches (ADR 0025)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _bodies_helpers import DIG, EAT, NONE, PICK_UP, PLACE, PUSH, _bodies, _cells, _count, _logits, _mid, _run_cfg

from evolutionary_neural_networks.matter.agents import BodyConfig, apply_actions
from evolutionary_neural_networks.matter.agents.actions import _earlier_conflicts

pytestmark = pytest.mark.xdist_group("passes")


def test_conflict_distance_includes_seven_floor_cells():
    """The ADR 0025 margin includes diagonal neighbors at seven and excludes those at eight."""
    positions = jnp.array([[1, 1, 1], [8, 10, 8], [1, 1, 9]])
    earlier = _earlier_conflicts(positions, jnp.array([2, 1, 0]))
    np.testing.assert_array_equal(earlier, [[False, True, False], [False, False, True], [False, False, False]])


def test_opposing_pushes_preserve_sand(chem):
    """Bodies six cells apart can move and push two blocks into the same destination."""
    cells = _cells(chem, {(4, 1, 2): "sand", (6, 1, 2): "sand"}, size=16)
    bodies = _bodies([(2, 1, 2), (8, 1, 2)], facing=[0, 2])
    logits = _logits([{"move_forward": 1.0}] * 2, [PUSH, PUSH])
    args = cells, bodies, logits, chem
    reference = _run_cfg(*args, BodyConfig())
    rounds = _run_cfg(*args, BodyConfig(parallel_actions=True))
    assert int(rounds[0].material[5, 1, 2]) == _mid(chem, "sand")
    assert _count(rounds[0], chem, "sand") == 2
    _assert_identical(reference, rounds)


def _assert_identical(want, got):
    assert jax.tree.structure(want) == jax.tree.structure(got)
    for (path, a), b in zip(jax.tree.leaves_with_path(want), jax.tree.leaves(got), strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes(), path


@pytest.fixture(scope="module")
def mixed_batch(chem):
    cells = _cells(chem, {(3, 1, 2): "soil", (3, 1, 3): "fruit", (3, 1, 4): "sand", (3, 1, 5): "fruit"}, size=32)
    spread = [(x, 1, z) for x in (2, 12, 22) for z in (2, 12, 22)]
    crowd = [(2, 1, 2), (4, 1, 2), (2, 1, 3), (2, 1, 4), (2, 1, 5), (2, 1, 6), (3, 1, 7), (4, 1, 7), (5, 1, 7)]
    item = (_mid(chem, "soil"), 25, 2, 0, True)

    def scene(pos):
        return _bodies(pos, facing=[0, 2] + [0] * 7, alive=[True] * 8 + [False], inv=[None] * 5 + [item] + [None] * 3)

    chain = [(1 + 7 * (i % 5), 1, 2 + 10 * (i // 5)) for i in range(9)]
    bodies = jax.tree.map(lambda *arrays: np.stack(arrays), *map(scene, (spread, crowd, chain)))
    specs = [{"signal": 0.213 + i * 0.073} for i in range(9)]
    specs[6]["move_forward"] = 1.0
    actions = _logits(specs, [DIG, DIG, EAT, PUSH, PICK_UP, PLACE, NONE, NONE, NONE])
    return cells, jax.device_put(bodies), actions


@pytest.mark.parametrize("channels", [0, 3])
def test_rounds_match_sequential(chem, channels, mixed_batch):
    cells, bodies, actions = mixed_batch

    def run(parallel):
        cfg = BodyConfig(parallel_actions=parallel, signal_channels=channels)

        def one(c, b, logits, k):
            return apply_actions(c, b, logits, chem, cfg, k, record_events=True)

        return jax.jit(jax.vmap(one, in_axes=(None, 0, None, None)))

    reference, rounds = run(False), run(True)
    actions = np.pad(actions, ((0, 0), (0, max(0, channels - 1))))
    for seed in range(12):
        logits = (
            actions if seed < 4 else jnp.asarray(np.random.default_rng(seed).normal(size=actions.shape), jnp.float32)
        )
        args = cells, bodies, logits, jax.random.PRNGKey(seed)
        want, got = jax.device_get((reference(*args), rounds(*args)))
        if seed < 4:
            assert int(got[3][0][1].sum()) == 1
            assert int(got[0].material[1, 3, 1, 2]) == _mid(chem, "air")
        _assert_identical(want, got)
