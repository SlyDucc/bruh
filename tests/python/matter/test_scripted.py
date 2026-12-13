"""Tests for the scripted baseline agents (ADR 0012, slice 8).

Synthetic observations use the layout verified against `agents/senses.py`:
near index `f * 9 + u * 3 + r` in `(forward, up, right)` order, so
22 is one step ahead, 14 is right, 12 is left, 16 is above, and 10
is below the body. The world rollout test is marked slow because
one `run_steps` compile on CPU takes over ten seconds, as is the
jit and vmap duck-interface test, whose fast sibling runs by
default (round 2, mail 369). Migrated off the removed shim
(mail 385) per brief 372 section 3B: the score sweeps below run as
one jitted vmap, the world rollout keeps its own slow jitted
`run_steps` on the session `chem` (scripted brain, 2 ticks: a
non-canonical config), the default duck sibling runs one jitted
init-plus-applies per kind (round 3, mail 386 item 7), the
stepwise behaviour tests below stay eager, and the compiled
jit plus vmap path is proven by the slow sibling.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.io import BrainObs
from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.scripted import (
    AdaptiveForager,
    ChainAgent,
    FixedForager,
    RandomAgent,
    ReactiveForager,
    WaitNearWater,
)
from evolutionary_neural_networks.matter.scripted.ops import (
    _edible_scores,
    _far_liquid_scores,
    _far_seed_scores,
    _place_scores,
)
from evolutionary_neural_networks.matter.world import WorldConfig, init_world, run_steps
from evolutionary_neural_networks.scenarios.tasks.scripted_tasks import batched_params

AGENTS = (RandomAgent, ReactiveForager, WaitNearWater, ChainAgent, AdaptiveForager, FixedForager)
RED = (225 / 255, 80 / 255, 70 / 255)
GOLD = (200 / 255, 170 / 255, 80 / 255)
AIR = (170 / 255, 200 / 255, 235 / 255)
WATER = (40 / 255, 100 / 255, 220 / 255)
SOIL = (110 / 255, 80 / 255, 50 / 255)
CLAY = (180 / 255, 120 / 255, 90 / 255)
POWDER = 1.0 / 3.0
LIQUID = 2.0 / 3.0


def _obs(
    cells: dict[int, tuple[tuple[float, float, float], float]] | None = None, reward: float = 0.0, inv: bool = False
):
    """Build one observation of still air with the given near cells set."""
    spatial = np.zeros((54, 10), dtype=np.float32)
    spatial[:, :3] = AIR
    spatial[:, 3] = 1.0
    for index, (rgb, state) in (cells or {}).items():
        spatial[index] = (rgb[0], rgb[1], rgb[2], state, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    scalar = np.zeros((16,), dtype=np.float32)
    scalar[8] = 1.0 if inv else 0.0
    scalar[15] = 1.0
    return BrainObs(
        spatial=jnp.asarray(spatial),
        scalar=jnp.asarray(scalar),
        aim_features=jnp.asarray(spatial[22]),
        reward_delta=jnp.float32(reward),
        born=jnp.bool_(False),
    )


def _eat_wins(logits) -> bool:
    """Return where the eat choice wins the interact argmax."""
    return int(np.argmax(np.asarray(logits)[7:13])) == 1


def _interact_choice(logits) -> int:
    """Return the winning interact choice index (0 none, 1 eat, 2 pick, 3 place, 4 dig)."""
    return int(np.argmax(np.asarray(logits)[7:13]))


def _cells27(cells: dict[int, tuple[tuple[float, float, float], float]]) -> jax.Array:
    """Build a 27-cell patch of still air with the given cells set."""
    arr = np.zeros((27, 10), dtype=np.float32)
    arr[:, :3] = AIR
    arr[:, 3] = 1.0
    for index, (rgb, state) in cells.items():
        arr[index] = (rgb[0], rgb[1], rgb[2], state, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    return jnp.asarray(arr)


def test_duck_interface_jitted_deterministic() -> None:
    """Fast sibling: every agent repeats deterministically under one jit per kind.

    Round 3 row (mail 386 item 7): the former eager sibling took
    2.8 s cold with 179 compiles, one kernel per eager op across
    six kinds. Brief 372 section 3B.2 applies: each `apply` is at
    least 15 primitives and runs more than once, so it must call
    `jax.jit`; section 3B.4 allows default eager only for trivial
    under-10-op once helpers, which this is not. No conftest
    canonical fixture fits: `canonical_step_logit` and
    `canonical_pass_jits` compile world and pass steps, not a
    scripted `BrainObs` apply, and the kinds carry heterogeneous
    params and carries, so each kind gets one jitted apply called
    twice (six compiles; mail 389: two applies inside one jit could
    be merged by XLA, which would hide a nondeterministic apply).
    Every assert and seed
    from the eager sibling is kept: seed 3, logits shape (13,),
    exact repeat determinism, and carry-shape stability
    (initial carry versus carry after one apply). Real eager
    semantics stay covered by default in the stepwise tests
    below (near layout, chain phases, adaptive flip, random
    determinism) and for every kind in the slow sibling's eager
    loop, a section 3B.4(b) slow parity guard.
    """
    obs = _obs({22: (RED, 0.0)})
    for cls in AGENTS:
        agent = cls()
        params = agent.default_params()

        def run(c, o, agent=agent, params=params):
            """Apply once from the given carry."""
            return agent.apply(params, c, o)

        carry = agent.initialize_carry(jax.random.PRNGKey(3), None)
        run_jitted = jax.jit(run)
        first, carry2 = run_jitted(carry, obs)
        repeat, _again = run_jitted(carry, obs)
        assert first.logits.shape == (13,)
        np.testing.assert_array_equal(np.asarray(first.logits), np.asarray(repeat.logits))
        assert [x.shape for x in jax.tree.leaves(carry)] == [x.shape for x in jax.tree.leaves(carry2)]


@pytest.mark.slow
@pytest.mark.compiled
def test_duck_interface_jit_vmap_deterministic() -> None:
    """Every agent repeats deterministically; one shared compile covers jit and vmap.

    Per mail 344 the per-kind jit compiles are dropped: every kind is
    checked eagerly (shape, determinism, carry shapes, vmapped carry
    init), and a single jitted plus vmapped apply on one kind proves
    the compiled path for all of them. Slow in round 2 (mail 369)
    because the shared jit and vmap compiles dominate its row (2.7 s,
    146 compiles); its fast sibling is
    `test_duck_interface_jitted_deterministic` above.
    """
    obs = _obs({22: (RED, 0.0)})
    for cls in AGENTS:
        agent = cls()
        params = agent.default_params()
        carry = agent.initialize_carry(jax.random.PRNGKey(3), None)
        first, carry2 = agent.apply(params, carry, obs)
        repeat, _again = agent.apply(params, carry, obs)
        assert first.logits.shape == (13,)
        np.testing.assert_array_equal(np.asarray(first.logits), np.asarray(repeat.logits))
        second, carry3 = agent.apply(params, carry2, obs)
        assert second.logits.shape == (13,)
        assert [x.shape for x in jax.tree.leaves(carry2)] == [x.shape for x in jax.tree.leaves(carry3)]
        keys = jax.random.split(jax.random.PRNGKey(4), 3)
        carries = jax.vmap(lambda k, a=agent: a.initialize_carry(k, None))(keys)
        assert [x.shape[0] for x in jax.tree.leaves(carries)] == [3] * len(jax.tree.leaves(carries))
    agent = ReactiveForager()
    params = agent.default_params()
    carry = agent.initialize_carry(jax.random.PRNGKey(3), None)
    eager, _carry = agent.apply(params, carry, obs)
    jit_out, _jit_carry = jax.jit(lambda c, o: agent.apply(params, c, o))(carry, obs)
    assert bool(jnp.all(jnp.isfinite(jit_out.logits)))
    np.testing.assert_allclose(np.asarray(jit_out.logits), np.asarray(eager.logits), rtol=0, atol=0)
    keys = jax.random.split(jax.random.PRNGKey(4), 3)
    carries = jax.vmap(lambda k: agent.initialize_carry(k, None))(keys)
    batched_obs = jax.tree.map(lambda x: jnp.stack([x] * 3), obs)
    vmapped, _vmapped_carry = jax.jit(jax.vmap(lambda p, c, o: agent.apply(p, c, o)))(
        batched_params(params, 3), carries, batched_obs
    )
    assert vmapped.logits.shape == (3, 13)
    assert bool(jnp.all(jnp.isfinite(vmapped.logits)))


def test_near_layout_aims_match_senses() -> None:
    """Ahead, side, above, and below cells aim with the senses layout."""
    agent = ReactiveForager()
    cases = {22: (0.0, 0.0), 14: (0.0, 0.9), 12: (0.0, -0.9), 16: (0.9, 0.0), 10: (-0.9, 0.0)}
    for index, (pitch, yaw) in cases.items():
        carry = agent.initialize_carry(jax.random.PRNGKey(0), None)
        action, _carry = agent.apply(agent.default_params(), carry, _obs({index: (RED, 0.0)}))
        logits = np.asarray(action.logits)
        assert _eat_wins(logits), index
        assert logits[4] == pytest.approx(pitch, abs=0.01), index
        assert logits[5] == pytest.approx(yaw, abs=0.01), index


def test_far_seed_scores_ignore_underground_warm_soil() -> None:
    """Underground (du == -1) far blocks never score, even when warm soil."""
    warm_soil = (0.37, 0.29, 0.22)
    underground = (0, 1, 2, 9, 19, 20)
    patches = [_cells27({index: (warm_soil, POWDER)}) for index in underground]
    patches.append(_cells27({4: (warm_soil, POWDER)}))
    # One jitted vmap over the sweep (brief 372 section 3B item 3); same indexes and thresholds.
    scores = jax.jit(jax.vmap(_far_seed_scores))(jnp.stack(patches))
    for row, index in enumerate(underground):
        assert float(scores[row, index]) == -1.0, index
    assert float(scores[len(underground), 4]) > 0.15


def test_place_scores_fire_on_diagonal_liquid_neighbor() -> None:
    """A diagonally adjacent (26-neighbor) water cell makes the air cell plantable."""
    batch = jnp.stack(
        [
            _cells27({19: (SOIL, POWDER), 20: (WATER, LIQUID)}),
            _cells27({19: (SOIL, POWDER)}),
        ]
    )
    scores = jax.jit(jax.vmap(_place_scores))(batch)
    assert float(scores[0, 22]) > 0.5
    assert float(scores[1, 22]) < 0.0


def test_chain_phase2_without_liquid_near_steers_toward_far_liquid() -> None:
    """Phase 2 with no near liquid turns back toward far liquid, not away."""
    agent = ChainAgent()
    carry = agent.initialize_carry(jax.random.PRNGKey(0), None)
    carry["phase"] = jnp.int32(2)
    # Far block 4 (behind, body level) holds pooled water; near patch is all air.
    obs = _obs({31: (WATER, 0.44)}, inv=True)
    action, _carry = agent.apply(agent.default_params(), carry, obs)
    logits = np.asarray(action.logits)
    assert float(logits[0]) > 0.5
    assert float(logits[1]) == pytest.approx(0.0, abs=0.01)


def test_place_scores_fire_on_air_above_powder_next_to_liquid() -> None:
    """An air cell above soil with diagonal water is plantable; face-adjacent water is not.

    The A2 trace (brief 170) shows a seed placed in a face-adjacent
    inflow cell sinking below the standing row on the same step, so
    only diagonally wetted cells fire.
    """
    batch = jnp.stack(
        [
            _cells27({19: (SOIL, POWDER), 23: (WATER, LIQUID)}),
            _cells27({19: (SOIL, POWDER), 20: (WATER, LIQUID)}),
            _cells27({19: (SOIL, POWDER)}),
        ]
    )
    scores = jax.jit(jax.vmap(_place_scores))(batch)
    assert float(scores[0, 22]) < 0.0
    assert float(scores[1, 22]) > 0.5
    assert float(scores[2, 22]) < 0.0


def test_far_scores_pool_basin_and_seed_blocks() -> None:
    """Pooled far blocks score liquid and food despite diluted mean state."""
    basin_rgb = tuple(((18 * w + 9 * r) / 27.0) for w, r in zip(WATER, (130 / 255, 130 / 255, 135 / 255), strict=True))
    cells = _cells27({5: (basin_rgb, 0.44), 4: (GOLD, 0.74)})
    gold = jnp.asarray([[*GOLD]], dtype=jnp.float32)
    assert float(jax.jit(_far_liquid_scores)(cells)[5]) > 0.22
    assert float(jax.jit(_far_seed_scores)(cells)[4]) > 0.15
    assert float(jax.jit(lambda c: _edible_scores(c, gold, far=True))(cells)[4]) > 0.65
    assert float(jax.jit(lambda c: _edible_scores(c, gold))(cells)[4]) < 0.0


def test_chain_agent_advances_only_after_pick_dig_see_place() -> None:
    """Phase 1 needs a dig before seen water counts; phase 2 needs the drop."""
    agent = ChainAgent()
    params = agent.default_params()
    carry = agent.initialize_carry(jax.random.PRNGKey(0), None)
    _a, carry = agent.apply(params, carry, _obs(inv=False))
    assert int(carry["phase"]) == 0
    _a, carry = agent.apply(params, carry, _obs(inv=True))
    assert int(carry["phase"]) == 1
    _a, carry = agent.apply(params, carry, _obs({16: (WATER, LIQUID)}, inv=True))
    assert int(carry["phase"]) == 1 and not bool(carry["dug"])
    dig_obs = _obs({22: (CLAY, POWDER), 27: (WATER, 0.5)}, inv=True)
    action, carry = agent.apply(params, carry, dig_obs)
    assert _interact_choice(action.logits) == 4
    assert int(carry["phase"]) == 1 and bool(carry["dug"])
    _a, carry = agent.apply(params, carry, _obs({16: (WATER, LIQUID)}, inv=True))
    assert int(carry["phase"]) == 2
    _a, carry = agent.apply(params, carry, _obs(inv=True))
    assert int(carry["phase"]) == 2
    place_obs = _obs({19: (SOIL, POWDER), 20: (WATER, LIQUID)}, inv=False)
    action, carry = agent.apply(params, carry, place_obs)
    assert _interact_choice(action.logits) == 3
    assert int(carry["phase"]) == 3


def test_adaptive_flips_after_negative_reward_fixed_does_not() -> None:
    """One negative bite on the red cue flips the adaptive aim to the golden cue."""
    ahead_red = {22: (RED, 0.0), 14: (GOLD, 1.0 / 3.0)}
    adaptive = AdaptiveForager()
    carry = adaptive.initialize_carry(jax.random.PRNGKey(0), None)
    first, carry = adaptive.apply(adaptive.default_params(), carry, _obs(ahead_red))
    assert _eat_wins(np.asarray(first.logits))
    assert float(first.logits[5]) == pytest.approx(0.0, abs=0.01)
    assert bool(carry["pending_a"])
    second, carry = adaptive.apply(adaptive.default_params(), carry, _obs(ahead_red, reward=-20.0))
    assert float(carry["val_a"]) == pytest.approx(-10.0, abs=0.01)
    logits = np.asarray(second.logits)
    assert _eat_wins(logits)
    assert float(logits[5]) > 0.33

    fixed = FixedForager()
    carry = fixed.initialize_carry(jax.random.PRNGKey(0), None)
    _first, carry = fixed.apply(fixed.default_params(), carry, _obs(ahead_red))
    second, _carry = fixed.apply(fixed.default_params(), carry, _obs(ahead_red, reward=-20.0))
    logits = np.asarray(second.logits)
    assert _eat_wins(logits)
    assert float(logits[5]) == pytest.approx(0.0, abs=0.01)


def test_random_agent_deterministic_for_fixed_seed() -> None:
    """The random carry sequence repeats exactly for one seed, and differs for another seed."""
    agent = RandomAgent()
    obs = _obs()
    _a1, carry_a = agent.apply({}, agent.initialize_carry(jax.random.PRNGKey(7), None), obs)
    _a2, carry_b = agent.apply({}, agent.initialize_carry(jax.random.PRNGKey(7), None), obs)
    seq_a = []
    seq_b = []
    for _step in range(3):
        out_a, carry_a = agent.apply({}, carry_a, obs)
        out_b, carry_b = agent.apply({}, carry_b, obs)
        seq_a.append(np.asarray(out_a.logits))
        seq_b.append(np.asarray(out_b.logits))
    for left, right in zip(seq_a, seq_b, strict=True):
        np.testing.assert_array_equal(left, right)
    _a3, carry_c = agent.apply({}, agent.initialize_carry(jax.random.PRNGKey(8), None), obs)
    seq_c = []
    for _step in range(3):
        out_c, carry_c = agent.apply({}, carry_c, obs)
        seq_c.append(np.asarray(out_c.logits))
    assert any(not np.array_equal(left, right) for left, right in zip(seq_a, seq_c, strict=True))


@pytest.mark.slow
def test_world_rollout_with_scripted_agent(chem: Chemistry) -> None:
    """A scripted agent runs a jitted world rollout on a small grid."""
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=2, physics_ticks=2)
    cells = initial_cells(cfg.grid, chem)
    agent = ReactiveForager()
    state = init_world(cfg, chem, agent, jax.random.PRNGKey(0), cells=cells)
    genomes = batched_params(agent.default_params(), 2)
    final, metrics = jax.jit(lambda s: run_steps(s, genomes, chem, agent, cfg, 3))(state)
    assert metrics["food_eaten"].shape == (3, 2)
    assert float(final.step) == 3.0
    assert bool(jnp.all(jnp.isfinite(final.bodies.energy)))
