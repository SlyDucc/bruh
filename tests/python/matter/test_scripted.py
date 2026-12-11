"""Tests for the scripted baseline agents (ADR 0012, slice 8).

Synthetic observations use the layout verified against `senses.py`:
near index `f * 9 + u * 3 + r` in `(forward, up, right)` order, so
22 is one step ahead, 14 is right, 12 is left, 16 is above, and 10
is below the body. The world rollout test is marked slow because
one `run_steps` compile on CPU takes over ten seconds.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.io import BrainObs
from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.scripted import (
    AdaptiveForager,
    ChainAgent,
    FixedForager,
    RandomAgent,
    ReactiveForager,
    WaitNearWater,
)
from evolutionary_neural_networks.matter.world import WorldConfig, init_world, run_steps
from evolutionary_neural_networks.scenarios.scripted_tasks import batched_params

CATALOG_DIR = Path(__file__).resolve().parents[3] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
AGENTS = (RandomAgent, ReactiveForager, WaitNearWater, ChainAgent, AdaptiveForager, FixedForager)
RED = (225 / 255, 80 / 255, 70 / 255)
GOLD = (200 / 255, 170 / 255, 80 / 255)
AIR = (170 / 255, 200 / 255, 235 / 255)


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog(CATALOG_DIR)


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


def test_duck_interface_jit_vmap_deterministic() -> None:
    """Every agent jits, vmaps, stays finite, and repeats deterministically."""
    obs = _obs({22: (RED, 0.0)})
    for cls in AGENTS:
        agent = cls()
        params = agent.default_params()
        carry = agent.initialize_carry(jax.random.PRNGKey(3), None)
        first, carry2 = agent.apply(params, carry, obs)
        repeat, _again = agent.apply(params, carry, obs)
        assert first.logits.shape == (13,)
        np.testing.assert_array_equal(np.asarray(first.logits), np.asarray(repeat.logits))
        jitted = jax.jit(lambda c, o, a=agent, p=params: a.apply(p, c, o))
        jit_out, _jit_carry = jitted(carry, obs)
        assert bool(jnp.all(jnp.isfinite(jit_out.logits)))
        np.testing.assert_allclose(np.asarray(jit_out.logits), np.asarray(first.logits), rtol=0, atol=0)
        second, carry3 = agent.apply(params, carry2, obs)
        assert second.logits.shape == (13,)
        assert [x.shape for x in jax.tree.leaves(carry2)] == [x.shape for x in jax.tree.leaves(carry3)]
        keys = jax.random.split(jax.random.PRNGKey(4), 3)
        carries = jax.vmap(lambda k, a=agent: a.initialize_carry(k, None))(keys)
        batched_obs = jax.tree.map(lambda x: jnp.stack([x] * 3), obs)
        params_batch = batched_params(params, 3)
        vmapped, _vmapped_carry = jax.vmap(lambda p, c, o, a=agent: a.apply(p, c, o))(
            params_batch, carries, batched_obs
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
    """The random carry sequence repeats exactly for one seed."""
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
