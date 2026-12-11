"""Tests for the world-agnostic brain I/O adapter and GrowingBrain matter mode (step 7a)."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.growing import (
    GrowingBrain,
    crossover_growing,
    learning_off,
    mutate_growing,
    retina_off,
)
from evolutionary_neural_networks.brains.io import BrainAction, BrainObs, matter_brain_config

# Captured on clean main (706bb20) BEFORE the step 7a edits: legacy GrowingBrain, fixed
# seed/config, 5 steps through apply with the fixed obs sequence in `_golden_obs`.
# Action columns: x_move, y_move, push, eat, hit, reproduce.
GOLDEN_ACTIONS = [
    [-0.2563115060329437, 0.4021003544330597, 0.0, 0.0, 0.0, 1.0],
    [-0.23348192870616913, 0.014747481793165207, 0.0, 0.0, 0.0, 0.0],
    [-0.19493789970874786, 0.0525183342397213, 0.0, 0.0, 0.0, 0.0],
    [-0.28376874327659607, -0.1525520533323288, 0.0, 0.0, 0.0, 0.0],
    [0.0009739747038111091, -0.1967347264289856, 0.0, 1.0, 0.0, 1.0],
]
GOLDEN_LAST_ENERGY = 13.999900817871094
GOLDEN_LAST_COST = 0.26570165157318115
GOLDEN_W_SUM = -0.38124603033065796
GOLDEN_E_SUM = -5.552391529083252
GOLDEN_STATE_SUM = -0.07091064006090164


def _matter_cfg(**overrides):
    cfg = {"GROW_HIDDEN_MAX": 8, "GROW_INIT_CONNS": 6, "GROW_HORMONES": 0}
    cfg.update(overrides)
    return matter_brain_config(**cfg)


def _obs(key_int: int, reward_delta: float = 4.0, born: bool = False) -> BrainObs:
    k_spatial, k_scalar, k_aim = jax.random.split(jax.random.PRNGKey(key_int), 3)
    scalar = jnp.concatenate(
        [
            0.5 * jax.random.normal(k_scalar, (15,), dtype=jnp.float32),
            jnp.ones((1,), jnp.float32),
        ]
    )
    return BrainObs(
        spatial=0.5 * jax.random.normal(k_spatial, (54, 10), dtype=jnp.float32),
        scalar=scalar,
        aim_features=0.5 * jax.random.normal(k_aim, (10,), dtype=jnp.float32),
        reward_delta=jnp.asarray(reward_delta, jnp.float32),
        born=jnp.asarray(born, jnp.bool_),
    )


def _run_steps(brain, genome, carry, obs, steps: int):
    action = None
    for _ in range(steps):
        action, carry = brain.apply(genome, carry, obs)
    return action, carry


def _golden_obs(cfg, t: int):
    from world.structs import AgentObservation  # JaxLife

    base = AgentObservation.dummy_obs(cfg)
    key = jax.random.PRNGKey(123 + t)
    k_grid, _k_self = jax.random.split(key)
    grid = 0.1 * jax.random.normal(k_grid, base.grid.shape, dtype=jnp.float32)
    self_vec = base.self.at[0].set(jnp.log(10.0 + t))
    self_vec = self_vec.at[1].set(jnp.log(1.0 + t))
    self_vec = self_vec.at[-1].set(1.0)
    return AgentObservation(grid, base.agents, base.bots, self_vec)


def test_matter_brain_config_defaults_have_no_jaxlife_keys() -> None:
    cfg = matter_brain_config()
    assert cfg["BRAIN_IO"] == "matter"
    assert cfg["BRAIN_N_OUTPUTS"] == 13
    assert cfg["BRAIN_SPATIAL_CELLS"] == 54
    assert cfg["BRAIN_SPATIAL_CHANNELS"] == 10
    assert cfg["BRAIN_SCALAR_INPUTS"] == 16
    assert cfg["BRAIN_RETINA_OUT_CHANNELS"] == 2
    assert cfg["GROW_HIDDEN_MAX"] == 64
    assert cfg["GROW_INIT_CONNS"] == 16
    assert cfg["GROW_LIFETIME_RIGL"] is False
    assert cfg["GROW_HORMONES"] == 4
    assert cfg["GROW_HORMONES_PHASIC"] is True
    assert cfg["GROW_RETINA"] is True
    for jaxlife_key in ("TERRAIN_VIEW_RANGE", "MESSAGE_SIZE", "LIFE_COST", "CELL_SIZE"):
        assert jaxlife_key not in cfg
    assert matter_brain_config(GROW_HIDDEN_MAX=8)["GROW_HIDDEN_MAX"] == 8
    brain = GrowingBrain(cfg)
    assert brain.matter
    assert brain.n_in == 54 * 2 + 16
    assert brain.n_out == 13
    assert brain.ret_shape == (10, 2)


@pytest.mark.slow
def test_legacy_golden_trace_matches_stored_values() -> None:
    from evolutionary_neural_networks.world.config import food_world_config

    cfg = food_world_config(
        food={"FOOD_PATCHES": 0, "GROW_HIDDEN_MAX": 8, "GROW_INIT_CONNS": 6},
        num_agents=8,
        map_size=16,
        seed=0,
    )
    assert "BRAIN_IO" not in cfg  # default legacy path
    brain = GrowingBrain(cfg)
    carry = brain.initialize_carry(jax.random.PRNGKey(0), (64,))
    genome = brain.init(jax.random.PRNGKey(1), carry, _golden_obs(cfg, 0))
    actions = []
    for t in range(5):
        action, carry = brain.apply(genome, carry, _golden_obs(cfg, t))
        actions.append(
            [
                float(action.x_move),
                float(action.y_move),
                float(action.push),
                float(action.eat),
                float(action.hit),
                float(action.reproduce),
            ]
        )
    np.testing.assert_allclose(actions, GOLDEN_ACTIONS, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(float(carry["last_energy"]), GOLDEN_LAST_ENERGY, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(float(carry["last_cost"]), GOLDEN_LAST_COST, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(float(carry["w"].sum()), GOLDEN_W_SUM, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(float(carry["e"].sum()), GOLDEN_E_SUM, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(float(carry["state"].sum()), GOLDEN_STATE_SUM, rtol=1e-6, atol=1e-7)


@pytest.mark.slow
def test_matter_roundtrip_jit_and_vmap() -> None:
    brain = GrowingBrain(_matter_cfg())
    obs = _obs(3)
    carry = brain.initialize_carry(jax.random.PRNGKey(0), (124,))
    genome = brain.init(jax.random.PRNGKey(1), carry, obs)
    assert genome["ret_w0"].shape == (10, 2)
    assert carry["ret_w"].shape == (10, 2)

    for _ in range(10):
        action, carry = brain.apply(genome, carry, obs)
        assert isinstance(action, BrainAction)
        assert action.logits.shape == (13,)
        assert bool(jnp.all(action.logits > -1.0)) and bool(jnp.all(action.logits < 1.0))

    def run10(carry_in):
        def step(_i, c):
            _a, c_next = brain.apply(genome, c, obs)
            return c_next

        return jax.lax.fori_loop(0, 10, step, carry_in)

    carry_jit_in = brain.initialize_carry(jax.random.PRNGKey(0), (124,))
    carry_jit = jax.jit(run10)(carry_jit_in)
    assert carry_jit["state"].shape == carry["state"].shape

    batch_genome = jax.tree.map(lambda x: jnp.broadcast_to(x, (4, *x.shape)), genome)
    batch_carry = jax.tree.map(lambda x: jnp.broadcast_to(x, (4, *x.shape)), carry_jit_in)
    batch_obs = jax.tree.map(lambda *xs: jnp.stack(xs), *[_obs(10 + i) for i in range(4)])
    vmapped = jax.vmap(lambda g, c, o: brain.apply(g, c, o))
    for _ in range(10):
        actions, batch_carry = vmapped(batch_genome, batch_carry, batch_obs)
        assert actions.logits.shape == (4, 13)
        assert bool(jnp.all(actions.logits > -1.0)) and bool(jnp.all(actions.logits < 1.0))


def test_matter_plasticity_reward_updates_w_and_ret_w() -> None:
    brain = GrowingBrain(_matter_cfg())
    obs = _obs(3, reward_delta=4.0)
    carry = brain.initialize_carry(jax.random.PRNGKey(0), (124,))
    genome = brain.init(jax.random.PRNGKey(1), carry, obs)
    _action, carry = _run_steps(brain, genome, carry, obs, 6)
    assert carry["ret_w"].shape == (10, 2)
    assert not np.allclose(np.asarray(carry["ret_w"]), np.clip(np.asarray(genome["ret_w0"]), -4.0, 4.0))
    w_start = np.clip(np.asarray(genome["w0"]), -4.0, 4.0) * np.asarray(genome["conn_mask"])
    assert not np.allclose(np.asarray(carry["w"]), w_start)


def test_matter_learning_off_freezes_w_and_ret_w_but_retina_off_only_ret_w() -> None:
    brain = GrowingBrain(_matter_cfg())
    obs = _obs(3, reward_delta=4.0, born=True)
    carry = brain.initialize_carry(jax.random.PRNGKey(0), (124,))
    genome = brain.init(jax.random.PRNGKey(1), carry, obs)

    c_off = brain.initialize_carry(jax.random.PRNGKey(0), (124,))
    _a, c_off = _run_steps(brain, learning_off(genome), c_off, obs, 6)
    w_frozen = np.clip(np.asarray(genome["w0"]), -4.0, 4.0) * np.asarray(genome["conn_mask"])
    np.testing.assert_allclose(np.asarray(c_off["w"]), w_frozen, rtol=0, atol=0)
    np.testing.assert_allclose(np.asarray(c_off["ret_w"]), np.asarray(genome["ret_w0"]), rtol=0, atol=0)

    c_ret = brain.initialize_carry(jax.random.PRNGKey(0), (124,))
    _a, c_ret = _run_steps(brain, retina_off(genome), c_ret, obs, 6)
    np.testing.assert_allclose(np.asarray(c_ret["ret_w"]), np.asarray(genome["ret_w0"]), rtol=0, atol=0)
    w_start = np.clip(np.asarray(genome["w0"]), -4.0, 4.0) * np.asarray(genome["conn_mask"])
    assert not np.allclose(np.asarray(c_ret["w"]), w_start)


def test_matter_jit_equals_eager_and_same_key_is_deterministic() -> None:
    brain = GrowingBrain(_matter_cfg())
    obs = _obs(3, reward_delta=4.0)
    carry = brain.initialize_carry(jax.random.PRNGKey(0), (124,))
    genome = brain.init(jax.random.PRNGKey(1), carry, obs)

    action_eager, carry_eager = _run_steps(brain, genome, carry, obs, 6)
    action_again, carry_again = _run_steps(brain, genome, carry, obs, 6)
    np.testing.assert_array_equal(np.asarray(action_again.logits), np.asarray(action_eager.logits))
    np.testing.assert_array_equal(np.asarray(carry_again["w"]), np.asarray(carry_eager["w"]))

    def run6(carry_in):
        def step(_i, c):
            _a, c_next = brain.apply(genome, c, obs)
            return c_next

        return jax.lax.fori_loop(0, 6, step, carry_in)

    carry_jit = jax.jit(run6)(carry)
    # XLA fusion can move the last bits, so jit matches eager to float32 tolerance, not bit-for-bit.
    np.testing.assert_allclose(np.asarray(carry_jit["w"]), np.asarray(carry_eager["w"]), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(np.asarray(carry_jit["ret_w"]), np.asarray(carry_eager["ret_w"]), rtol=1e-6, atol=1e-7)


@pytest.mark.slow
def test_matter_crossover_and_mutate_handle_2d_ret_w0() -> None:
    brain = GrowingBrain(_matter_cfg())
    obs = _obs(3)
    carry = brain.initialize_carry(jax.random.PRNGKey(0), (124,))
    g1 = brain.init(jax.random.PRNGKey(1), carry, obs)
    g2 = brain.init(jax.random.PRNGKey(2), carry, obs)

    mutated = mutate_growing(jax.random.PRNGKey(5), g1, 0.1, n_out=13)
    assert mutated["ret_w0"].shape == (10, 2)
    child = crossover_growing(jax.random.PRNGKey(6), g1, g2, n_out=13)
    assert child["ret_w0"].shape == (10, 2)
    same_parent = np.allclose(np.asarray(child["ret_w0"]), np.asarray(g1["ret_w0"])) or np.allclose(
        np.asarray(child["ret_w0"]), np.asarray(g2["ret_w0"])
    )
    assert bool(same_parent)


def test_matter_without_retina_uses_raw_spatial_inputs() -> None:
    brain = GrowingBrain(_matter_cfg(GROW_RETINA=False))
    assert brain.n_in == 54 * 10 + 16
    obs = _obs(3)
    carry = brain.initialize_carry(jax.random.PRNGKey(0), (556,))
    assert "ret_w" not in carry
    genome = brain.init(jax.random.PRNGKey(1), carry, obs)
    action, _carry = brain.apply(genome, carry, obs)
    assert action.logits.shape == (13,)


def test_matter_compile_fori_loop_under_3_seconds() -> None:
    brain = GrowingBrain(matter_brain_config())  # full defaults: hidden 64, hormones 4
    obs = _obs(3)
    carry = brain.initialize_carry(jax.random.PRNGKey(0), (124,))
    genome = brain.init(jax.random.PRNGKey(1), carry, obs)

    def run10(carry_in):
        def step(_i, c):
            _a, c_next = brain.apply(genome, c, obs)
            return c_next

        return jax.lax.fori_loop(0, 10, step, carry_in)

    start = time.perf_counter()
    compiled = jax.jit(run10).lower(carry).compile()
    out = compiled(carry)
    jax.block_until_ready(out)
    elapsed = time.perf_counter() - start
    assert out["state"].shape == (brain.m,)
    assert elapsed < 3.0, f"compile+run took {elapsed:.2f}s"


@pytest.mark.slow
def test_matter_import_and_step_with_agent_brains_blocked() -> None:
    """Matter mode imports and runs one step with `agent_brains` blocked (mail 117)."""
    src = Path(__file__).resolve().parents[2] / "src"
    code = (
        "import sys\n"
        "sys.modules['agent_brains'] = None\n"
        "sys.modules['agent_brains.brain'] = None\n"
        "import jax\n"
        "import jax.numpy as jnp\n"
        "from evolutionary_neural_networks.brains.growing import GrowingBrain\n"
        "from evolutionary_neural_networks.brains.io import BrainObs, matter_brain_config\n"
        "brain = GrowingBrain(matter_brain_config())\n"
        "obs = BrainObs(\n"
        "    spatial=jnp.zeros((54, 10), jnp.float32),\n"
        "    scalar=jnp.zeros((16,), jnp.float32),\n"
        "    aim_features=jnp.zeros((10,), jnp.float32),\n"
        "    reward_delta=jnp.zeros((), jnp.float32),\n"
        "    born=jnp.zeros((), jnp.bool_),\n"
        ")\n"
        "carry = brain.initialize_carry(jax.random.PRNGKey(0), (brain.n_in,))\n"
        "genome = brain.init(jax.random.PRNGKey(1), carry, obs)\n"
        "action, _carry = brain.apply(genome, carry, obs)\n"
        "assert action.logits.shape == (13,)\n"
        "print('OK')\n"
    )
    env = {**os.environ, "PYTHONPATH": str(src), "JAX_PLATFORMS": "cpu"}
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert "OK" in result.stdout


def test_matter_learning_off_invariant_to_reward() -> None:
    """learning_off through matter_brain_config()+BrainObs: same-key reward invariance (mail 223).

    Hormones and STDP zero, log_noise inherited untouched, w/ret_w/conn_mask frozen at step 0.
    With the same per-step RNG key sequence, reward_delta must not change actions/state.
    """
    from evolutionary_neural_networks.brains.growing import _HORMONE_ZERO_KEYS

    brain = GrowingBrain(matter_brain_config(GROW_HIDDEN_MAX=8, GROW_INIT_CONNS=6, GROW_HORMONES=4, GROW_STDP=True))
    carry0 = brain.initialize_carry(jax.random.PRNGKey(0), (124,))
    genome = brain.init(jax.random.PRNGKey(1), carry0, _obs(3, reward_delta=0.0))
    genome = {
        **genome,
        "hormone_emit": jnp.full_like(genome["hormone_emit"], 0.5),
        "hormone_m_emit": jnp.full_like(genome["hormone_m_emit"], 0.8),
        "hormone_rec_gain": jnp.full_like(genome["hormone_rec_gain"], 0.6),
        "hormone_rec_bias": jnp.full_like(genome["hormone_rec_bias"], 0.5),
        "hormone_rec_plast": jnp.full_like(genome["hormone_rec_plast"], 0.7),
        "hormone_rec_eta": jnp.full_like(genome["hormone_rec_eta"], 0.3),
        "hormone_rec_noise": jnp.full_like(genome["hormone_rec_noise"], -0.2),
        "hormone_rec_phasic_plast": jnp.full_like(genome["hormone_rec_phasic_plast"], 0.8),
        "hormone_rec_phasic_bias": jnp.full_like(genome["hormone_rec_phasic_bias"], 0.6),
        "stdp_f": jnp.full_like(genome["stdp_f"], 1.5),
        "log_noise": jnp.asarray(jnp.log(0.5), jnp.float32),
    }
    for k in _HORMONE_ZERO_KEYS:
        assert k in genome and float(jnp.abs(genome[k]).max()) > 0.0
    assert float(jnp.abs(genome["stdp_f"]).max()) > 0.0
    g_off = learning_off(genome)
    for k in _HORMONE_ZERO_KEYS:
        if k in g_off:
            np.testing.assert_array_equal(np.asarray(g_off[k]), 0.0)
    np.testing.assert_array_equal(np.asarray(g_off["stdp_f"]), 0.0)
    # Exploration noise is inherited untouched (mail 223 amendment 1).
    np.testing.assert_array_equal(np.asarray(g_off["log_noise"]), np.asarray(genome["log_noise"]))

    runs = {}
    for reward_delta in (0.0, 50.0, -50.0):
        # Same spatial/scalar/aim senses and the same carry RNG key on every run.
        obs = _obs(3, reward_delta=reward_delta)
        carry = brain.initialize_carry(jax.random.PRNGKey(0), (124,))
        logits, states = [], []
        frozen = None
        for _ in range(6):
            action, carry = brain.apply(g_off, carry, obs)
            np.testing.assert_array_equal(np.asarray(carry["hormones"]), 0.0)
            logits.append(np.asarray(action.logits))
            states.append(np.asarray(carry["state"]))
            if frozen is None:
                frozen = {
                    "w": np.asarray(carry["w"]),
                    "ret_w": np.asarray(carry["ret_w"]),
                    "conn_mask": np.asarray(carry["conn_mask"]),
                }
            else:
                np.testing.assert_array_equal(np.asarray(carry["w"]), frozen["w"])
                np.testing.assert_array_equal(np.asarray(carry["ret_w"]), frozen["ret_w"])
                np.testing.assert_array_equal(np.asarray(carry["conn_mask"]), frozen["conn_mask"])
        runs[reward_delta] = (logits, states)
    base_logits, base_states = runs[0.0]
    for reward_delta in (50.0, -50.0):
        logits, states = runs[reward_delta]
        for step_logits, base_step in zip(logits, base_logits, strict=True):
            np.testing.assert_array_equal(step_logits, base_step)
        for state, base_state in zip(states, base_states, strict=True):
            np.testing.assert_array_equal(state, base_state)
