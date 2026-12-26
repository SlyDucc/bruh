"""Matter-mode `GrowingBrain` mechanism tests on tiny configs (ADR 0015).

Structural mutation and crossover keep every matter output neuron active, and hormones, STDP, predictive coding, dense
RigL, and discrete synapse levels all run (and switch off) in matter mode.
"""

from __future__ import annotations

import warnings

import flax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.growing import (
    GrowingBrain,
    enforce_masks,
    hormones_off,
    network_size,
    pc_off,
    phasic_off,
    stdp_off,
    stochastic_round,
)
from evolutionary_neural_networks.brains.io import BrainConfig, BrainObs, matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_crosser, growing_mutator

SEEDS = 50


def _obs(reward_delta: float = 0.0, *, key: int = 7, spatial_scale: float = 0.0) -> BrainObs:
    """A tiny matter observation: 4 cells by 4 channels, 4 scalars, zero aim features.

    Built in numpy from the seeded generator, then transferred once per leaf,
    so no eager jax kernel compiles per observation shape.
    """
    spatial = (spatial_scale * np.random.default_rng(key).standard_normal((4, 4))).astype(np.float32)
    return BrainObs(
        spatial=jnp.asarray(spatial),
        scalar=jnp.asarray(np.zeros((4,), np.float32)),
        aim_features=jnp.asarray(np.zeros((4,), np.float32)),
        reward_delta=jnp.asarray(np.float32(reward_delta)),
        born=jnp.asarray(np.zeros((), bool)),
    )


def _make(n_out: int = 13, seed: int = 3, **overrides):
    cfg = matter_brain_config(
        spatial_cells=4,
        spatial_channels=4,
        scalar_inputs=4,
        n_outputs=n_out,
        GROW_HIDDEN_MAX=4,
        GROW_INIT_CONNS=4,
        **overrides,
    )
    brain = GrowingBrain(cfg)
    key = jax.random.PRNGKey(seed)
    obs0 = _obs()
    # One jit for carry plus init: parameter creation compiles once per config
    # shape instead of once per eager op inside `init`.
    params = jax.jit(lambda k, o: brain.init(k, brain.initialize_carry(k, None), o))(key, obs0)
    params = params["params"] if "params" in params else params
    return cfg, brain, flax.core.unfreeze(params), obs0


def _tiny_genome(n_out: int):
    cfg, _brain, genome, _obs0 = _make(n_out, GROW_MUT_DEL_NEURON=1.0, GROW_MUT_ADD_NEURON=0.0)
    return cfg, genome


_RUNNERS: dict = {}


def _runner(brain, has_hormones: bool):
    """Return the cached scan jit for one brain, so repeated knockout runs compile once."""
    cache_key = (id(brain), has_hormones)
    run = _RUNNERS.get(cache_key)
    if run is None:

        @jax.jit
        def run(genome_, obs_, carry_, rewards_):
            def step(carry, reward):
                step_obs = BrainObs(
                    spatial=obs_.spatial,
                    scalar=obs_.scalar,
                    aim_features=obs_.aim_features,
                    reward_delta=reward,
                    born=obs_.born,
                )
                action, carry = brain.apply(genome_, carry, step_obs)
                row = carry["hormones"] if has_hormones else jnp.zeros((), jnp.float32)
                return carry, (action.logits, row)

            return jax.lax.scan(step, carry_, rewards_)

        # The cache holds `brain` alive through this closure, so its id stays unique.
        _RUNNERS[cache_key] = run
    return run


def _run_jit(brain, genome, obs, rewards, seed: int = 0):
    """Runs `apply` over rewards in one jitted scan; returns logits, final carry, and hormone traces."""
    carry0 = brain.initialize_carry(jax.random.PRNGKey(seed), None)
    has_hormones = "hormones" in carry0
    run = _runner(brain, has_hormones)
    carry, (logits, hormone_rows) = run(genome, obs, carry0, jnp.asarray(rewards, jnp.float32))
    logits_list = [np.asarray(row) for row in logits]
    hormones_list = [np.asarray(row) for row in hormone_rows] if has_hormones else []
    return logits_list, carry, hormones_list


def _any_differ(logits_a, logits_b) -> bool:
    return any(not np.allclose(a, b) for a, b in zip(logits_a, logits_b, strict=True))


@pytest.mark.parametrize("n_out", [13, 14])
def test_structural_mutation_keeps_all_outputs_active(n_out: int) -> None:
    """High-delete mutation over many seeds never deactivates an output neuron."""
    cfg, genome = _tiny_genome(n_out)
    mutate = growing_mutator(cfg)
    n_nodes = genome["node_mask"].shape[0]
    h_max = n_nodes - n_out
    keys = jnp.asarray(np.stack([np.asarray(jax.random.PRNGKey(i)) for i in range(SEEDS)]))

    @jax.jit
    def check(keys_, genome_):
        children = jax.vmap(lambda k: mutate(k, genome_, 0.01))(keys_)
        enforced = enforce_masks(children, n_out=n_out)
        _conns, hidden = network_size(children, n_out=n_out)
        expected = children["node_mask"][:, :h_max].sum(axis=-1)
        return children["node_mask"], enforced["node_mask"], hidden, expected

    child_nodes, enforced_nodes, hidden, expected = check(keys, genome)
    outputs = np.ones((SEEDS, n_out), dtype=np.float32)
    np.testing.assert_array_equal(np.asarray(child_nodes[:, h_max:]), outputs)
    np.testing.assert_array_equal(np.asarray(enforced_nodes[:, h_max:]), outputs)
    np.testing.assert_array_equal(np.asarray(hidden), np.asarray(expected))


@pytest.mark.parametrize("n_out", [13, 14])
def test_network_size_counts_only_hidden_slots(n_out: int) -> None:
    """`network_size` with the matter output count reports hidden neurons only."""
    _, genome = _tiny_genome(n_out)
    n_nodes = genome["node_mask"].shape[0]
    h_max = n_nodes - n_out

    @jax.jit
    def sizes(genome_):
        enforced = enforce_masks(genome_, n_out=n_out)
        _conns, hidden = network_size(enforced, n_out=n_out)
        return enforced["node_mask"], hidden

    enforced_nodes, hidden = sizes(genome)
    assert float(hidden) == float(np.asarray(enforced_nodes[:h_max]).sum())
    assert float(hidden) <= h_max


@pytest.mark.parametrize(("array", "dtype"), [(np.asarray, np.float64), (jnp.asarray, np.float32)])
def test_network_size_counts_only_connections_between_active_nodes(array, dtype) -> None:
    on = np.nextafter(dtype(0.5), dtype(1.0))
    nodes = array([[0.5, on, 1], [on, 0.5, 1]], dtype=dtype)
    connections = np.full((2, 3, 5), on, dtype=dtype)
    connections[:, 2, 1] = 0.5
    population = {"node_mask": nodes, "conn_mask": array(connections)}

    for n_out, hidden in [(1, [1, 1]), (array(2), [0, 1])]:
        counts, neurons = network_size(population, n_out=n_out)
        np.testing.assert_array_equal(counts, [7, 7])
        np.testing.assert_array_equal(neurons, hidden)


@pytest.mark.parametrize("n_out", [13, 14])
def test_crosser_preserves_all_outputs(n_out: int) -> None:
    """`growing_crosser` children keep every matter output neuron active."""
    cfg, _brain, g1, _obs0 = _make(n_out)
    _cfg, _brain2, g2, _obs1 = _make(n_out, seed=4)
    cross = growing_crosser(cfg)
    h_max = g1["node_mask"].shape[0] - n_out
    cross_jit = jax.jit(lambda k: cross(k, g1, g2))
    for seed in range(20):
        child = cross_jit(jax.random.PRNGKey(seed))
        np.testing.assert_array_equal(np.asarray(child["node_mask"][h_max:]), np.ones(n_out))


def test_crossover_overlap_gate_falls_back_to_p1() -> None:
    """A disjoint second parent fails the overlap gate, so the child is a copy of p1."""
    cfg, brain, g1, _obs0 = _make()
    conn = np.zeros_like(np.asarray(g1["conn_mask"]))
    sub = np.asarray(g1["conn_mask"])[brain.h_max :, : brain.n_in]
    dst_rel, src = np.argwhere(sub < 0.5)[0]
    conn[brain.h_max + int(dst_rel), int(src)] = 1.0
    g2 = {**g1, "conn_mask": jnp.asarray(conn), "w0": jnp.zeros_like(g1["w0"])}
    cross = growing_crosser(cfg)
    child = jax.jit(lambda k: cross(k, g1, g2))(jax.random.PRNGKey(0))
    expected = enforce_masks(g1, n_out=13)
    np.testing.assert_array_equal(np.asarray(child["conn_mask"]), np.asarray(expected["conn_mask"]))
    np.testing.assert_allclose(np.asarray(child["w0"]), np.asarray(expected["w0"]) * np.asarray(expected["conn_mask"]))


def _fill_like(array, value: float):
    """A filled copy of `array` built in numpy, so no eager kernel compiles per key."""
    return jnp.asarray(np.full(np.asarray(array).shape, value, dtype=np.asarray(array).dtype))


def _hormone_genome(genome) -> dict:
    out = dict(genome)
    fills = {
        "hormone_emit": 0.5,
        "hormone_m_emit": 0.8,
        "hormone_rec_gain": 0.6,
        "hormone_rec_bias": 0.5,
        "hormone_rec_plast": 0.7,
        "hormone_rec_eta": 0.3,
        "hormone_rec_noise": -0.2,
        "hormone_rec_phasic_plast": 0.8,
        "hormone_rec_phasic_bias": 0.6,
    }
    for key, value in fills.items():
        out[key] = _fill_like(out[key], value)
    return out


def test_tonic_and_phasic_hormones_and_knockouts() -> None:
    _cfg, brain, genome, obs = _make(GROW_HORMONES=2, GROW_HORMONES_PHASIC=True, GROW_RETINA=False)
    genome = _hormone_genome(genome)
    rewards = [8.0, -8.0, 8.0, -8.0]
    logits, _carry, hormones = _run_jit(brain, genome, obs, rewards)
    assert any(float(np.abs(h).max()) > 0.0 for h in hormones)

    off = hormones_off(genome)
    for key in ("hormone_emit", "hormone_m_emit", "hormone_rec_gain", "hormone_rec_phasic_bias"):
        assert float(np.abs(np.asarray(off[key])).max()) == 0.0
    off_logits, _c, off_hormones = _run_jit(brain, off, obs, rewards)
    assert all(float(np.abs(h).max()) == 0.0 for h in off_hormones)
    assert _any_differ(logits, off_logits)

    phasic_only = {**genome, "hormone_rec_plast": _fill_like(genome["hormone_rec_plast"], 0.0)}
    phasic_only["hormone_rec_phasic_plast"] = _fill_like(genome["hormone_rec_phasic_plast"], 2.0)
    phasic_logits, _c, _h = _run_jit(brain, phasic_only, obs, rewards)
    poff = phasic_off(phasic_only)
    assert float(np.abs(np.asarray(poff["hormone_rec_phasic_plast"])).max()) == 0.0
    assert float(np.abs(np.asarray(poff["hormone_rec_phasic_bias"])).max()) == 0.0
    poff_logits, _c, _h = _run_jit(brain, poff, obs, rewards)
    assert _any_differ(phasic_logits, poff_logits)


def test_stdp_changes_trace_and_stdp_off_removes_it() -> None:
    _cfg, brain, genome, _obs0 = _make(GROW_STDP=True, GROW_RETINA=False, GROW_HORMONES=0)
    base = _obs(spatial_scale=0.5)
    obs = BrainObs(
        spatial=base.spatial,
        scalar=jnp.asarray(np.ones((4,), np.float32)),
        aim_features=base.aim_features,
        reward_delta=base.reward_delta,
        born=base.born,
    )
    genome = {**genome, "stdp_f": _fill_like(genome["stdp_f"], 1.5)}
    genome["log_noise"] = jnp.asarray(np.float32(np.log(0.5)))
    _logits, carry, _h = _run_jit(brain, genome, obs, [8.0] * 6)
    assert float(np.abs(np.asarray(carry["e"])).max()) > 0.0
    off = stdp_off(genome)
    np.testing.assert_array_equal(np.asarray(off["stdp_f"]), 0.0)
    _logits_off, carry_off, _h = _run_jit(brain, off, obs, [8.0] * 6)
    assert not np.allclose(np.asarray(carry["e"]), np.asarray(carry_off["e"]))


def test_predictive_coding_learns_and_pc_off_freezes_it() -> None:
    _cfg, brain, genome, _obs0 = _make(GROW_PREDICTIVE=True, GROW_RETINA=False, GROW_HORMONES=0)
    base = _obs(spatial_scale=0.5)
    obs = BrainObs(
        spatial=base.spatial,
        scalar=jnp.asarray(np.full((4,), 0.5, np.float32)),
        aim_features=base.aim_features,
        reward_delta=base.reward_delta,
        born=base.born,
    )
    _logits, carry, _h = _run_jit(brain, genome, obs, [4.0] * 6)
    assert float(np.abs(np.asarray(carry["pc_P"])).max()) > 0.0
    assert bool(np.isfinite(float(carry["pc_err_mse"])))
    off = pc_off(genome)
    assert bool(np.isneginf(np.asarray(off["pc_log_eta_p"])))
    _logits_off, carry_off, _h = _run_jit(brain, off, obs, [4.0] * 6)
    np.testing.assert_array_equal(np.asarray(carry_off["pc_P"]), 0.0)


def _started_carry(brain, genome):
    """A born carry at full activity, so one `apply` step sees sprout and prune scores."""
    carry = brain.initialize_carry(jax.random.PRNGKey(0), None)
    carry = dict(carry)
    carry["started"] = jnp.asarray(np.bool_(True))
    carry["node_mask"] = jnp.asarray(np.asarray(genome["node_mask"]) > 0.5)
    carry["conn_mask"] = jnp.asarray(np.asarray(genome["conn_mask"]) > 0.5)
    carry["state"] = jnp.asarray(np.ones((brain.m,), np.float32))
    carry["last_pre"] = jnp.asarray(np.ones((brain.n_nodes,), np.float32))
    return carry


def test_dense_rigl_sprouts_new_synapses() -> None:
    _cfg, brain, genome, _obs0 = _make(GROW_LIFETIME_RIGL=True, GROW_RETINA=False, GROW_HORMONES=0)
    genome = {
        **genome,
        "log_theta_grow": jnp.asarray(np.float32(np.log(0.01))),
        "logit_grow_decay": jnp.asarray(np.float32(0.0)),
    }
    carry = _started_carry(brain, genome)
    before = float(np.asarray(carry["conn_mask"]).sum())
    obs = _obs(reward_delta=8.0)
    _action, new_carry = jax.jit(lambda c: brain.apply(genome, c, obs))(carry)
    assert float(np.asarray(new_carry["conn_mask"]).sum()) > before


def test_dense_rigl_prunes_weak_synapses() -> None:
    _cfg, brain, genome, _obs0 = _make(GROW_LIFETIME_RIGL=True, GROW_RETINA=False, GROW_HORMONES=0)
    genome = {
        **genome,
        "log_theta_grow": jnp.asarray(np.float32(np.log(1e9))),
        "log_prune_thresh": jnp.asarray(np.float32(np.log(0.1))),
        "log_prune_steps": jnp.asarray(np.float32(np.log(1.0))),
    }
    carry = _started_carry(brain, genome)
    before = float(np.asarray(carry["conn_mask"]).sum())
    assert before > 0.0
    obs = _obs(reward_delta=0.0)
    _action, new_carry = jax.jit(lambda c: brain.apply(genome, c, obs))(carry)
    assert float(np.asarray(new_carry["conn_mask"]).sum()) < before


def test_synapse_levels_slots_and_list_parity() -> None:
    cfg_dense, brain_dense, genome_dense, obs = _make(
        GROW_SYNAPSE_LEVELS=3,
        GROW_SYNAPSE_SLOTS=0,
        GROW_LIFETIME_RIGL=False,
        GROW_RETINA=False,
        GROW_HORMONES=0,
    )
    cfg_list, brain_list, genome_list, _o = _make(
        GROW_SYNAPSE_LEVELS=3,
        GROW_SYNAPSE_SLOTS=64,
        GROW_LIFETIME_RIGL=True,
        GROW_CANDIDATES=8,
        GROW_RETINA=False,
        GROW_HORMONES=0,
    )
    assert cfg_dense.synapse_levels == 3 and cfg_list.synapse_slots == 64
    base = _obs(spatial_scale=0.5)
    obs = BrainObs(
        spatial=base.spatial,
        scalar=jnp.asarray(np.ones((4,), np.float32)),
        aim_features=base.aim_features,
        reward_delta=base.reward_delta,
        born=base.born,
    )
    tweak = {
        "log_noise": jnp.asarray(np.float32(np.log(0.01))),
        "log_theta_grow": jnp.asarray(np.float32(np.log(1e9))),
    }
    genome_dense, genome_list = {**genome_dense, **tweak}, {**genome_list, **tweak}
    # One jit for the list preparation, reused as the run genome below instead
    # of recompiling the eager synapse-list ops a second time.
    prepared_list = jax.jit(lambda g: brain_list.prepare(g))(genome_list)
    syn = prepared_list["syn"]
    active = int(np.asarray(genome_list["conn_mask"]).sum())
    assert int(np.asarray(syn["on"]).sum()) == active
    assert bool(np.all(np.abs(np.asarray(syn["level0"])) <= 3))
    assert bool(np.all(np.asarray(syn["level0"])[np.asarray(syn["on"])] != 0))

    _logits_d, carry_dense, _h = _run_jit(brain_dense, genome_dense, obs, [4.0] * 3)
    _logits_l, carry_list, _h = _run_jit(brain_list, prepared_list, obs, [4.0] * 3)
    dense_levels = np.asarray(carry_dense["level"], dtype=np.float32)
    list_levels = np.zeros_like(dense_levels)
    dst, src = np.asarray(carry_list["syn_dst"]), np.asarray(carry_list["syn_src"])
    on = np.asarray(carry_list["syn_on"])
    list_levels[dst[on], src[on]] = np.asarray(carry_list["syn_level"], dtype=np.float32)[on]
    assert float(np.abs(dense_levels).max()) <= 3.0 and float(np.abs(list_levels).max()) <= 3.0
    np.testing.assert_array_equal(list_levels, dense_levels)

    rounded = jax.jit(stochastic_round)(jnp.asarray([0.2, 1.8], jnp.float32), jnp.asarray([0.5, 0.5], jnp.float32))
    np.testing.assert_array_equal(np.asarray(rounded), [0.0, 2.0])


def test_brain_io_validation_and_legacy_key_tolerance() -> None:
    """`BRAIN_IO` defaults to matter, rejects other values, and ignores legacy keys with a warning."""
    cfg, _brain, _genome, _obs0 = _make()
    assert cfg.n_outputs == 13
    cfg = cfg.to_dict()
    no_io = {k: v for k, v in cfg.items() if k != "BRAIN_IO"}
    assert GrowingBrain(BrainConfig.from_dict(no_io)).matter
    legacy = {**no_io, "GROW_SOCIAL": True, "WATER_BODIES": 2, "MESSAGE_SIZE": 4}
    with pytest.warns(UserWarning, match="GROW_SOCIAL, MESSAGE_SIZE, WATER_BODIES"):
        assert GrowingBrain(BrainConfig.from_dict(legacy)).brain_io == "matter"
    retired = {"GROW_COST_SYNAPSE": 0.0002, "GROW_COST_NEURON": 0.0, "GROW_COST_HORMONE": 0.0}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert BrainConfig.from_dict({**cfg, **retired}).to_dict() == cfg
    with pytest.raises(ValueError, match="BRAIN_IO"):
        BrainConfig.from_dict({**cfg, "BRAIN_IO": "jaxlife"})
