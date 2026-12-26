"""Check every storage form of the brain step against the plain NumPy version, with genes pushed past their limits."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _reference_brain import ReferenceBrain

from evolutionary_neural_networks.brains.growing import GrowingBrain, enforce_masks, learning_off
from evolutionary_neural_networks.brains.io import BrainObs, matter_brain_config

STEPS = 8
REWARDS = np.asarray([30.0, 5.0, -60.0, 3.0, 0.0, 60.0, -6.0, 12.0], np.float32)
BORN = np.arange(STEPS) == 2  # a birth on the step with the largest loss, so that its sign shows which signal wins
CASES = {
    "hormones": dict(hormones=3, stdp=True),
    "tonic_hormones": dict(hormones=3, hormones_phasic=False),
    "retina_channels": dict(hormones=0, retina_out_channels=3, retina_evolve=True, input_rules=True),
    "inherited_decay": dict(hormones=2, inherit_decay=True, retina_out_channels=3, retina_evolve=True),
    "levels": dict(hormones=2, synapse_levels=5, stdp=True, input_rules=True),
    "lifetime_growth": dict(hormones=2, lifetime_rigl=True),
    "list_growth": dict(
        hormones=2,
        lifetime_rigl=True,
        synapse_levels=5,
        synapse_slots=40,  # few enough that the list is full on some steps
        candidates=12,
        retina_out_channels=3,
        retina_evolve=True,
    ),
}
SALIENCE = dict(spatial_cells=54, spatial_channels=10, hormones=0, retina_out_channels=3)
CASES |= {
    "salience": dict(salience_far_heads=2, salience_near_heads=2, input_rules=True, **SALIENCE),
    "salience_patch": dict(salience_far_heads=2, salience_far_rays=False, **SALIENCE),
    "salience_near": dict(salience_near_heads=1, **SALIENCE),
}


def _config(**options):
    small = dict(spatial_cells=4, spatial_channels=4, scalar_inputs=3, n_outputs=4, hidden_max=4)
    return matter_brain_config(**{**small, **options})


def _wild_genome(config, seed):
    """A genome with loops, dormant slots that still hold genes, and values on both sides of every limit."""
    rng = np.random.default_rng(seed)
    genome = GrowingBrain(config).init(jax.random.PRNGKey(seed), None, None)
    genome = {k: np.asarray(v).copy() for k, v in genome.items()}
    for name, gene in genome.items():
        if name.startswith("hormone_") or name in ("abcde", "rule_offset", "stdp_f", "ret_a", "ret_b"):
            genome[name] = rng.normal(0, 1.2, gene.shape)
    genome["hormone_logit_decay"] = np.linspace(-1, 6, config.hormones)
    genome["w0"] = rng.normal(0, 2.5, genome["w0"].shape)
    genome["conn_mask"] = (rng.random(genome["w0"].shape) < 0.35).astype(np.float32)
    genome["node_mask"][:] = [1, 1, 0, 1, 1, 1, 0, 1]  # the masked output must still act
    genome["retain"] = np.linspace(-0.5, 1.3, 8)[[0, 7, 2, 4, 3, 5, 6, 1]]
    genome["oja"] = rng.choice([-0.5, 0.2, 6.0], 8)
    genome["ret_w0"] = rng.normal(0, 2.5, genome["ret_w0"].shape)
    genome["ret_log_eta"] = np.log(rng.uniform(0.3, 0.9, genome["ret_log_eta"].shape))
    genome["ret_log_decay"] = np.log(rng.uniform(0.05, 0.3, genome["ret_log_decay"].shape))
    genome["ret_logit_trace"] = rng.normal(0, 1, genome["ret_logit_trace"].shape)
    for name in [name for name in genome if name.startswith("sal_")]:
        genome[name] = rng.normal(0, 2.0, genome[name].shape)
        if "temp" in name:
            genome[name][0] = np.log(40.0)  # past the cap of 12
    genome["log_decay"], genome["log_eta"], genome["log_noise"] = np.log(0.08), np.log(0.25), np.log(0.4)
    if config.inherit_decay and seed == 1:
        genome["log_decay"] = np.log(1.5)  # more than a full step back to the inherited weights
    genome["log_theta_grow"], genome["logit_grow_decay"] = np.log(0.3), 0.5
    genome["log_prune_thresh"], genome["log_prune_steps"] = np.log(0.4), [0.0, np.log(1.7)][seed]
    if "log_unit" in genome:
        genome["log_unit"] = rng.uniform(-2.0, 1.0, 8)
    return {k: jnp.asarray(v, jnp.float32) for k, v in genome.items()}


def _senses(config, seed):
    """Random scenes in which one cell in five is empty."""
    rng = np.random.default_rng(seed + 100)
    cells, channels = config.spatial_cells, config.spatial_channels
    scene = rng.normal(0, 0.8, (STEPS, cells, channels)) * (rng.random((STEPS, cells, 1)) > 0.2)
    scalar, aim = rng.normal(0, 0.8, (STEPS, 3)), rng.normal(0, 0.8, (STEPS, channels))
    return BrainObs(*(jnp.asarray(x, jnp.float32) for x in (scene, scalar, aim, REWARDS)), jnp.asarray(BORN))


def _as_matrix(brain, genome, carry):
    """The compared parts of a carry, with a synapse list spread over the full matrix."""
    out = {k: np.asarray(carry[k]) for k in ("state", "last_pre", "ret_w", "ret_e")}
    out |= {k: np.asarray(carry[k]) for k in ("hormones", "sal_q_far", "sal_eq_far") if k in carry}
    if brain.list_rigl:
        genome = dict(syn={k: carry[f"syn_{k}"] for k in ("src", "dst", "on")})
    if not brain.slots:
        out |= dict(w=np.asarray(carry["level" if brain.levels else "w"]), e=np.asarray(carry["e"]))
        return out | dict(on=np.asarray(carry["conn_mask"]))
    syn = {k: np.asarray(v) for k, v in genome["syn"].items()}
    at = syn["dst"][syn["on"]], syn["src"][syn["on"]]
    assert len(set(zip(*at, strict=True))) == len(at[0]), "a pair of neurons has two list entries"
    values = dict(w=carry["syn_level" if brain.levels else "w"], e=carry["syn_e"], on=syn["on"])
    for name, value in values.items():
        assert not np.asarray(value)[~syn["on"]].any()
        out[name] = np.zeros((brain.m, brain.n_nodes))
        out[name][at] = np.asarray(value)[syn["on"]]
    return out


def _brains(config):
    """The full-matrix brain and, for fixed wiring, the list brain. Growth of level brains needs the list."""
    yield GrowingBrain(config)
    if config.synapse_levels and not config.synapse_slots:
        yield GrowingBrain(replace(config, synapse_slots=128))
    elif not config.lifetime_rigl:
        yield GrowingBrain(config, float_slots=128)


def _check_life(config, genome, seed):
    """Compare each brain with the plain version after every step. Return the plain versions.

    Rounding differences roughly double each step in the loops of a wild genome, and reach 3e-4 at step 8.
    """
    senses, plains = _senses(config, seed), []
    for brain in _brains(config):
        packed = brain.prepare(genome)
        apply = jax.jit(brain.apply)
        carry = brain.initialize_carry(jax.random.PRNGKey(0), None)
        plain = ReferenceBrain(config, genome, slots=brain.slots)
        plains.append(plain)
        for t in range(STEPS):
            obs = jax.tree.map(lambda x, t=t: x[t], senses)
            if brain.list_rigl:
                plain.pool = _pool(carry)
            action, carry = apply(packed, carry, obs)
            np.testing.assert_allclose(action.logits, plain.step(obs, t), atol=1e-3, err_msg=f"logits at step {t}")
            actual, expected = _as_matrix(brain, packed, carry), plain.carry()
            for name, value in expected.items():
                np.testing.assert_allclose(actual[name], value, atol=1e-3, err_msg=f"{name} at step {t}")
            if brain.list_rigl:
                _check_pool(plain, _pool(carry))
    return plains


def _pool(carry):
    names = ("cand_src", "cand_dst", "cand_score")
    return [list(row) for row in zip(*(np.asarray(carry[k]).tolist() for k in names), strict=True)]


def _check_pool(plain, pool):
    """Candidates that stay keep their pair and score. New ones join two active nodes and start from zero."""
    for k, (source, target, score) in enumerate(pool):
        if k in plain.replaced:
            assert score == 0 and (target, source) in plain.valid
        else:
            np.testing.assert_allclose([source, target, score], plain.pool[k], atol=1e-4)


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("case", CASES)
def test_step_follows_the_written_rules(case, seed):
    config = _config(**CASES[case])
    genome = _wild_genome(config, seed)
    if case == "list_growth":
        genome = enforce_masks(genome, n_out=4, n_spatial=4)
    before = len(ReferenceBrain(config, genome).syn)
    for plain in _check_life(config, genome, seed):
        assert (len(plain.syn) != before) == config.lifetime_rigl


@pytest.mark.parametrize("case", ["lifetime_growth", "list_growth"])
def test_a_brain_that_cannot_learn_keeps_its_wiring(case):
    """With a zero learning rate, active growth and prune genes must not change the synapses."""
    config = _config(**CASES[case])
    genome = enforce_masks(_wild_genome(config, 0), n_out=4, n_spatial=4)
    genome["log_eta"] = jnp.asarray(-jnp.inf, jnp.float32)
    born = set(ReferenceBrain(config, genome).syn)
    for plain in _check_life(config, genome, 0):
        assert set(plain.syn) == born


def test_learning_off_also_stops_predictive_coding():
    config = _config(hormones=2, stdp=True, predictive=True, lifetime_rigl=True)
    genome, senses = _wild_genome(config, 0), _senses(config, 0)

    def weights(genome):
        brain, seen = GrowingBrain(config), []
        apply, carry = jax.jit(brain.apply), brain.initialize_carry(jax.random.PRNGKey(0), None)
        for t in range(STEPS):
            carry = apply(genome, carry, jax.tree.map(lambda x, t=t: x[t], senses))[1]
            seen.append(np.asarray(carry["w"]))
        return seen

    off = weights(learning_off(genome))
    for later in off[1:]:
        np.testing.assert_array_equal(later, off[0])
    live = weights({**learning_off(genome), "pc_log_eta_f": genome["pc_log_eta_f"]})
    assert not np.array_equal(live[-1], live[0])


def test_x64_scan_can_grow_list_synapses():
    config = _config(**CASES["list_growth"])
    brain = GrowingBrain(config)

    @jax.jit
    def grow(key, senses):
        genome = brain.prepare(brain.init(key, None, None))
        genome["log_theta_grow"] = jnp.float32(-20)

        def step(carry, obs):
            return brain.apply(genome, carry, obs)[1], None

        final, _ = jax.lax.scan(step, brain.initialize_carry(key, None), senses)
        return final["syn_on"].sum()

    with jax.enable_x64(True):
        assert grow(jax.random.PRNGKey(0), _senses(config, 0)) > config.init_conns
