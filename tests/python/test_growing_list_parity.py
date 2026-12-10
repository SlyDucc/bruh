"""G2a: synapse-list level brains match the dense level brain step by step (ADR 0011 Step 1).

Parity contract (read from `brains/growing.py`): the dense level brain (`GROW_SYNAPSE_LEVELS=15`,
`GROW_SYNAPSE_SLOTS=0`, lifetime RigL off) and the synapse-list brain (`GROW_SYNAPSE_SLOTS>=` the number of
active connections) quantize identically. A starting level is `clip(round(abs(w0) / unit[dst]), 1, 15)` in the
sign of `w0`. Each step applies `dlvl = (eta_eff * M * e - decay * w) / unit[dst]`, stochastically rounded
with `hash_uniform(jump_bits, dst * n_nodes + src, salt)`, so the same slot index draws the same numbers in
both forms and the integer levels match exactly. State and actions then match to float tolerance. Exact
parity with the float brain (`GROW_SYNAPSE_LEVELS=0`) is impossible by design: levels are whole numbers.

Bounds of the contract: a genome with more connections than slots keeps only the first slots (in
`dst * n_nodes + src` order), so parity needs slots >= active connections. Dense RigL with levels is rejected
by construction, so a list brain with lifetime RigL has no dense counterpart; its contract is that growth and
pruning switched off by their genes reproduce the fixed-wiring list brain exactly.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from world.structs import AgentObservation  # JaxLife

from evolutionary_neural_networks.brains.growing import GrowingBrain, learning_off
from evolutionary_neural_networks.brains.hebbian import n_inputs
from evolutionary_neural_networks.brains.reference import TERRAIN_FIELDS
from evolutionary_neural_networks.world.config import food_world_config

LEVELS = 15
# 5 steps: levels and retina move from step 1 and RigL growth fires at step 1 in every combo (probed),
# so the parity checks stay non-vacuous at half the steps.
STEPS = 5


# Shrunk test size (round 3): view range 2 instead of 4. Cold compile is dominated by the graph's op
# count, so this only trims each first-_run compile by about 0.1-0.2 s, but every non-vacuity check
# still fires at this size (levels, RigL growth, retina, hormones all probed). Shrinking the hidden
# size measured no further gain (and broke the exact last_cost equality at range 2), so it stays at 6.
# The arena test overrides the view range back to 3 (see there).
def _cfg(slots=0, rigl=False, **extra):
    food = {
        "GROW_SYNAPSE_LEVELS": LEVELS,
        "GROW_SYNAPSE_SLOTS": slots,
        "GROW_LIFETIME_RIGL": rigl,
        "GROW_HIDDEN_MAX": 6,
        "GROW_INIT_CONNS": 12,
        "FOOD_PATCHES": 0,
        "TERRAIN_VIEW_RANGE": 2,
        **extra,
    }
    return food_world_config(food=food, num_agents=8, map_size=16, seed=0)


def _grown(brain):
    """One genome with hidden neurons and recurrent edges, at a learning rate that moves levels.

    Built directly with a seeded NumPy generator instead of `brain.init` plus six eager
    `mutate_growing` rounds (about 11 s per call in the old form, and `init` alone costs seconds
    the first time each shape is seen). The mutated genomes had all hidden neurons active and about
    20 connections, with `w0` zero outside `conn_mask` (the convention `mutate_growing` enforces);
    this keeps those sizes and the `w0 * 20` scale. The other parameters mirror `brain.init`
    (same keys, shapes, and dtypes for the flags in this file) so `apply` sees the usual genome.
    """
    rng = np.random.default_rng(20261210)
    m, n_nodes, n_in, h_max, n_out = brain.m, brain.n_nodes, brain.n_in, brain.h_max, brain.n_out
    node_mask = np.zeros((m,), np.float32)
    node_mask[h_max:] = 1.0
    node_mask[:h_max] = 1.0  # every hidden slot active, as the six mutation rounds left it
    conn_mask = np.zeros((m, n_nodes), np.float32)
    if h_max > 0:
        for h in range(h_max):  # one input edge per hidden neuron
            conn_mask[h, int(rng.integers(n_in))] = 1.0
        if h_max > 1:  # a recurrent ring through the hidden neurons
            for h in range(h_max):
                conn_mask[h, n_in + (h + 1) % h_max] = 1.0
        for o in range(n_out):  # one hidden edge per output
            conn_mask[h_max + o, n_in + int(rng.integers(h_max))] = 1.0
    while conn_mask.sum() < 22:  # top up with input -> output edges to the mutated size (~20)
        conn_mask[h_max + int(rng.integers(n_out)), int(rng.integers(n_in))] = 1.0
    w0 = (0.1 * rng.standard_normal((m, n_nodes)) * conn_mask).astype(np.float32)
    retain = np.zeros((m,), np.float32)
    if h_max > 0:
        retain[:h_max] = rng.uniform(0.0, 0.9, (h_max,)).astype(np.float32)

    def arr(x):
        return jnp.asarray(np.asarray(x, np.float32))

    g = {
        "w0": arr(w0),
        "conn_mask": arr(conn_mask),
        "node_mask": arr(node_mask),
        "abcde": arr(0.3 * rng.standard_normal((5, m))),
        "log_eta": arr(np.log(0.1)),
        "logit_trace": arr(2.0),
        "log_decay": arr(np.log(1e-3)),
        "log_noise": arr(np.log(0.2)),
        "oja": arr(np.full((m,), 0.1)),
        "retain": arr(retain),
        "log_theta_grow": arr(np.log(0.25)),
        "logit_grow_decay": arr(2.0),
        "log_prune_thresh": arr(np.log(0.02)),
        "log_prune_steps": arr(np.log(40.0)),
    }
    if brain.levels:
        g["log_unit"] = arr(np.full((m,), np.log(0.25)))
    if brain.n_hormones > 0:
        kh = brain.n_hormones
        g.update(
            {
                "hormone_logit_decay": arr(np.linspace(0.5, 3.5, kh)),
                "hormone_emit": arr(np.zeros((kh, m))),
                "hormone_m_emit": arr(np.zeros((kh,))),
                "hormone_rec_gain": arr(np.zeros((kh, m))),
                "hormone_rec_bias": arr(np.zeros((kh, m))),
                "hormone_rec_plast": arr(np.zeros((kh, m))),
                "hormone_rec_eta": arr(np.zeros((kh,))),
                "hormone_rec_noise": arr(np.zeros((kh,))),
            }
        )
        if brain.hormones_phasic:
            g["hormone_rec_phasic_plast"] = arr(np.zeros((kh, m)))
            g["hormone_rec_phasic_bias"] = arr(np.zeros((kh, m)))
    if brain.stdp:
        g["stdp_f"] = arr(np.zeros((m,)))
    if brain.retina:
        g.update(
            {
                "ret_w0": arr(0.3 * rng.standard_normal(4)),
                "ret_a": arr(0.3 * rng.standard_normal()),
                "ret_b": arr(0.3 * rng.standard_normal()),
                "ret_log_eta": arr(np.log(0.2)),
                "ret_logit_trace": arr(-2.0),
                "ret_log_decay": arr(np.log(0.005)),
            }
        )
        if brain.social:
            g["ret_msg_w"] = arr(np.zeros((brain.msg_channels, 4)))
        if brain.asym_cue:
            g["ret_scent_w"] = arr(np.zeros((4,)))
    if brain.imitation:
        g["imitation_w"] = arr(0.0)
        g["social_eat_w"] = arr(0.0)
        if brain.retina:
            g["ret_soc_eat_w"] = arr(0.0)
            g["ret_soc_de_w"] = arr(0.0)
    if brain.predictive:
        g.update(
            {
                "pc_log_eta_p": arr(np.log(0.02)),
                "pc_log_eta_f": arr(np.log(0.02)),
                "pc_log_eta_q": arr(np.log(0.02)),
                "pc_log_decay": arr(np.log(0.01)),
                "pc_log_homeo": arr(np.log(0.005)),
                "pc_logit_target": arr(-1.1),
            }
        )
    return {**g, "log_eta": jnp.asarray(jnp.log(2.0), jnp.float32), "w0": g["w0"] * 20.0}


def _dirty(g):
    """Seeded non-zero values for the zero-init hormone, STDP, retina-social, and imitation genes.

    Drawn with NumPy (seed 100 + index per key) instead of eager `jax.random.normal`, whose
    per-shape dispatch cost seconds across the flag combos; the values stay seeded and non-zero.
    """
    keys = [k for k in g if k.startswith("hormone_") or k in ("stdp_f", "ret_msg_w", "imitation_w", "social_eat_w")]
    out = {
        **g,
        **{
            k: g[k] + jnp.asarray((0.3 * np.random.default_rng(100 + i).standard_normal(g[k].shape)).astype(np.float32))
            for i, k in enumerate(keys)
        },
    }
    for k in ("ret_soc_eat_w", "ret_soc_de_w"):
        if k in out:
            out[k] = out[k] + 0.3
    return out


def _obs(brain, cfg, t):
    """A dummy observation with swinging energy and live social, predator, and carry inputs."""
    obs0 = AgentObservation.dummy_obs(cfg)
    energy = 32.0 + 10.0 * np.sin(t) + t
    s = obs0.self.at[0].set(jnp.log(energy + 1e-4)).at[1].set(jnp.log(1.0 + t + 1e-4))
    r = int(cfg["TERRAIN_VIEW_RANGE"])
    side = 2 * r + 1
    center_food = (r * TERRAIN_FIELDS) * side + r
    grid = obs0.grid.at[center_food].set(20.0 + t).at[0].set(5.0 + t)
    kw = {**obs0.__dict__, "self": s, "grid": grid}
    if brain.social and obs0.agents.shape[0] > 0:
        ag = obs0.agents.at[0, 0].set(jnp.log(30.0)).at[0, 2].set(8.0 * np.cos(t)).at[0, 3].set(8.0 * np.sin(t))
        ag = ag.at[0, brain.self_msg_off].set(0.5)
        if ag.shape[1] > brain.self_msg_off + 1:
            ag = ag.at[0, brain.self_msg_off + 1].set(-0.3)
        if brain.carry:
            ag = ag.at[0, brain.carry_off + 1].set(10.0)
        if brain.imitation and ag.shape[1] > 7:
            ag = ag.at[0, 4].set(0.7).at[0, 5].set(-0.2).at[0, 7].set(1.0)
        kw["agents"] = ag
        kw["self"] = kw["self"].at[brain.other_msg_off].set(0.4)
    if brain.predators:
        kw["bots"] = (
            jnp.zeros((1, obs0.bots.shape[1]), jnp.float32)
            .at[0, 0]
            .set(jnp.log(20.0))
            .at[0, 1]
            .set(5.0)
            .at[0, 2]
            .set(-3.0)
        )
    if brain.carry:
        kw["self"] = kw["self"].at[brain.carry_off].set(1.0).at[brain.carry_off + 1].set(12.0)
    return AgentObservation(**kw)


_JIT_CACHE = {}


def _apply_fn(brain, fast):
    """Jitted `brain.apply`, compiled once per distinct brain config and reused across brain instances.

    Every `GrowingBrain` attribute is derived from its config in `__init__`, so brains with equal
    configs trace identically; the cached function from the first such brain is valid for all of them.
    """
    if not fast:
        return brain.apply
    key = tuple(sorted((str(k), repr(v)) for k, v in brain.config.items()))
    fn = _JIT_CACHE.get(key)
    if fn is None:
        fn = jax.jit(brain.apply)
        _JIT_CACHE[key] = fn
    return fn


def _run(brain, genome, cfg, key, steps=STEPS, fast=True):
    """Run `steps` brain steps on the dummy observations. Jitted by default; `fast=False` is the plain path."""
    apply = _apply_fn(brain, fast)
    c = brain.initialize_carry(key, (64,))
    actions, carries = [], []
    for t in range(steps):
        a, c = apply(genome, c, _obs(brain, cfg, t))
        actions.append(a)
        carries.append(c)
    return actions, carries


def _dense_from_list(brain, syn, values, dtype):
    dense = np.zeros((brain.m, brain.n_nodes), dtype)
    on = np.asarray(syn["on"])
    dense[np.asarray(syn["dst"])[on], np.asarray(syn["src"])[on]] = np.asarray(values).astype(dtype)[on]
    return dense


def _assert_actions_match(actions_d, actions_l):
    for t, (ad, al) in enumerate(zip(actions_d, actions_l, strict=True)):
        for field in ("x_move", "y_move", "hit", "message_other"):
            if hasattr(ad, field):
                np.testing.assert_allclose(
                    float(getattr(al, field)), float(getattr(ad, field)), atol=1e-6, err_msg=f"step {t} {field}"
                )
        for field in ("self_message", "other_message"):
            vd = getattr(ad, field, None)
            if vd is not None:
                np.testing.assert_allclose(
                    np.asarray(getattr(al, field)), np.asarray(vd), atol=1e-6, err_msg=f"step {t} {field}"
                )
        assert bool(al.eat) == bool(ad.eat) and bool(al.reproduce) == bool(ad.reproduce), f"step {t} flags"


def _check_list_vs_dense(extra, slots=64, prepared=True):
    cfg_d, cfg_l = _cfg(**extra), _cfg(slots=slots, **extra)
    dense, lst = GrowingBrain(cfg_d), GrowingBrain(cfg_l)
    g = _dirty(_grown(dense))
    # Force active edges from the predator/carry input range [n_inputs(cfg), n_in) to outputs: the
    # random grown genome may have none there, and those inputs must reach list synapses too.
    base_in = n_inputs(cfg_d)
    extra_src = list(range(base_in, dense.n_in))[:4]
    if extra_src:
        cm, w0 = g["conn_mask"], g["w0"]
        for i, s in enumerate(extra_src):
            d = dense.h_max + i % dense.n_out
            cm = cm.at[d, s].set(1.0)
            w0 = w0.at[d, s].set(4.0 if i % 2 == 0 else -4.0)
        g = {**g, "conn_mask": cm, "w0": w0}
    syn = lst.synapse_list(g)
    n_on = int(syn["on"].sum())
    assert 0 < n_on <= slots  # the contract needs slots >= active connections
    if extra_src:
        hit = (
            np.asarray(syn["on"]) & (np.asarray(syn["src"]) >= base_in) & (np.asarray(syn["src"]) < dense.n_in)
        ).any()
        assert bool(hit), "no active list slot reads a predator/carry-range input"
    gl = lst.prepare(g) if prepared else g
    actions_d, carries_d = _run(dense, g, cfg_d, jax.random.PRNGKey(5))
    actions_l, carries_l = _run(lst, gl, cfg_l, jax.random.PRNGKey(5))
    for t, (cd, cl) in enumerate(zip(carries_d, carries_l, strict=True)):
        np.testing.assert_array_equal(
            _dense_from_list(lst, syn, cl["syn_level"], np.int32), np.asarray(cd["level"]), err_msg=f"step {t} level"
        )
        np.testing.assert_allclose(
            _dense_from_list(lst, syn, cl["syn_e"], np.float32),
            np.asarray(cd["e"]),
            atol=1e-5,
            err_msg=f"step {t} eligibility",
        )
        np.testing.assert_allclose(
            np.asarray(cl["state"]), np.asarray(cd["state"]), atol=1e-5, err_msg=f"step {t} state"
        )
        assert float(cl["last_cost"]) == float(cd["last_cost"]), f"step {t} cost"
        for k in ("hormones", "ret_w", "ret_e"):
            if k in cd:
                np.testing.assert_allclose(np.asarray(cl[k]), np.asarray(cd[k]), atol=1e-6, err_msg=f"step {t} {k}")
    _assert_actions_match(actions_d, actions_l)
    # Non-vacuity: learning moved levels and the optional modules carried live values.
    assert not np.array_equal(np.asarray(carries_d[0]["level"]), np.asarray(carries_d[-1]["level"]))
    assert float(np.abs(np.asarray(carries_d[-1]["state"])).max()) > 0.0
    if dense.n_hormones > 0:
        assert float(np.abs(np.asarray(carries_d[-1]["hormones"])).max()) > 0.0
    if dense.retina:
        assert not np.allclose(np.asarray(carries_d[0]["ret_w"]), np.asarray(carries_d[-1]["ret_w"]))


ALL_FLAGS = {
    "GROW_SOCIAL": True,
    "GROW_RETINA": True,
    "PREDATORS": 2,
    "ALLOW_CARRY": True,
    "GROW_HORMONES": 3,
    "GROW_HORMONES_PHASIC": True,
    "GROW_STDP": True,
    "GROW_COST_SYNAPSE": 0.01,
    "GROW_COST_NEURON": 0.05,
    "GROW_COST_HORMONE": 0.02,
}

COMBOS = [
    {},
    {"GROW_HORMONES": 2},
    {"GROW_HORMONES": 2, "GROW_HORMONES_PHASIC": True},
    {"GROW_HORMONES": 2, "GROW_STDP": True},
    {"GROW_RETINA": True},
    {"GROW_SOCIAL": True},
    {"GROW_SOCIAL": True, "GROW_RETINA": True},
    {"PREDATORS": 2},
    {"ALLOW_CARRY": True},
    {"GROW_COST_SYNAPSE": 0.01, "GROW_COST_NEURON": 0.05, "GROW_COST_HORMONE": 0.02, "GROW_HORMONES": 2},
    {"GROW_SOCIAL": True, "GROW_RETINA": True, "GROW_IMITATION": True},
    ALL_FLAGS,
]


@pytest.mark.parametrize("extra", COMBOS)
def test_list_level_brain_matches_dense_level_brain_per_flag(extra) -> None:
    """List (slots=64; probed max active connections 27) and dense level brains agree exactly on levels."""
    _check_list_vs_dense(extra, slots=64)


def test_list_level_brain_all_flags_slots_512_and_unprepared() -> None:
    """The all-flags combo also matches at 512 slots, and with no `prepare` (the list is rebuilt per step)."""
    _check_list_vs_dense(ALL_FLAGS, slots=512)
    _check_list_vs_dense(ALL_FLAGS, slots=64, prepared=False)


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"GROW_HORMONES": 2, "GROW_HORMONES_PHASIC": True},
        {"GROW_SOCIAL": True, "GROW_RETINA": True},
        ALL_FLAGS,
    ],
)
def test_list_rigl_off_by_genes_matches_fixed_list_per_flag(extra) -> None:
    """With growth and pruning off by their genes, a lifetime-RigL list brain is the fixed-wiring list brain."""
    cfg_f, cfg_r = _cfg(slots=64, **extra), _cfg(slots=64, rigl=True, **extra)
    fixed, rigl = GrowingBrain(cfg_f), GrowingBrain(cfg_r)
    g = _dirty(_grown(GrowingBrain(_cfg(**extra))))
    g = {**g, "log_theta_grow": jnp.asarray(50.0, jnp.float32), "log_prune_thresh": jnp.asarray(-jnp.inf, jnp.float32)}
    on_fixed = np.asarray(fixed.synapse_list(g)["on"])
    actions_f, carries_f = _run(fixed, fixed.prepare(g), cfg_f, jax.random.PRNGKey(5))
    actions_r, carries_r = _run(rigl, g, cfg_r, jax.random.PRNGKey(5))
    for t, (cf, cr) in enumerate(zip(carries_f, carries_r, strict=True)):
        np.testing.assert_array_equal(np.asarray(cr["syn_level"]), np.asarray(cf["syn_level"]), err_msg=f"step {t}")
        np.testing.assert_array_equal(np.asarray(cr["syn_on"]), on_fixed, err_msg=f"step {t}")
        np.testing.assert_array_equal(np.asarray(cr["state"]), np.asarray(cf["state"]), err_msg=f"step {t}")
    _assert_actions_match(actions_f, actions_r)


def test_list_rounding_is_deterministic_for_a_seed() -> None:
    """Same seed and parameters give identical arrays (fixed list and growing list); a new seed redraws."""
    cfg_fixed = _cfg(slots=64, **ALL_FLAGS)
    fixed = GrowingBrain(cfg_fixed)
    g_fixed = fixed.prepare(_dirty(_grown(GrowingBrain(_cfg(**ALL_FLAGS)))))
    _, run1 = _run(fixed, g_fixed, cfg_fixed, jax.random.PRNGKey(5))
    _, run2 = _run(fixed, g_fixed, cfg_fixed, jax.random.PRNGKey(5))
    _, run3 = _run(fixed, g_fixed, cfg_fixed, jax.random.PRNGKey(6))
    for a, b in zip(run1, run2, strict=True):
        np.testing.assert_array_equal(np.asarray(a["syn_level"]), np.asarray(b["syn_level"]))
        np.testing.assert_array_equal(np.asarray(a["syn_e"]), np.asarray(b["syn_e"]))
        np.testing.assert_array_equal(np.asarray(a["state"]), np.asarray(b["state"]))
    # Non-jit smoke: the plain path agrees with the jitted one to float tolerance over a few steps
    # (bit equality is not required; reassociation differs). Run on a minimal form (no flags,
    # slots=64) instead of the all-flags form above: the first eager `apply` call in a process
    # pays a multi-second warmup that grows with the graph (probed fresh process: 4.5 s minimal
    # vs 6.7 s all-flags), and this check only compares plain vs jitted execution of one form.
    # The minimal form is the slots=64 no-flags combo already compiled by the per-flag tests.
    cfg_smoke = _cfg(slots=64)
    smoke = GrowingBrain(cfg_smoke)
    g_smoke = smoke.prepare(_dirty(_grown(GrowingBrain(_cfg()))))
    _, smoke_jit = _run(smoke, g_smoke, cfg_smoke, jax.random.PRNGKey(5), steps=3)
    _, plain = _run(smoke, g_smoke, cfg_smoke, jax.random.PRNGKey(5), steps=3, fast=False)
    for a, b in zip(plain, smoke_jit, strict=True):
        np.testing.assert_allclose(np.asarray(a["state"]), np.asarray(b["state"]), atol=1e-5)
        np.testing.assert_allclose(np.asarray(a["syn_e"]), np.asarray(b["syn_e"]), atol=1e-5)
    assert any(
        not np.array_equal(np.asarray(a["syn_level"]), np.asarray(b["syn_level"]))
        for a, b in zip(run1, run3, strict=True)
    )

    cfg_rigl = _cfg(slots=64, rigl=True, **ALL_FLAGS)
    rigl = GrowingBrain(cfg_rigl)
    g_rigl = _dirty(_grown(GrowingBrain(_cfg(**ALL_FLAGS))))
    g_rigl = {
        **g_rigl,
        "log_theta_grow": jnp.asarray(-12.0, jnp.float32),
        "log_prune_thresh": jnp.asarray(-jnp.inf, jnp.float32),
    }
    on0 = int(rigl.synapse_list(g_rigl)["on"].sum())
    _, grown1 = _run(rigl, g_rigl, cfg_rigl, jax.random.PRNGKey(5))
    _, grown2 = _run(rigl, g_rigl, cfg_rigl, jax.random.PRNGKey(5))
    assert int(np.asarray(grown1[-1]["syn_on"]).sum()) > on0  # lifetime growth actually added synapses
    for a, b in zip(grown1, grown2, strict=True):
        np.testing.assert_array_equal(np.asarray(a["syn_src"]), np.asarray(b["syn_src"]))
        np.testing.assert_array_equal(np.asarray(a["syn_dst"]), np.asarray(b["syn_dst"]))
        np.testing.assert_array_equal(np.asarray(a["syn_on"]), np.asarray(b["syn_on"]))
        np.testing.assert_array_equal(np.asarray(a["syn_level"]), np.asarray(b["syn_level"]))


def test_list_contract_guards_truncation_and_incompatible_flags() -> None:
    """Past the slot count the list keeps the first slots in slot order; predictive brains reject levels."""
    brain = GrowingBrain(_cfg(slots=10))
    g = _grown(GrowingBrain(_cfg()))
    n_conns = int((np.asarray(g["conn_mask"]) > 0.5).sum())
    assert n_conns > 10
    syn = brain.synapse_list(g)
    flat = np.flatnonzero(np.asarray(g["conn_mask"]).reshape(-1) > 0.5)[:10]
    assert int(syn["on"].sum()) == 10
    np.testing.assert_array_equal(np.asarray(syn["dst"]) * brain.n_nodes + np.asarray(syn["src"]), flat)
    with pytest.raises(ValueError, match="GROW_PREDICTIVE"):
        GrowingBrain(_cfg(GROW_PREDICTIVE=True))


def _hand_wired_eater(brain):
    """A genome that eats: each food-grid cell wired to the x/y move outputs by its offset, and the
    center food cell wired to the eat output, all at a large starting weight. Learning off.

    Built on `_grown` (seeded NumPy) instead of `brain.init`: the wiring below overwrites
    `conn_mask` and `w0` outright, and with learning off the remaining parameters cannot move
    the outputs (probed: arena food, steps alive, and final energy bit-identical). Skipping
    `init` also skips its multi-second first-call cost.
    """
    g0 = _grown(brain)
    cm = jnp.zeros_like(g0["conn_mask"])
    w0 = jnp.zeros_like(g0["w0"])
    h = brain.h_max
    r = int(brain.config["TERRAIN_VIEW_RANGE"])
    side = 2 * r + 1
    x_row = h + brain.out_logits.index(0)
    y_row = h + brain.out_logits.index(1)
    eat_row = h + brain.out_logits.index(3)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            idx = (r + dy) * side + (r + dx)
            if dx != 0:
                cm = cm.at[x_row, idx].set(1.0)
                w0 = w0.at[x_row, idx].set(dx * 8.0)
            if dy != 0:
                cm = cm.at[y_row, idx].set(1.0)
                w0 = w0.at[y_row, idx].set(dy * 8.0)
            if dy == 0 and dx == 0:
                cm = cm.at[eat_row, idx].set(1.0)
                w0 = w0.at[eat_row, idx].set(8.0)
    g = {**g0, "conn_mask": cm, "w0": w0, "log_noise": jnp.full_like(g0["log_noise"], -jnp.inf)}
    return learning_off(g)


def test_list_level_arena_matches_dense_level_on_patch_v3() -> None:
    """End to end on patch-v3 (fast arena step), the list level brain scores exactly as the dense one.

    The genome is hand-wired to eat, so the comparison is not vacuous: it must eat on both forms.
    (Float-path patch-v3 default-off parity lives in `test_growing.py`, so it is not repeated here.)
    """
    from evolutionary_neural_networks.bench.arena import Arena, ArenaResult

    # View range 3 here, not the _cfg default 2: patch-v3 starts the agent within 1..3 cells of food
    # (START_NEAR_FOOD=3), so at range 2 seed 0 starts out of view and never eats (probed: food 0).
    # Hidden size 0 here, not 6: the hand-wired eater wires inputs straight to outputs, so hidden
    # neurons cannot affect its actions; food, steps alive, and final energy are bit-identical at
    # 0, 4, and 6 (probed: food 5.73 and 18.16 on seeds 0 and 1 in both forms), and the world-step
    # compile shrinks a little at each step down. Arena asserts no last_cost, so the hidden size
    # only needs this equality, which the checks below enforce.
    hand = _hand_wired_eater(GrowingBrain(_cfg(TERRAIN_VIEW_RANGE=3, GROW_HIDDEN_MAX=0)))
    results = []
    for cfg in (
        _cfg(TERRAIN_VIEW_RANGE=3, GROW_HIDDEN_MAX=0),
        _cfg(TERRAIN_VIEW_RANGE=3, GROW_HIDDEN_MAX=0, slots=256),
    ):
        arena = Arena(
            cfg, ("growing",), steps=12, benchmark="patch-v3"
        )  # 12 steps: the hand-wired eater eats on both seeds within this (food 5.7 and 18.2, probed)
        # Zero-valued template params from `eval_shape` instead of `arena.template`: the growing
        # params are overridden by `hand` below and every genome here has type "growing", so the
        # reference brains' params are never read (probed: food, steps alive, and final energy
        # bit-identical). This skips the multi-second first `net.init` call `template` pays.
        key = jax.random.PRNGKey(7)
        abstract = jax.eval_shape(
            arena.net.init,
            key,
            arena.net.initialize_carry(key, (arena.config["HSIZE"],)),
            AgentObservation.dummy_obs(arena.config),
        )
        template = {"params": jax.tree_util.tree_map(lambda x: jnp.zeros(x.shape, x.dtype), abstract["params"])}
        genome = arena.genome("growing", template, {"growing": hand})
        # One seed per run at batch=1: the batch=2 compile costs about 3 s more, and the
        # concatenated per-seed results are bit-identical to the batch=2 run (probed).
        per_seed = [arena.run([genome], seeds=[seed], batch=1) for seed in (0, 1)]
        results.append(
            ArenaResult(
                *[
                    np.concatenate([getattr(per_seed[0], f), getattr(per_seed[1], f)])
                    for f in ("food", "steps_alive", "food_first_half", "food_second_half", "final_energy")
                ]
            )
        )
    assert float(results[0].food.sum()) > 0.0 and float(results[1].food.sum()) > 0.0
    np.testing.assert_array_equal(results[0].food, results[1].food)
    np.testing.assert_array_equal(results[0].steps_alive, results[1].steps_alive)
    np.testing.assert_array_equal(results[0].final_energy, results[1].final_energy)
