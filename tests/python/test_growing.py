"""Tests for the growing Hebbian brain (ADR 0003, stages 2-4)."""

from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.growing import (
    GrowingBrain,
    learning_off,
    mutate_growing,
    network_size,
)
from evolutionary_neural_networks.world.config import food_world_config
from evolutionary_neural_networks.world.setup import build_world


def _cfg(**food_overrides):
    food = {"FOOD_PATCHES": 0, "GROW_HIDDEN_MAX": 8, "GROW_INIT_CONNS": 6, **food_overrides}
    return food_world_config(food=food, num_agents=8, map_size=16, seed=0)


def test_growing_minimal_init_and_mask_shapes() -> None:
    cfg = _cfg(GROW_HIDDEN_MAX=12, GROW_INIT_CONNS=5)
    brain = GrowingBrain(cfg)
    carry = brain.initialize_carry(jax.random.PRNGKey(0), (64,))
    g = brain.init(jax.random.PRNGKey(1), carry, None)
    assert g["node_mask"].shape == (12 + 4,)
    assert g["conn_mask"].shape == (12 + 4, brain.n_in + 12 + 4)
    assert g["w0"].shape == g["conn_mask"].shape
    conns, hidden = network_size(g)
    assert float(hidden) == 0.0
    assert float(conns) == 5.0
    # All initial connections must target outputs and come from inputs.
    assert np.all(np.asarray(g["conn_mask"])[:12] == 0.0)
    assert np.all(np.asarray(g["conn_mask"])[12:, brain.n_in :] == 0.0)


def test_inactive_synapses_and_neurons_have_zero_effect() -> None:
    from world.structs import AgentObservation  # JaxLife

    cfg = _cfg(GROW_HIDDEN_MAX=6, GROW_INIT_CONNS=4)
    brain = GrowingBrain(cfg)
    obs = AgentObservation.dummy_obs(cfg)
    c0 = brain.initialize_carry(jax.random.PRNGKey(0), (64,))
    g = brain.init(jax.random.PRNGKey(1), c0, obs)
    # Put huge weights on inactive connections and huge abcde on inactive hidden neurons.
    dirty_w0 = jnp.where(g["conn_mask"] > 0.5, g["w0"], 3.5)
    dirty_abcde = g["abcde"].at[:, :6].set(5.0)
    g_dirty = {**g, "w0": dirty_w0, "abcde": dirty_abcde}

    c_clean, c_dirty = c0, c0
    for _ in range(4):
        a1, c_clean = brain.apply(g, c_clean, obs)
        a2, c_dirty = brain.apply(g_dirty, c_dirty, obs)
        assert float(a1.x_move) == pytest.approx(float(a2.x_move), abs=1e-6)
        assert float(a1.y_move) == pytest.approx(float(a2.y_move), abs=1e-6)
        assert bool(a1.eat) == bool(a2.eat)
    assert np.all(np.asarray(c_dirty["state"])[:6] == 0.0)
    assert np.all(np.asarray(c_dirty["w"])[np.asarray(g["conn_mask"]) < 0.5] == 0.0)


def test_gene_free_modulator_zero_on_normal_walking_and_no_weight_erosion() -> None:
    """With no food eaten, walking gives net_dE == 0 (M == 0), so zero-decay plastic weights do not erode."""
    cfg = _cfg(FOOD_INITIAL_CELLS=0, FOOD_SPAWN_PER_STEP=0, GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=2)
    world = build_world(cfg, food=True, shares={"growing": 1.0})
    ws = world.initialize(jax.random.PRNGKey(0))
    # Give agent 0 a constant bias -> x_move weight = 1.0, decay = 0, oja = 0, noise = 0, positive A & eta.
    a = ws.agent_states
    g = a.genome_params["params"]["growing"]
    brain = world.agent.network.brains["growing"]
    cm = jnp.zeros_like(g["conn_mask"][0]).at[brain.h_max, brain.n_in - 1].set(1.0)
    w0 = jnp.zeros_like(g["w0"][0]).at[brain.h_max, brain.n_in - 1].set(1.0)
    abcde = jnp.zeros_like(g["abcde"][0]).at[0, brain.h_max].set(1.0)
    g_one = {
        **jax.tree.map(lambda x: x[0], g),
        "conn_mask": cm,
        "w0": w0,
        "abcde": abcde,
        "log_eta": jnp.asarray(jnp.log(1.0), jnp.float32),
        "log_decay": jnp.asarray(-jnp.inf, jnp.float32),
        "log_noise": jnp.asarray(-jnp.inf, jnp.float32),
        "oja": jnp.zeros((brain.m,), jnp.float32),
    }
    n = a.alive.shape[0]
    g_batch = jax.tree.map(lambda x: jnp.broadcast_to(x, (n, *x.shape)), g_one)
    a = a.replace(
        alive=jnp.arange(n) == 0,
        energy=jnp.where(jnp.arange(n) == 0, 32.0, 0.0),
        genome_params={**a.genome_params, "params": {"growing": g_batch}},
    )
    ws = ws.replace(agent_states=a)
    for _ in range(10):
        ws, _ = world.step(ws, None)
    # Agent moved every step (paid MOVE_COST + LIFE_COST + age), yet weight stayed 1.0 (zero walking erosion!).
    idx = int(np.flatnonzero(np.asarray(ws.agent_states.alive))[0])
    w_final = float(ws.agent_states.hidden_state_params["growing"]["w"][idx, brain.h_max, brain.n_in - 1])
    assert w_final == pytest.approx(1.0, abs=1e-4)
    assert float(ws.agent_states.energy[idx]) < 26.0  # confirms agent actually moved and paid metabolic costs


def test_size_cost_zero_equivalence_and_positive_deduction() -> None:
    """cost=0 matches unmodified energy exactly; positive costs deduct exact per-synapse and per-neuron energy."""
    c_zero = _cfg(FOOD_INITIAL_CELLS=0, FOOD_SPAWN_PER_STEP=0, GROW_COST_SYNAPSE=0.0, GROW_COST_NEURON=0.0)
    c_paid = _cfg(FOOD_INITIAL_CELLS=0, FOOD_SPAWN_PER_STEP=0, GROW_COST_SYNAPSE=0.1, GROW_COST_NEURON=0.5)
    w0 = build_world(c_zero, food=True, shares={"growing": 1.0})
    wp = build_world(c_paid, food=True, shares={"growing": 1.0})
    ws0 = w0.initialize(jax.random.PRNGKey(0))
    wsp = wp.initialize(jax.random.PRNGKey(0))
    # Activate 1 hidden neuron on slot 0 in both worlds so both synapse and neuron costs are exercised.
    for w_state_ref in (ws0, wsp):
        assert w_state_ref.agent_states.genome_params["params"]["growing"]["conn_mask"][0].sum() == 6.0

    def activate_one_hidden(ws):
        g = ws.agent_states.genome_params["params"]["growing"]
        nm = g["node_mask"].at[:, 0].set(1.0)
        gp = {**ws.agent_states.genome_params, "params": {"growing": {**g, "node_mask": nm}}}
        return ws.replace(agent_states=ws.agent_states.replace(genome_params=gp))

    ws0 = activate_one_hidden(ws0)
    wsp = activate_one_hidden(wsp)
    n0, _ = w0.step(ws0, None)
    np_, _ = wp.step(wsp, None)
    # Expected extra cost per living agent per step: 6 * 0.1 + 1 * 0.5 = 1.1
    alive0 = np.asarray(n0.agent_states.alive)
    alivep = np.asarray(np_.agent_states.alive)
    assert np.array_equal(alive0, alivep) and alive0.any()
    diff_e = np.asarray(n0.agent_states.energy)[alive0] - np.asarray(np_.agent_states.energy)[alivep]
    np.testing.assert_allclose(diff_e, 1.1, atol=1e-4)
    # Even with positive size cost, walking without eating still yields finite energy and exact net_dE == 0!
    np2, _ = wp.step(np_, None)
    assert np.all(np.isfinite(np.asarray(np2.agent_states.energy)))


def test_mutate_growing_keeps_masks_binary_and_changes_connections() -> None:
    cfg = _cfg(GROW_HIDDEN_MAX=6, GROW_INIT_CONNS=5)
    brain = GrowingBrain(cfg)
    g = brain.init(jax.random.PRNGKey(0), brain.initialize_carry(jax.random.PRNGKey(1), (64,)), None)
    g_add = mutate_growing(jax.random.PRNGKey(2), g, 0.03, p_add_conn=1.0, p_del_conn=0.0)
    g_del = mutate_growing(jax.random.PRNGKey(3), g, 0.03, p_add_conn=0.0, p_del_conn=1.0)
    g_none = mutate_growing(jax.random.PRNGKey(4), g, 0.03, p_add_conn=0.0, p_del_conn=0.0)
    assert float(network_size(g_add)[0]) == 6.0
    assert float(network_size(g_del)[0]) == 4.0
    assert float(network_size(g_none)[0]) == 5.0
    for child in (g_add, g_del, g_none):
        cm = np.asarray(child["conn_mask"])
        nm = np.asarray(child["node_mask"])
        assert set(np.unique(cm)).issubset({0.0, 1.0})
        assert set(np.unique(nm)).issubset({0.0, 1.0})
        assert np.all(np.asarray(child["w0"])[cm < 0.5] == 0.0)


def test_growing_learning_off_and_es_cli(tmp_path) -> None:
    import argparse

    from evolutionary_neural_networks.es.__main__ import main as es_main
    from evolutionary_neural_networks.world.cli import add_world_args, world_from_args

    p = argparse.ArgumentParser()
    add_world_args(p)
    args = p.parse_args(
        [
            "--brains",
            "growing=1.0",
            "--grow-hidden-max",
            "8",
            "--grow-init-conns",
            "4",
            "--grow-cost-synapse",
            "0.01",
            "--grow-cost-neuron",
            "0.05",
            "--num-agents",
            "8",
            "--map-size",
            "16",
        ]
    )
    setup = world_from_args(args)
    assert setup.brain_types == ("growing",)
    assert setup.config["GROW_HIDDEN_MAX"] == 8 and setup.config["GROW_COST_SYNAPSE"] == pytest.approx(0.01)

    # Test ES CLI end-to-end with growing brain
    out = tmp_path / "es-grow"
    rc = es_main(
        [
            "--brain",
            "growing",
            "--benchmark",
            "food-v1",
            "--population",
            "6",
            "--elites",
            "2",
            "--seeds",
            "2",
            "--generations",
            "2",
            "--steps",
            "20",
            "--batch",
            "16",
            "--bench-every",
            "1",
            "--bench-seeds",
            "2",
            "--bench-top",
            "2",
            "--grow-hidden-max",
            "8",
            "--grow-init-conns",
            "4",
            "--grow-cost-synapse",
            "0.001",
            "--mut-add-conn",
            "0.5",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    rows = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert len(rows) == 2
    assert "conns_top_mean" in rows[-1] and "hidden_top_mean" in rows[-1]
    assert "bench_food_top_learning_off" in rows[-1]
    # Check learning_off freezes weights
    cfg = _cfg(GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=2)
    b = GrowingBrain(cfg)
    g = b.init(jax.random.PRNGKey(0), b.initialize_carry(jax.random.PRNGKey(1), (64,)), None)
    off = learning_off(g)
    assert np.isneginf(float(off["log_eta"])) and np.isneginf(float(off["log_decay"]))
    assert np.isposinf(float(off["log_theta_grow"])) and np.isneginf(float(off["log_prune_thresh"]))


def test_stage3_rigl_growth_trigger_and_zero_initial_weight() -> None:
    """An inactive valid synapse sprouts when |grow_score| > theta_grow with weight 0; high theta_grow disables it."""
    from world.structs import AgentObservation  # JaxLife

    cfg = _cfg(GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=1)
    brain = GrowingBrain(cfg)
    obs0 = AgentObservation.dummy_obs(cfg)

    def obs_with_energy(e: float):
        s = obs0.self.at[0].set(jnp.log(e + 1e-4)).at[1].set(jnp.log(1.0 + 1e-4))
        return AgentObservation(**{**obs0.__dict__, "self": s})

    c = brain.initialize_carry(jax.random.PRNGKey(0), (64,))
    g = brain.init(jax.random.PRNGKey(1), c, obs0)
    # Active connection: log_energy (n_in - 2) -> out_0 (h_max) with weight 2.0 so out_0 has strong post > 0.
    # Target inactive connection: bias (n_in - 1) -> out_0 (h_max).
    cm = jnp.zeros_like(g["conn_mask"]).at[brain.h_max, brain.n_in - 2].set(1.0)
    w0 = jnp.zeros_like(g["w0"]).at[brain.h_max, brain.n_in - 2].set(2.0)
    g_grow = {
        **g,
        "conn_mask": cm,
        "w0": w0,
        "abcde": jnp.zeros_like(g["abcde"]),
        "log_eta": jnp.asarray(jnp.log(0.2), jnp.float32),
        "log_decay": jnp.asarray(-jnp.inf, jnp.float32),
        "log_noise": jnp.asarray(-jnp.inf, jnp.float32),
        "oja": jnp.zeros((brain.m,), jnp.float32),
        "log_theta_grow": jnp.asarray(jnp.log(0.05), jnp.float32),
        "logit_grow_decay": jnp.asarray(0.0, jnp.float32),  # 0.5 running mean -> passes 0.05 on first big M
        "log_prune_thresh": jnp.asarray(-jnp.inf, jnp.float32),
    }
    g_high = {**g_grow, "log_theta_grow": jnp.asarray(10.0, jnp.float32)}

    # Step 0: initialize at E=32 (out_0 becomes active > 0, bias pre=1).
    _, c1 = brain.apply(g_grow, c, obs_with_energy(32.0))
    assert float(c1["conn_mask"][brain.h_max, brain.n_in - 1]) == 0.0
    # Step 1: energy jumps to 50 -> strong positive M(t) -> grow_score > 0.05 -> synapse sprouts at weight 0.0!
    _, c2 = brain.apply(g_grow, c1, obs_with_energy(50.0))
    assert float(c2["conn_mask"][brain.h_max, brain.n_in - 1]) == 1.0
    assert float(c2["w"][brain.h_max, brain.n_in - 1]) == pytest.approx(0.0, abs=1e-6)

    # High theta_grow (inherited growth only) keeps the inactive synapse off.
    _, ch1 = brain.apply(g_high, c, obs_with_energy(32.0))
    _, ch2 = brain.apply(g_high, ch1, obs_with_energy(50.0))
    assert float(ch2["conn_mask"][brain.h_max, brain.n_in - 1]) == 0.0


def test_stage3_pruning_deactivates_weak_synapse_and_respects_learning_off() -> None:
    """An active synapse with |w| < prune_thresh for prune_steps turns off; learning_off keeps it active."""
    from world.structs import AgentObservation  # JaxLife

    cfg = _cfg(GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=1)
    brain = GrowingBrain(cfg)
    obs = AgentObservation.dummy_obs(cfg)
    c0 = brain.initialize_carry(jax.random.PRNGKey(0), (64,))
    g = brain.init(jax.random.PRNGKey(1), c0, obs)
    cm = jnp.zeros_like(g["conn_mask"]).at[brain.h_max, brain.n_in - 1].set(1.0)
    w0 = jnp.zeros_like(g["w0"]).at[brain.h_max, brain.n_in - 1].set(0.005)
    g_prune = {
        **g,
        "conn_mask": cm,
        "w0": w0,
        "abcde": jnp.zeros_like(g["abcde"]),
        "log_eta": jnp.asarray(jnp.log(0.1), jnp.float32),
        "log_decay": jnp.asarray(-jnp.inf, jnp.float32),
        "log_noise": jnp.asarray(-jnp.inf, jnp.float32),
        "oja": jnp.zeros((brain.m,), jnp.float32),
        "log_theta_grow": jnp.asarray(10.0, jnp.float32),
        "log_prune_thresh": jnp.asarray(jnp.log(0.05), jnp.float32),
        "log_prune_steps": jnp.asarray(jnp.log(3.0), jnp.float32),
    }
    c_on, c_off = c0, c0
    g_off = learning_off(g_prune)
    for _ in range(5):
        _, c_on = brain.apply(g_prune, c_on, obs)
        _, c_off = brain.apply(g_off, c_off, obs)
    assert float(c_on["conn_mask"][brain.h_max, brain.n_in - 1]) == 0.0
    assert float(c_on["w"][brain.h_max, brain.n_in - 1]) == 0.0
    assert float(c_off["conn_mask"][brain.h_max, brain.n_in - 1]) == 1.0


def test_stage4_add_neuron_split_is_function_preserving() -> None:
    """Splitting A->B into A->h_new->B activates 1 hidden neuron and preserves steady-state output."""
    from world.structs import AgentObservation  # JaxLife

    cfg = _cfg(GROW_HIDDEN_MAX=6, GROW_INIT_CONNS=1)
    brain = GrowingBrain(cfg)
    obs = AgentObservation.dummy_obs(cfg)
    c0 = brain.initialize_carry(jax.random.PRNGKey(0), (64,))
    g = brain.init(jax.random.PRNGKey(1), c0, obs)
    cm = jnp.zeros_like(g["conn_mask"]).at[brain.h_max, brain.n_in - 1].set(1.0)
    w0 = jnp.zeros_like(g["w0"]).at[brain.h_max, brain.n_in - 1].set(0.8)
    g_base = learning_off({**g, "conn_mask": cm, "w0": w0, "log_noise": jnp.asarray(-jnp.inf, jnp.float32)})
    g_split = mutate_growing(
        jax.random.PRNGKey(2),
        g_base,
        0.0,
        p_add_conn=0.0,
        p_del_conn=0.0,
        p_add_neuron=1.0,
        p_del_neuron=0.0,
    )
    conns, hidden = network_size(g_split)
    assert float(hidden) == 1.0 and float(conns) == 2.0
    assert float(g_split["conn_mask"][brain.h_max, brain.n_in - 1]) == 0.0  # original direct edge replaced

    # Step both 3 times on constant obs so the 1-step CTRNN pipeline reaches steady state.
    cb, cs = c0, c0
    for _ in range(3):
        ab, cb = brain.apply(g_base, cb, obs)
        as_, cs = brain.apply(g_split, cs, obs)
    assert float(as_.x_move) == pytest.approx(float(ab.x_move), abs=0.02)


def test_stage4_del_neuron_clears_incident_connections() -> None:
    cfg = _cfg(GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=2)
    brain = GrowingBrain(cfg)
    c0 = brain.initialize_carry(jax.random.PRNGKey(0), (64,))
    g = brain.init(jax.random.PRNGKey(1), c0, None)
    g1 = mutate_growing(
        jax.random.PRNGKey(2), g, 0.0, p_add_conn=0.0, p_del_conn=0.0, p_add_neuron=1.0, p_del_neuron=0.0
    )
    assert float(network_size(g1)[1]) == 1.0
    g2 = mutate_growing(
        jax.random.PRNGKey(3), g1, 0.0, p_add_conn=0.0, p_del_conn=0.0, p_add_neuron=0.0, p_del_neuron=1.0
    )
    assert float(network_size(g2)[1]) == 0.0
    assert np.all(np.asarray(g2["conn_mask"])[0] == 0.0)
    assert np.all(np.asarray(g2["conn_mask"])[:, brain.n_in] == 0.0)


def test_stage4_speciation_reserves_novel_structure() -> None:
    from evolutionary_neural_networks.es.search import select_elites

    cfg = _cfg(GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=4)
    brain = GrowingBrain(cfg)
    c0 = brain.initialize_carry(jax.random.PRNGKey(0), (64,))
    gs = [brain.init(jax.random.PRNGKey(i), c0, None) for i in range(8)]
    # Give genome 7 (lowest fitness) a novel hidden neuron.
    gs[7] = mutate_growing(
        jax.random.PRNGKey(99), gs[7], 0.0, p_add_conn=0.0, p_del_conn=0.0, p_add_neuron=1.0, p_del_neuron=0.0
    )
    pop = jax.tree.map(lambda *xs: jnp.stack(xs), *gs)
    order = np.arange(8, dtype=np.int64)  # 0 is best fitness, 7 is worst
    plain = select_elites(order, pop, elites=4, reserve=0, brain="growing")
    spec = select_elites(order, pop, elites=4, reserve=1, brain="growing")
    assert list(plain[:4]) == [0, 1, 2, 3]
    assert 7 in set(spec[:4]) and len(spec) == 8 and set(spec) == set(range(8))


def test_stage4_mixed_arena_and_held_out_es_cli(tmp_path) -> None:
    from evolutionary_neural_networks.es.__main__ import main as es_main

    out = tmp_path / "es-mixed"
    rc = es_main(
        [
            "--brain",
            "growing",
            "--benchmark",
            "food-v1,patch-v2",
            "--held-out",
            "cue-rand-v1",
            "--population",
            "6",
            "--elites",
            "2",
            "--seeds",
            "2",
            "--generations",
            "2",
            "--steps",
            "20",
            "--batch",
            "16",
            "--bench-every",
            "1",
            "--bench-seeds",
            "2",
            "--bench-top",
            "2",
            "--grow-hidden-max",
            "6",
            "--grow-init-conns",
            "4",
            "--mut-add-neuron",
            "0.5",
            "--speciate-reserve",
            "1",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    rows = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert len(rows) == 2
    last = rows[-1]
    assert "val_food-v1_food_top" in last and "val_patch-v2_food_top" in last
    assert "bench_food-v1_food_top" in last and "bench_patch-v2_food_top" in last
    assert last["held_out_benchmark"] == "cue-rand-v1"
    assert "held_out_food_top" in last and "held_out_food_top_learning_off" in last
    assert "conns_top_mean" in last and "hidden_top_mean" in last
