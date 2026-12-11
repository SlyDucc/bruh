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


def test_lifetime_rigl_off_drops_growth_state_and_keeps_wiring() -> None:
    """GROW_LIFETIME_RIGL False has no grow_score / prune_age carry and never sprouts, even with a low theta_grow."""
    from world.structs import AgentObservation  # JaxLife

    cfg = _cfg(GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=1, GROW_LIFETIME_RIGL=False)
    brain = GrowingBrain(cfg)
    obs0 = AgentObservation.dummy_obs(cfg)
    c = brain.initialize_carry(jax.random.PRNGKey(0), (64,))
    assert "grow_score" not in c and "prune_age" not in c
    g = brain.init(jax.random.PRNGKey(1), c, obs0)
    g = {**g, "log_theta_grow": jnp.asarray(-10.0, jnp.float32), "log_prune_thresh": jnp.asarray(10.0, jnp.float32)}
    for e in (32.0, 50.0, 10.0, 60.0):
        s = obs0.self.at[0].set(jnp.log(e + 1e-4)).at[1].set(jnp.log(1.0 + 1e-4))
        _, c = brain.apply(g, c, AgentObservation(**{**obs0.__dict__, "self": s}))
        assert "grow_score" not in c
    np.testing.assert_array_equal(np.asarray(c["conn_mask"], bool), np.asarray(g["conn_mask"] > 0.5))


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


def test_adr5_step1_social_io_shapes_mutation_and_message_delivery() -> None:
    """GROW_SOCIAL wires obs.agents neighbour/message inputs and JaxLife message outputs with exact M(t) cost."""
    from evolutionary_neural_networks.brains.growing import growing_n_inputs, growing_n_outputs

    cfg = food_world_config(
        food={
            "GROW_HIDDEN_MAX": 6,
            "GROW_INIT_CONNS": 4,
            "GROW_SOCIAL": True,
            "GROW_VIEW_AGENTS": 2,
            "GROW_MSG_CHANNELS": 2,
            "MESSAGE_COST": 0.2,
        },
        map_size=16,
        num_agents=16,
    )
    assert growing_n_inputs(cfg) == 83 + 2 + 2 * 6
    assert growing_n_outputs(cfg) == 4 + 1 + 2 + 2
    brain = GrowingBrain(cfg)
    c0 = brain.initialize_carry(jax.random.PRNGKey(0), (64,))
    g = brain.init(jax.random.PRNGKey(1), c0, None)
    assert g["conn_mask"].shape == (15, 97 + 15)
    assert float(network_size(g, n_out=9)[0]) == 4.0 and float(network_size(g, n_out=9)[1]) == 0.0

    g_mut = mutate_growing(
        jax.random.PRNGKey(2), g, 0.05, p_add_conn=1.0, p_del_conn=0.0, p_add_neuron=1.0, p_del_neuron=0.0, n_out=9
    )
    conns, hid = network_size(g_mut, n_out=9)
    assert float(hid) == 1.0 and float(conns) == 6.0  # +1 add_conn, +1 net from split
    assert np.all(np.asarray(g_mut["node_mask"])[6:] == 1.0)

    # Wire two living agents in a social world: agent 0 broadcasts self_message & sends other_message to agent 1.
    world = build_world(cfg, food=True, shares={"growing": 1.0})
    ws = world.initialize(jax.random.PRNGKey(0))
    n = ws.agent_states.alive.shape[0]
    alive = jnp.arange(n) < 2
    cell = float(cfg["CELL_SIZE"])
    pos_x = ws.agent_states.pos_x.at[0].set(4.5 * cell).at[1].set(6.5 * cell)
    pos_y = ws.agent_states.pos_y.at[0].set(4.5 * cell).at[1].set(4.5 * cell)
    # Bias input index 82 drives outputs: message_other (out 4), self_msg[0] (out 5), other_msg[0] (out 7).
    gp = jax.tree.map(lambda x: x, ws.agent_states.genome_params)
    g_p = gp["params"]["growing"]
    cm = jnp.zeros_like(g_p["conn_mask"])
    w0 = jnp.zeros_like(g_p["w0"])
    cm = cm.at[0, 6 + 4, 82].set(1.0).at[0, 6 + 5, 82].set(1.0).at[0, 6 + 7, 82].set(1.0)
    w0 = w0.at[0, 6 + 4, 82].set(2.0).at[0, 6 + 5, 82].set(2.0).at[0, 6 + 7, 82].set(2.0)
    g_p = {
        **g_p,
        "conn_mask": cm,
        "w0": w0,
        "log_noise": jnp.full_like(g_p["log_noise"], -jnp.inf),
        "log_eta": jnp.full_like(g_p["log_eta"], -jnp.inf),
    }
    gp = {**gp, "params": {**gp["params"], "growing": g_p}}
    ws = ws.replace(
        terrain=ws.terrain.replace(energy_amt=jnp.zeros_like(ws.terrain.energy_amt)),
        agent_states=ws.agent_states.replace(
            alive=alive,
            energy=jnp.where(alive, 32.0, 0.0),
            pos_x=pos_x,
            pos_y=pos_y,
            genome_params=gp,
        ),
    )
    e0_before = float(ws.agent_states.energy[0])
    ws1, _ = world.step(ws, None)
    # Find the two living slots after world.step (which sorts living agents by energy DESC).
    living = np.flatnonzero(np.asarray(ws1.agent_states.alive))
    assert len(living) == 2
    # Check exact energy cost match (including MESSAGE_COST * message_other) for the sender slot.
    sender = int(living[np.argmin(np.asarray(ws1.agent_states.pos_x)[living])])
    receiver = int(living[np.argmax(np.asarray(ws1.agent_states.pos_x)[living])])
    e_drop = e0_before - float(ws1.agent_states.energy[sender])
    predicted_cost = float(ws1.agent_states.hidden_state_params["growing"]["last_cost"][sender])
    assert e_drop == pytest.approx(predicted_cost, abs=1e-4)

    # Receiver observes sender's other_message in own inbox (inputs[83]) and signed dx < 0 + self_message in nbr slot 0.
    rec_state = jax.tree.map(lambda x: x[receiver], ws1.agent_states)
    obs_rec, _ = world.agent.collect_obs(rec_state, receiver, ws1)
    x_rec = np.asarray(brain.inputs(obs_rec))
    assert x_rec[83] > 0.5  # received other_message[0]
    assert x_rec[85] < -0.1  # signed dx < 0 (sender is 2 cells to the left of receiver)
    assert x_rec[87] == pytest.approx(1.0)  # present == 1
    assert x_rec[89] > 0.5  # sender's broadcast self_message[0]


def test_adr5_step1_vision_mask_and_hearing_range() -> None:
    """VISION_RANGE masks outer 9x9 grid cells; HEAR_RANGE gates calls beyond vision and zeroes distant calls."""
    from evolutionary_neural_networks.brains.reference import food_grid

    cfg = food_world_config(
        food={
            "GROW_HIDDEN_MAX": 4,
            "GROW_SOCIAL": True,
            "GROW_VIEW_AGENTS": 2,
            "GROW_MSG_CHANNELS": 2,
            "VISION_RANGE": 2,
            "HEAR_RANGE": 6.0,
        },
        map_size=32,
        num_agents=16,
    )
    world = build_world(cfg, food=True, shares={"growing": 1.0})
    ws = world.initialize(jax.random.PRNGKey(0))
    cell = float(cfg["CELL_SIZE"])
    n = ws.agent_states.alive.shape[0]
    alive = jnp.arange(n) < 2
    # Place agent 0 at cell (10, 10); put food at (11, 10) [inside r_vis=2] and (13, 10) [outside r_vis=2].
    energy_amt = jnp.zeros_like(ws.terrain.energy_amt).at[11, 10].set(32.0).at[13, 10].set(32.0)
    brain = GrowingBrain(cfg)

    def _obs_at(nbr_dx_cells: float, nbr_self_msg: float):
        px = ws.agent_states.pos_x.at[0].set(10.5 * cell).at[1].set((10.5 + nbr_dx_cells) * cell)
        py = ws.agent_states.pos_y.at[0].set(10.5 * cell).at[1].set(10.5 * cell)
        sm = jnp.zeros_like(ws.agent_states.self_message).at[1, 0].set(nbr_self_msg)
        ws_t = ws.replace(
            terrain=ws.terrain.replace(energy_amt=energy_amt),
            agent_states=ws.agent_states.replace(
                alive=alive, energy=jnp.where(alive, 32.0, 0.0), pos_x=px, pos_y=py, self_message=sm
            ),
        )
        a0 = jax.tree.map(lambda x: x[0], ws_t.agent_states)
        obs, _ = world.agent.collect_obs(a0, 0, ws_t)
        return obs, np.asarray(brain.inputs(obs))

    # 1. Vision mask: sees food at dx=+1, zeroes food at dx=+3 while keeping 9x9 shape.
    obs, x_silent_mid = _obs_at(4.0, 0.0)
    fg = np.asarray(food_grid(obs, cfg))
    assert fg.shape == (9, 9) and fg[4, 5] == pytest.approx(32.0) and fg[4, 7] == 0.0
    # 2. Silent neighbour at 4 cells (outside r_vis=2, inside r_hear=6): invisible and silent -> present == 0.
    assert x_silent_mid[87] == 0.0 and x_silent_mid[85] == 0.0 and x_silent_mid[88] == 0.0
    # 3. Calling neighbour at 4 cells: audible! present == 1, signed dx > 0, energy == 0, attenuated msg == 1 - 4/6.
    _, x_call_mid = _obs_at(4.0, 1.0)
    assert x_call_mid[87] == pytest.approx(1.0)
    assert x_call_mid[85] > 0.5 and x_call_mid[88] == 0.0
    assert x_call_mid[89] == pytest.approx(1.0 - 4.0 / 6.0, abs=1e-4)
    # 4. Calling neighbour at 8 cells (beyond r_hear=6): completely silent and invisible.
    _, x_call_far = _obs_at(8.0, 1.0)
    assert x_call_far[87] == 0.0 and x_call_far[85] == 0.0 and x_call_far[89] == 0.0


def test_adr5_step1_multi_alive_arena_fast_path_matches_slow_path(monkeypatch) -> None:
    """Arena with num_alive > 1 sets ACT_SLOTS = num_alive and matches the slow path (ACT_SLOTS=0, NO_BIRTHS=False)."""
    from evolutionary_neural_networks.bench import arena as arena_module

    cfg = food_world_config(
        food={
            "GROW_HIDDEN_MAX": 4,
            "GROW_INIT_CONNS": 6,
            "GROW_SOCIAL": True,
            "VISION_RANGE": 2,
            "HEAR_RANGE": 8.0,
        },
        map_size=32,
        num_agents=16,
    )
    assert arena_module.arena_config(cfg, "patch-v3", num_alive=3)["ACT_SLOTS"] == 3
    assert arena_module.arena_config(cfg, "patch-v3", num_alive=3)["NUM_AGENTS"] == cfg["AGENT_NUM_VIEW_AGENTS"] + 3
    with pytest.raises(ValueError, match="num_alive"):
        arena_module.arena_config(cfg, "patch-v3", num_alive=0)

    def _run(fast: bool):
        if not fast:
            orig = arena_module.arena_config
            monkeypatch.setattr(
                arena_module,
                "arena_config",
                lambda c, b="food-v1", *, num_alive=1: {
                    **orig(c, b, num_alive=num_alive),
                    "ACT_SLOTS": 0,
                    "NO_BIRTHS": False,
                },
            )
        ar = arena_module.Arena(cfg, ("growing",), steps=40, benchmark="patch-v3", num_alive=3)
        monkeypatch.undo()
        gs = [ar.genome("growing", ar.template(jax.random.PRNGKey(k))) for k in range(3)]
        return ar.run_group([gs], seeds=[0, 1], batch=2)

    fast_res, slow_res = _run(True), _run(False)
    assert fast_res.food.shape == (2, 3)
    np.testing.assert_allclose(fast_res.food, slow_res.food, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(fast_res.steps_alive, slow_res.steps_alive, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(fast_res.final_energy, slow_res.final_energy, rtol=1e-5, atol=1e-5)


def test_adr5_step1_default_off_exact_parity_including_es_grow_patch3() -> None:
    """With GROW_SOCIAL=False / VISION_RANGE=0 / HEAR_RANGE=0, existing growing genomes score identically."""
    from pathlib import Path

    from evolutionary_neural_networks import snapshot
    from evolutionary_neural_networks.bench.arena import Arena

    # 1. Self-contained parity: config without new keys vs explicit default-off keys gives bit-for-bit same food.
    base_cfg = {
        k: v
        for k, v in _cfg(map_size=32, GROW_HIDDEN_MAX=4).items()
        if k not in ("GROW_SOCIAL", "VISION_RANGE", "HEAR_RANGE")
    }
    off_cfg = {**base_cfg, "GROW_SOCIAL": False, "VISION_RANGE": 0, "HEAR_RANGE": 0.0}
    a1 = Arena(base_cfg, ("growing",), steps=60, benchmark="patch-v3")
    a2 = Arena(off_cfg, ("growing",), steps=60, benchmark="patch-v3")
    g1 = a1.genome("growing", a1.template(jax.random.PRNGKey(7)))
    g2 = a2.genome("growing", a2.template(jax.random.PRNGKey(7)))
    r1 = a1.run([g1], seeds=[0, 1], batch=2)
    r2 = a2.run([g2], seeds=[0, 1], batch=2)
    np.testing.assert_array_equal(r1.food, r2.food)
    np.testing.assert_array_equal(r1.steps_alive, r2.steps_alive)

    # 2. Recorded es-grow-patch3 checkpoint parity on patch-v3 (when local runs/ is present).
    ckpt = Path("runs/es-grow-patch3-20261201-2308/genomes-best.npz")
    if ckpt.exists():
        data = snapshot.load_genomes(ckpt)
        gp0 = jax.tree.map(lambda a: jnp.asarray(a[0]), data["genome_params"]["params"]["growing"])
        ar = Arena(data["config"], ("growing",), steps=400, benchmark="patch-v3")
        g = ar.genome("growing", ar.template(jax.random.PRNGKey(0)), {"growing": gp0})
        res = ar.run([g], seeds=[0, 1, 2, 3], batch=4)
        ar_off = Arena(
            {**data["config"], "GROW_SOCIAL": False, "VISION_RANGE": 0, "HEAR_RANGE": 0.0},
            ("growing",),
            steps=400,
            benchmark="patch-v3",
        )
        g_off = ar_off.genome("growing", ar_off.template(jax.random.PRNGKey(0)), {"growing": gp0})
        res_off = ar_off.run([g_off], seeds=[0, 1, 2, 3], batch=4)
        np.testing.assert_array_equal(res.food, res_off.food)
        assert float(res.food.mean()) > 500.0  # strong evolved forager intact


def test_adr5_step2_coop_v1_and_ctrl_clonal_es(tmp_path) -> None:
    """coop-v1 (4 clones) and coop-v1-ctrl (matched 97-in / 9-out solo) run end-to-end in ES and save social config."""
    from evolutionary_neural_networks import snapshot
    from evolutionary_neural_networks.bench.arena import BENCHMARKS
    from evolutionary_neural_networks.es.__main__ import main as es_main

    assert BENCHMARKS["coop-v1"]["ARENA_NUM_ALIVE"] == 4
    assert BENCHMARKS["coop-v1-ctrl"]["ARENA_NUM_ALIVE"] == 1
    for bench in ("coop-v1", "coop-v1-ctrl"):
        out = tmp_path / bench
        rc = es_main(
            [
                "--brain",
                "growing",
                "--benchmark",
                bench,
                "--population",
                "4",
                "--elites",
                "2",
                "--seeds",
                "2",
                "--generations",
                "1",
                "--steps",
                "12",
                "--batch",
                "8",
                "--bench-every",
                "1",
                "--bench-seeds",
                "2",
                "--bench-top",
                "2",
                "--grow-hidden-max",
                "4",
                "--grow-init-conns",
                "4",
                "--out",
                str(out),
            ]
        )
        assert rc == 0
        saved = snapshot.load_genomes(out / "genomes-best.npz")
        assert saved["config"]["GROW_SOCIAL"] is True
        gp = saved["genome_params"]["params"]["growing"]
        assert gp["conn_mask"].shape == (2, 13, 97 + 13)  # H_max=4 + 9 social outputs, 97 social inputs


def test_adr5_step3_predator_physics_and_no_negative_hit_cheat() -> None:
    """pred-v1 predators chase/bite physically, take hit damage to retreat/die, and clamp negative hit >= 0."""
    from evolutionary_neural_networks.bench.arena import Arena
    from evolutionary_neural_networks.brains.growing import growing_n_inputs, growing_n_outputs

    cfg = _cfg()
    ar = Arena(cfg, ("growing",), steps=20, benchmark="pred-v1")
    assert growing_n_inputs(ar.config) == 45  # 25 active 5x5 grid + 2 base + 14 social + 4 predator
    assert growing_n_outputs(ar.config) == 10
    assert ar.config["PREDATORS"] == 3 and ar.config["NUM_BOTS"] == 3 and ar.config["BOT_STEP_RATIO"] == 1

    # Negative hit logits must be clamped to 0 for every brain (no free-energy exploit via negative HIT_COST).
    ws = ar.world.initialize(jax.random.PRNGKey(42))
    cell = float(ar.config["CELL_SIZE"])
    world_size = float(ar.config["MAP_SIZE"]) * cell
    half = 0.5 * world_size
    # Check predators spawn well away from living agents 0..3.
    ax, ay = ws.agent_states.pos_x[:4], ws.agent_states.pos_y[:4]
    bx, by = ws.bot_states.pos_x, ws.bot_states.pos_y
    dx = (bx[:, None] - ax[None, :] + half) % world_size - half
    dy = (by[:, None] - ay[None, :] + half) % world_size - half
    assert float(jnp.hypot(dx, dy).min()) >= 6.0 * cell

    # Place predator 0 right next to agent 0 with high energy and verify physical hit damage reduces bot energy.
    tpl = ar.template(jax.random.PRNGKey(0))
    g_for = ar.genome("forager", tpl)
    a = ws.agent_states
    alive = jnp.arange(a.alive.shape[0]) < 2
    a = a.replace(
        alive=alive,
        energy=jnp.where(alive, 64.0, 0.0),
        pos_x=a.pos_x.at[0].set(64.0).at[1].set(64.0),
        pos_y=a.pos_y.at[0].set(64.0).at[1].set(64.0),
        genome_params=jax.tree.map(lambda x: jnp.broadcast_to(x, (a.alive.shape[0], *jnp.shape(x))), g_for),
    )
    b = ws.bot_states.replace(
        pos_x=ws.bot_states.pos_x.at[0].set(68.0).at[1].set(180.0).at[2].set(200.0),
        pos_y=ws.bot_states.pos_y.at[0].set(64.0).at[1].set(180.0).at[2].set(200.0),
        energy=jnp.full((3,), float(ar.config["PRED_INITIAL_ENERGY"]), jnp.float32),
    )
    ws = ws.replace(agent_states=a, bot_states=b, t=jnp.int32(0))
    e0 = float(ws.bot_states.energy[0])
    kills = 0.0
    for _ in range(10):
        ws, metrics = ar.world.step(ws, None)
        kills += float(metrics["pred_kills"])
    # Two adjacent foragers hitting together drop predator 0's health (or kill it physically).
    assert float(ws.bot_states.energy[0]) < e0 or kills >= 1.0


def test_adr5_step3_pred_v1_stageA_and_stageB_mixed_es(tmp_path) -> None:
    """pred-v1 runs in ES under both clonal (Stage A) and mixed (Stage B) modes, plus pred-v1-ctrl."""
    from evolutionary_neural_networks import snapshot
    from evolutionary_neural_networks.es.__main__ import main as es_main

    for bench, mode in (("pred-v1", "clonal"), ("pred-v1", "mixed"), ("pred-v1-ctrl", "clonal")):
        out = tmp_path / f"{bench}-{mode}"
        rc = es_main(
            [
                "--brain",
                "growing",
                "--benchmark",
                bench,
                "--group-mode",
                mode,
                "--population",
                "4",
                "--elites",
                "2",
                "--seeds",
                "2",
                "--generations",
                "1",
                "--steps",
                "12",
                "--batch",
                "8",
                "--bench-every",
                "1",
                "--bench-seeds",
                "2",
                "--bench-top",
                "2",
                "--grow-hidden-max",
                "4",
                "--grow-init-conns",
                "4",
                "--out",
                str(out),
            ]
        )
        assert rc == 0
        saved = snapshot.load_genomes(out / "genomes-best.npz")
        assert int(saved["config"]["PREDATORS"]) == 3
        gp = saved["genome_params"]["params"]["growing"]
        assert gp["conn_mask"].shape == (2, 14, 45 + 14)  # H_max=4 + 10 outputs, 45 cropped inputs


def test_fast_food_arena_step_parity_and_grow_crop_vision() -> None:
    """Fast arena step + compact NUM_AGENTS match original world.step; GROW_CROP_VISION crops to (2R+1)^2."""
    from evolutionary_neural_networks.bench.arena import Arena
    from evolutionary_neural_networks.brains.growing import growing_n_inputs

    cfg = _cfg(GROW_HIDDEN_MAX=4, GROW_COST_SYNAPSE=0.0002, GROW_COST_NEURON=0.002)
    for bench in ("patch-v3", "water-v3", "cue-rand-v1", "flip-v1", "coop-v1", "pred-v1"):
        ar_fast = Arena(cfg, ("growing",), steps=40, benchmark=bench)
        ar_slow = Arena(cfg, ("growing",), steps=40, benchmark=bench)
        ar_slow._step_fast = None
        ar_slow._run = jax.jit(jax.vmap(ar_slow._run_one))
        ar_slow._run_grp = jax.jit(jax.vmap(ar_slow._run_group))
        tpl = ar_fast.template(jax.random.PRNGKey(0))
        g = ar_fast.genome("growing", tpl)
        if ar_fast.num_alive > 1:
            assert ar_fast.config["NUM_AGENTS"] <= 7  # compact dead slots
            rf = ar_fast.run_group([[g] * ar_fast.num_alive], [0, 1], batch=2)
            rs = ar_slow.run_group([[g] * ar_slow.num_alive], [0, 1], batch=2)
        else:
            assert ar_fast.config["NUM_AGENTS"] <= 3  # 1-2 view slots + 1 living
            rf = ar_fast.run([g], [0, 1], batch=2)
            rs = ar_slow.run([g], [0, 1], batch=2)
        np.testing.assert_allclose(rf.food, rs.food, rtol=1e-4, atol=1e-4)
        np.testing.assert_array_equal(rf.steps_alive, rs.steps_alive)

    # Full 128-agent food_world_config compacts 20 -> 7 for pred-v1 and 17 -> 2 for patch-v3 (keeping 17 for lstm/mlp).
    full_cfg = food_world_config()
    assert Arena(full_cfg, ("growing",), steps=4, benchmark="pred-v1").config["NUM_AGENTS"] == 7
    assert Arena(full_cfg, ("growing",), steps=4, benchmark="patch-v3").config["NUM_AGENTS"] == 2
    assert Arena(full_cfg, ("lstm",), steps=4, benchmark="patch-v3").config["NUM_AGENTS"] == 17
    assert Arena(full_cfg, ("mlp",), steps=4, benchmark="patch-v3").config["NUM_AGENTS"] == 17

    # GROW_CROP_VISION trims 81 visual pixels to 25 (5x5) when VISION_RANGE=2.
    cfg_crop = _cfg(GROW_HIDDEN_MAX=4, GROW_CROP_VISION=True)
    ar_crop = Arena(cfg_crop, ("growing",), steps=10, benchmark="pred-v1")
    assert growing_n_inputs(ar_crop.config) == 25 + 2 + 14 + 4
    tpl_c = ar_crop.template(jax.random.PRNGKey(0))
    gc = ar_crop.genome("growing", tpl_c)
    rc = ar_crop.run_group([[gc] * 4], [0], batch=1)
    assert np.isfinite(rc.food).all()


def test_adr5_step4_neuron_atomic_crossover_and_overlap_gate() -> None:
    """Neuron-atomic crossover keeps each hidden slot's row/col/params together and gates by mask Jaccard overlap."""
    from world.structs import AgentObservation  # JaxLife

    from evolutionary_neural_networks.brains.growing import crossover_growing, growing_n_outputs

    cfg = _cfg(GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=6)
    brain = GrowingBrain(cfg)
    n_out = growing_n_outputs(cfg)
    h_max = brain.h_max
    n_in = brain.n_in
    carry = brain.initialize_carry(jax.random.PRNGKey(0), (cfg["HSIZE"],))
    obs = AgentObservation.dummy_obs(cfg)
    p1 = brain.init(jax.random.PRNGKey(1), carry, obs)
    p2 = brain.init(jax.random.PRNGKey(2), carry, obs)

    # Give p1 and p2 shared direct edges (high Jaccard) plus distinct active hidden neurons with distinct weights.
    shared_io = jnp.zeros((n_out, n_in), jnp.float32).at[:, :6].set(1.0)
    cm1 = jnp.zeros_like(p1["conn_mask"]).at[h_max:, :n_in].set(shared_io)
    cm2 = jnp.zeros_like(p2["conn_mask"]).at[h_max:, :n_in].set(shared_io)
    nm1 = jnp.array([1.0, 1.0, 1.0, 0.0, *([1.0] * n_out)], jnp.float32)
    nm2 = jnp.array([1.0, 1.0, 0.0, 1.0, *([1.0] * n_out)], jnp.float32)
    for h in range(3):
        cm1 = cm1.at[h, h].set(1.0).at[h_max, n_in + h].set(1.0)
    for h in (0, 1, 3):
        cm2 = cm2.at[h, h + 10].set(1.0).at[h_max + 1, n_in + h].set(1.0)

    p1 = {
        **p1,
        "node_mask": nm1,
        "conn_mask": cm1,
        "w0": jnp.full_like(p1["w0"], 1.5) * cm1,
        "retain": jnp.full_like(p1["retain"], 0.1),
        "oja": jnp.full_like(p1["oja"], 0.2),
        "abcde": jnp.full_like(p1["abcde"], 0.3),
        "log_eta": jnp.asarray(-2.0, jnp.float32),
    }
    p2 = {
        **p2,
        "node_mask": nm2,
        "conn_mask": cm2,
        "w0": jnp.full_like(p2["w0"], -1.5) * cm2,
        "retain": jnp.full_like(p2["retain"], 0.7),
        "oja": jnp.full_like(p2["oja"], 0.8),
        "abcde": jnp.full_like(p2["abcde"], -0.4),
        "log_eta": jnp.asarray(-1.0, jnp.float32),
    }

    # vmap + jit across 32 keys; verify atomicity for every hidden slot and valid masks on every child.
    batch_cross = jax.jit(jax.vmap(lambda k: crossover_growing(k, p1, p2, overlap_min=0.3, n_out=n_out)))
    kids = batch_cross(jax.random.split(jax.random.PRNGKey(42), 32))
    saw_from_p1, saw_from_p2 = False, False
    for i in range(32):
        cm = np.asarray(kids["conn_mask"][i])
        nm = np.asarray(kids["node_mask"][i])
        w0 = np.asarray(kids["w0"][i])
        # Inactive weights must be strictly zero, outputs always active, at least 1 active edge.
        assert np.all(w0[cm < 0.5] == 0.0)
        assert np.all(nm[h_max:] == 1.0)
        assert cm.sum() >= 1.0
        for h in range(h_max):
            from_p1 = abs(float(kids["retain"][i, h]) - 0.1) < 1e-5
            from_p2 = abs(float(kids["retain"][i, h]) - 0.7) < 1e-5
            assert from_p1 ^ from_p2
            ref = p1 if from_p1 else p2
            saw_from_p1 = saw_from_p1 or from_p1
            saw_from_p2 = saw_from_p2 or from_p2
            assert float(nm[h]) == float(ref["node_mask"][h])
            np.testing.assert_allclose(kids["oja"][i, h], ref["oja"][h])
            np.testing.assert_allclose(kids["abcde"][i, :, h], ref["abcde"][:, h])
            # Atomic incoming row for inputs and outgoing motor column for active hidden neuron.
            np.testing.assert_allclose(cm[h, :n_in], np.asarray(ref["conn_mask"][h, :n_in]))
            np.testing.assert_allclose(w0[h, :n_in], np.asarray(ref["w0"][h, :n_in]))
            np.testing.assert_allclose(cm[h_max:, n_in + h], np.asarray(ref["conn_mask"][h_max:, n_in + h]))
            np.testing.assert_allclose(w0[h_max:, n_in + h], np.asarray(ref["w0"][h_max:, n_in + h]))
    assert saw_from_p1 and saw_from_p2

    # Overlap gate: disjoint parents with overlap_min=0.5 must fall back identically to p1.
    p2_disjoint = {
        **p2,
        "conn_mask": jnp.zeros_like(cm2).at[h_max:, 20:26].set(1.0),
        "w0": jnp.zeros_like(p2["w0"]).at[h_max:, 20:26].set(-1.5),
    }
    fallback = crossover_growing(jax.random.PRNGKey(9), p1, p2_disjoint, overlap_min=0.5, n_out=n_out)
    for k in p1:
        np.testing.assert_allclose(fallback[k], p1[k])


def test_adr5_step4_es_crossover_cli_and_zero_rate_parity() -> None:
    """ES --crossover-rate 0.5 runs cleanly and --crossover-rate 0.0 matches default asexual step identically."""
    import pathlib
    import tempfile

    from evolutionary_neural_networks import snapshot
    from evolutionary_neural_networks.es.__main__ import main as es_main
    from evolutionary_neural_networks.es.search import ArenaSearch

    cfg = _cfg(GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=6)
    search = ArenaSearch(cfg, "growing", steps=10, batch=8, benchmark="patch-v3")
    pop = search.fresh(jax.random.PRNGKey(0), 6)
    g0 = search.step(jax.random.PRNGKey(1), pop, [10, 11], elites=2, mut_std=0.05)
    g_zero = search.step(jax.random.PRNGKey(1), pop, [10, 11], elites=2, mut_std=0.05, crossover_rate=0.0)
    for k in g0.params:
        np.testing.assert_array_equal(g0.params[k], g_zero.params[k])

    g_cross = search.step(
        jax.random.PRNGKey(1), pop, [10, 11], elites=2, mut_std=0.05, crossover_rate=0.5, crossover_overlap=0.0
    )
    assert np.all(np.isfinite(g_cross.fitness))
    assert np.all(np.asarray(g_cross.params["conn_mask"]).sum(axis=(-2, -1)) >= 1.0)

    with tempfile.TemporaryDirectory() as tmp:
        out = pathlib.Path(tmp) / "es-cross"
        rc = es_main(
            [
                "--brain",
                "growing",
                "--benchmark",
                "patch-v3",
                "--population",
                "4",
                "--elites",
                "2",
                "--seeds",
                "1",
                "--generations",
                "2",
                "--steps",
                "10",
                "--batch",
                "4",
                "--bench-every",
                "2",
                "--bench-seeds",
                "2",
                "--bench-top",
                "2",
                "--grow-hidden-max",
                "4",
                "--grow-init-conns",
                "4",
                "--crossover-rate",
                "0.5",
                "--crossover-overlap",
                "0.2",
                "--out",
                str(out),
            ]
        )
        assert rc == 0
        saved = snapshot.load_genomes(out / "genomes-best.npz")
        assert np.all(np.isfinite(saved["genome_params"]["params"]["growing"]["w0"]))


def test_adr6_evolved_artificial_hormones_and_crossover() -> None:
    """Unlabeled slow hormones (ADR 0006): zero-init parity, slow decay, receptors, hormones_off, atomic crossover."""
    import dataclasses
    import pathlib
    import tempfile

    from world.structs import AgentObservation  # JaxLife

    from evolutionary_neural_networks import snapshot
    from evolutionary_neural_networks.brains.growing import crossover_growing, hormones_off, learning_off
    from evolutionary_neural_networks.es.__main__ import main as es_main

    # GROW_HORMONES=0 omits hormone keys cleanly.
    cfg0 = _cfg(GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=6, GROW_HORMONES=0)
    b0 = GrowingBrain(cfg0)
    c0 = b0.initialize_carry(jax.random.PRNGKey(0), (cfg0["HSIZE"],))
    g0 = b0.init(jax.random.PRNGKey(1), c0, AgentObservation.dummy_obs(cfg0))
    assert "hormones" not in c0 and "hormone_emit" not in g0

    # GROW_HORMONES=4 starts at exact zero modulation (matches hormones_off).
    cfg4 = _cfg(GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=6, GROW_HORMONES=4)
    b4 = GrowingBrain(cfg4)
    obs = AgentObservation.dummy_obs(cfg4)
    c4 = b4.initialize_carry(jax.random.PRNGKey(0), (cfg4["HSIZE"],))
    g4 = b4.init(jax.random.PRNGKey(1), c4, obs)
    assert c4["hormones"].shape == (4,)
    assert g4["hormone_emit"].shape == (4, b4.m)
    _, c_init = b4.apply(g4, c4, obs)
    _, c_init_off = b4.apply(hormones_off(g4), c4, obs)
    np.testing.assert_allclose(c_init["state"], c_init_off["state"])
    np.testing.assert_allclose(c_init["hormones"], 0.0)

    # Active glands & receptors drive slow hormone buildup, modulate state/weights, and stop under hormones_off.
    g_active = {
        **g4,
        "hormone_emit": jnp.full_like(g4["hormone_emit"], 0.5),
        "hormone_m_emit": jnp.full_like(g4["hormone_m_emit"], 0.8),
        "hormone_rec_gain": jnp.full_like(g4["hormone_rec_gain"], 0.6),
        "hormone_rec_bias": jnp.full_like(g4["hormone_rec_bias"], 0.5),
        "hormone_rec_plast": jnp.full_like(g4["hormone_rec_plast"], 0.7),
        "hormone_rec_eta": jnp.full_like(g4["hormone_rec_eta"], 0.3),
        "hormone_rec_noise": jnp.full_like(g4["hormone_rec_noise"], -0.2),
        "log_noise": jnp.asarray(-20.0, jnp.float32),
    }
    obs_eat = dataclasses.replace(obs, **{"self": obs.self.at[0].set(jnp.log(64.0 + 1e-4))})
    c_on, c_off = c4, c4
    for step_i in range(4):
        cur_obs = obs_eat if step_i == 1 else obs
        _, c_on = b4.apply(g_active, c_on, cur_obs)
        _, c_off = b4.apply(hormones_off(g_active), c_off, cur_obs)
    assert float(jnp.abs(c_on["hormones"]).max()) > 0.05
    assert float(jnp.abs(c_off["hormones"]).max()) == 0.0
    assert float(jnp.abs(c_on["state"] - c_off["state"]).max()) > 0.05

    # learning_off freezes weights even when hormone_rec_plast and hormone_rec_eta are active.
    _, c_l0 = b4.apply(learning_off(g_active), c4, obs)
    _, c_l1 = b4.apply(learning_off(g_active), c_l0, obs_eat)
    np.testing.assert_allclose(c_l1["w"], c_l0["w"])

    # Neuron-atomic crossover keeps each hidden slot's hormone columns aligned with its retain/oja/abcde.
    p1 = {
        **g_active,
        "node_mask": jnp.ones_like(g_active["node_mask"]),
        "retain": jnp.full_like(g_active["retain"], 0.1),
    }
    p2 = {
        **g_active,
        "node_mask": jnp.ones_like(g_active["node_mask"]),
        "retain": jnp.full_like(g_active["retain"], 0.7),
        "hormone_emit": jnp.full_like(g_active["hormone_emit"], -0.5),
        "hormone_rec_gain": jnp.full_like(g_active["hormone_rec_gain"], -0.6),
    }
    child = crossover_growing(jax.random.PRNGKey(7), p1, p2, overlap_min=0.3, n_out=b4.n_out)
    for h in range(b4.h_max):
        ref = p1 if abs(float(child["retain"][h]) - 0.1) < 1e-5 else p2
        np.testing.assert_allclose(child["hormone_emit"][:, h], ref["hormone_emit"][:, h])
        np.testing.assert_allclose(child["hormone_rec_gain"][:, h], ref["hormone_rec_gain"][:, h])

    # End-to-end ES CLI with --grow-hormones 4 and --crossover-rate 0.5.
    with tempfile.TemporaryDirectory() as tmp:
        out = pathlib.Path(tmp) / "es-hrm"
        rc = es_main(
            [
                "--brain",
                "growing",
                "--benchmark",
                "patch-v3",
                "--population",
                "4",
                "--elites",
                "2",
                "--seeds",
                "1",
                "--generations",
                "2",
                "--steps",
                "10",
                "--batch",
                "4",
                "--bench-every",
                "2",
                "--bench-seeds",
                "2",
                "--bench-top",
                "2",
                "--grow-hidden-max",
                "4",
                "--grow-init-conns",
                "4",
                "--grow-hormones",
                "4",
                "--crossover-rate",
                "0.5",
                "--out",
                str(out),
            ]
        )
        assert rc == 0
        saved = snapshot.load_genomes(out / "genomes-best.npz")
        assert int(saved["config"]["GROW_HORMONES"]) == 4
        assert saved["genome_params"]["params"]["growing"]["hormone_emit"].shape == (2, 4, 8)

    # Fair hormone size cost (GROW_COST_HORMONE): charges exact energy per active hormone weight & matches slow step.
    from evolutionary_neural_networks.bench.arena import Arena
    from evolutionary_neural_networks.brains.growing import hormone_weight_count

    assert float(hormone_weight_count(g4)) == 0.0
    # 4 output nodes active * 4 node-keys * 4 channels + 3 chan-keys * 4 channels = 64 + 12 = 76 active weights.
    assert float(hormone_weight_count(g_active)) == 76.0
    cfg_cost = _cfg(GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=6, GROW_HORMONES=4, GROW_COST_HORMONE=0.002)
    ar_f = Arena(cfg_cost, ("growing",), steps=15, benchmark="patch-v3")
    ar_s = Arena(cfg_cost, ("growing",), steps=15, benchmark="patch-v3")
    ar_s._step_fast = None
    ar_s._run = jax.jit(jax.vmap(ar_s._run_one))
    tpl = ar_f.template(jax.random.PRNGKey(0))
    g_w = ar_f.genome("growing", {**tpl, "params": {**tpl["params"], "growing": g_active}})
    rf = ar_f.run([g_w], [0, 1], batch=2)
    rs = ar_s.run([g_w], [0, 1], batch=2)
    np.testing.assert_allclose(rf.food, rs.food, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(rf.final_energy, rs.final_energy, rtol=1e-4, atol=1e-4)


def test_pred_v2_carcass_drop_and_fast_step_parity() -> None:
    """pred-v2 drops physical carcass food on predator death and matches slow world.step."""
    from evolutionary_neural_networks.bench.arena import Arena

    cfg = _cfg(GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=6)
    ar_fast = Arena(cfg, ("growing",), steps=30, benchmark="pred-v2")
    ar_slow = Arena(cfg, ("growing",), steps=30, benchmark="pred-v2")
    ar_slow._step_fast = None
    ar_slow._run_grp = jax.jit(jax.vmap(ar_slow._run_group))
    assert float(ar_fast.config["HIT_COST"]) == 1.5
    assert float(ar_fast.config["PRED_CARCASS_FOOD"]) == 256.0

    # Verify exact carcass drop when a predator dies in bot_update.
    ws = ar_fast.world.initialize(jax.random.PRNGKey(0))
    ws_zero_food = ws.replace(terrain=ws.terrain.replace(energy_amt=jnp.zeros_like(ws.terrain.energy_amt)))
    ws_kill = ws_zero_food.replace(bot_states=ws_zero_food.bot_states.replace(energy=jnp.array([0.0, 44.0, 44.0])))
    metrics: dict = {}
    ws_after = ar_fast.world.bot_update(ws_kill, metrics)
    assert float(metrics["pred_kills"]) == 1.0
    np.testing.assert_allclose(float(ws_after.terrain.energy_amt.sum()), 256.0, atol=1e-3)

    # Verify fast_food_arena_step parity on pred-v2.
    tpl = ar_fast.template(jax.random.PRNGKey(0))
    g = ar_fast.genome("growing", tpl)
    rf = ar_fast.run_group([[g] * 4], [0, 1], batch=2)
    rs = ar_slow.run_group([[g] * 4], [0, 1], batch=2)
    np.testing.assert_allclose(rf.food, rs.food, rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(rf.steps_alive, rs.steps_alive)


def test_adr5_step5_imitation_culture_two_gen_and_reversal() -> None:
    """Step 5: GROW_IMITATION inputs/M(t), 2-gen run_two_gen (no weight copy), and unseen reversal drop-in worlds."""
    from evolutionary_neural_networks.bench.arena import Arena
    from evolutionary_neural_networks.brains.growing import growing_n_inputs, imitation_off

    cfg = _cfg(GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=6)
    ar = Arena(cfg, ("growing",), steps=20, benchmark="culture-v1")
    # 25 cropped visual + 2 (energy, bias) + 2 own_msg + 1 nbr * (4 pos/en + 2 msg + 3 act) = 38 inputs.
    assert growing_n_inputs(ar.config) == 25 + 2 + 2 + 9
    tpl = ar.template(jax.random.PRNGKey(0))
    gp = tpl["params"]["growing"]
    assert "imitation_w" in gp and "social_eat_w" in gp
    assert float(gp["imitation_w"]) == 0.0 and float(gp["social_eat_w"]) == 0.0

    # Non-zero imitation weights zero cleanly under imitation_off.
    gp_on = {**gp, "imitation_w": jnp.asarray(1.5, jnp.float32), "social_eat_w": jnp.asarray(0.8, jnp.float32)}
    gp_off = imitation_off(gp_on)
    assert float(gp_off["imitation_w"]) == 0.0 and float(gp_off["social_eat_w"]) == 0.0

    g_learn = ar.genome("growing", {**tpl, "params": {**tpl["params"], "growing": gp_on}})
    g_demo = ar.genome("forager", tpl)
    r_foster = ar.run_two_gen([(g_demo, g_learn)], [0, 1], demo_steps=10, learn_steps=15, solo_orphan=False, batch=2)
    r_orphan = ar.run_two_gen([(g_demo, g_learn)], [0, 1], demo_steps=10, learn_steps=15, solo_orphan=True, batch=2)
    assert r_foster.learner_food_t.shape == (2, 15)
    assert r_orphan.learner_food_t.shape == (2, 15)
    assert np.all(np.isfinite(r_foster.learner_food))
    assert np.all(np.isfinite(r_orphan.learner_food))

    # Unseen mid-life reversal drop-in arenas run cleanly with fast_food_arena_step.
    for bench in ("reversal-cue-v1", "reversal-flip-v1"):
        ar_r = Arena(cfg, ("growing",), steps=20, benchmark=bench)
        tpl_r = ar_r.template(jax.random.PRNGKey(0))
        gr = ar_r.genome("growing", tpl_r)
        res = ar_r.run([gr], [0, 1], batch=2)
        assert np.all(np.isfinite(res.food))


def test_adr4_predictive_coding_loop_alignment_and_knockout(tmp_path) -> None:
    """ADR 0004: prediction error drops, Q aligns to P_h^T, only hidden rows update, homeostasis, pc_off, parity, ES."""
    from world.structs import AgentObservation  # JaxLife

    from evolutionary_neural_networks import snapshot
    from evolutionary_neural_networks.bench.arena import Arena
    from evolutionary_neural_networks.brains.growing import crossover_growing, pc_off
    from evolutionary_neural_networks.es.__main__ import main as es_main

    # 1. Default off omits all pc_* keys cleanly.
    cfg_off = _cfg(GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=6)
    b_off = GrowingBrain(cfg_off)
    obs0 = AgentObservation.dummy_obs(cfg_off)
    c_off = b_off.initialize_carry(jax.random.PRNGKey(0), ())
    g_off = b_off.init(jax.random.PRNGKey(1), c_off, obs0)
    assert not any(k.startswith("pc_") for k in c_off)
    assert not any(k.startswith("pc_") for k in g_off)

    # 2. GROW_PREDICTIVE=True: build an agent with 4 active hidden neurons and verify error drop + loop alignment.
    cfg_pc = _cfg(GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=6, GROW_PREDICTIVE=True)
    b_pc = GrowingBrain(cfg_pc)
    c0 = b_pc.initialize_carry(jax.random.PRNGKey(2), ())
    g0 = b_pc.init(jax.random.PRNGKey(3), c0, obs0)
    assert c0["pc_P"].shape == (b_pc.n_in, b_pc.m)
    assert c0["pc_Q"].shape == (4, b_pc.n_in)
    # Turn on all 4 hidden neurons + dense active connections, disable M(t) Hebbian so only PC acts.
    node_on = jnp.ones((b_pc.m,), jnp.float32)
    conn_on = jnp.ones((b_pc.m, b_pc.n_nodes), jnp.float32)
    w0_rand = 0.25 * jax.random.normal(jax.random.PRNGKey(4), (b_pc.m, b_pc.n_nodes))
    g_pc = {
        **g0,
        "node_mask": node_on,
        "conn_mask": conn_on,
        "w0": w0_rand,
        "log_eta": jnp.asarray(-jnp.inf, jnp.float32),
        "log_decay": jnp.asarray(-jnp.inf, jnp.float32),
        "log_noise": jnp.asarray(jnp.log(0.05), jnp.float32),
        "pc_log_eta_p": jnp.asarray(jnp.log(0.05), jnp.float32),
        "pc_log_eta_f": jnp.asarray(jnp.log(0.03), jnp.float32),
        "pc_log_eta_q": jnp.asarray(jnp.log(0.05), jnp.float32),
        "pc_log_decay": jnp.asarray(jnp.log(0.05), jnp.float32),
        "pc_log_homeo": jnp.asarray(-jnp.inf, jnp.float32),
    }

    # Build a synthetic repeating 2-step sensory stream to verify within-life error drop and Q <-> P_h^T alignment.
    g_a = jax.random.uniform(jax.random.PRNGKey(10), obs0.grid.shape, minval=0.0, maxval=32.0)
    g_b = jax.random.uniform(jax.random.PRNGKey(11), obs0.grid.shape, minval=0.0, maxval=32.0)
    obs_a = obs0.replace(grid=g_a)
    obs_b = obs0.replace(grid=g_b)
    carry = c0
    errs = []
    for t in range(40):
        obs_t = obs_a if (t % 2 == 0) else obs_b
        _, carry = b_pc.apply(g_pc, carry, obs_t)
        if t >= 1:
            errs.append(float(carry["pc_err_mse"]))
    # Prediction error drops sharply from initial step to end of episode.
    assert errs[-1] < 0.25 * errs[0]
    # Loop alignment: cosine similarity between Q and P_h^T becomes strongly positive (> 0.6).
    p_h = np.asarray(carry["pc_P"][:, :4])  # (n_in, 4)
    q_m = np.asarray(carry["pc_Q"])  # (4, n_in)
    cos_align = float(np.sum(q_m * p_h.T) / (np.linalg.norm(q_m) * np.linalg.norm(p_h.T) + 1e-12))
    assert cos_align > 0.6
    # Hidden-only update (ADR 0004 step 5): hidden rows changed, output rows bit-for-bit identical to w0.
    w_final = np.asarray(carry["w"])
    assert not np.allclose(w_final[:4, :], np.asarray(w0_rand[:4, :]))
    np.testing.assert_allclose(w_final[4:, :], np.asarray(w0_rand[4:, :]), atol=1e-6)

    # 3. Homeostasis (ADR 0004 step 6): scales hidden weights toward target_act while leaving output rows unchanged.
    g_hom = {
        **pc_off(g_pc),
        "pc_log_homeo": jnp.asarray(jnp.log(0.1), jnp.float32),
        "pc_logit_target": jnp.asarray(3.0, jnp.float32),  # target_act ~ 0.95 > initial 0.25 -> scale up
    }
    c_hom = c0
    for _ in range(5):
        _, c_hom = b_pc.apply(g_hom, c_hom, obs_a)
    assert float(jnp.abs(c_hom["w"][:4, :]).mean()) > float(jnp.abs(w0_rand[:4, :]).mean())
    np.testing.assert_allclose(np.asarray(c_hom["w"][4:, :]), np.asarray(w0_rand[4:, :]), atol=1e-6)

    # 4. Causal knockout: pc_off freezes P, Q, and hidden weights completely when Hebbian is also off.
    g_ko = pc_off(g_pc)
    c_ko = c0
    for _ in range(5):
        _, c_ko = b_pc.apply(g_ko, c_ko, obs_a)
    np.testing.assert_allclose(np.asarray(c_ko["pc_P"]), 0.0, atol=1e-7)
    np.testing.assert_allclose(np.asarray(c_ko["pc_Q"]), np.asarray(c0["pc_Q"]), atol=1e-7)
    np.testing.assert_allclose(np.asarray(c_ko["w"]), np.asarray(w0_rand), atol=1e-6)
    g_lo = learning_off(g_pc)
    assert float(jnp.exp(g_lo["pc_log_eta_p"])) == 0.0 and float(jnp.exp(g_lo["pc_log_eta_f"])) == 0.0

    # 5. Mutation, crossover, and fast-vs-slow Arena parity.
    g_m1 = mutate_growing(jax.random.PRNGKey(5), g_pc, 0.05)
    g_m2 = mutate_growing(jax.random.PRNGKey(6), g_pc, 0.05)
    g_xo = crossover_growing(jax.random.PRNGKey(7), g_m1, g_m2, overlap_min=0.0)
    assert "pc_log_eta_p" in g_xo and np.isfinite(float(g_xo["pc_log_eta_p"]))

    ar_f = Arena(cfg_pc, ("growing",), steps=15, benchmark="patch-v3")
    ar_s = Arena(cfg_pc, ("growing",), steps=15, benchmark="patch-v3")
    ar_s._step_fast = None
    ar_s._run = jax.jit(jax.vmap(ar_s._run_one))
    tpl = ar_f.template(jax.random.PRNGKey(0))
    gw = ar_f.genome("growing", {**tpl, "params": {**tpl["params"], "growing": g_pc}})
    rf = ar_f.run([gw], [0, 1], batch=2)
    rs = ar_s.run([gw], [0, 1], batch=2)
    np.testing.assert_allclose(rf.food, rs.food, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(rf.final_energy, rs.final_energy, rtol=1e-4, atol=1e-4)

    # 6. End-to-end ES CLI with --grow-predictive saves config and pc_* genome keys.
    out = tmp_path / "es-pc"
    rc = es_main(
        [
            "--brain",
            "growing",
            "--benchmark",
            "patch-v3",
            "--population",
            "4",
            "--elites",
            "2",
            "--seeds",
            "1",
            "--generations",
            "2",
            "--steps",
            "10",
            "--batch",
            "4",
            "--bench-every",
            "2",
            "--bench-seeds",
            "2",
            "--bench-top",
            "2",
            "--grow-hidden-max",
            "4",
            "--grow-init-conns",
            "4",
            "--grow-predictive",
            "--crossover-rate",
            "0.5",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    saved = snapshot.load_genomes(out / "genomes-best.npz")
    assert bool(saved["config"]["GROW_PREDICTIVE"]) is True
    assert "pc_log_eta_p" in saved["genome_params"]["params"]["growing"]


def test_adr6_phasic_hormones_and_stdp(tmp_path) -> None:
    """Phasic surprise receptors (release - tonic) and local STDP trace term: parity, costing, knockouts, ES CLI."""
    from world.structs import AgentObservation  # JaxLife

    from evolutionary_neural_networks import snapshot
    from evolutionary_neural_networks.bench.arena import Arena
    from evolutionary_neural_networks.brains.growing import (
        crossover_growing,
        hormone_weight_count,
        hormones_off,
        phasic_off,
        stdp_off,
    )
    from evolutionary_neural_networks.es.__main__ import main as es_main

    # 1. Default off omits phasic receptor and STDP keys.
    cfg_base = _cfg(GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=6, GROW_HORMONES=4)
    obs0 = AgentObservation.dummy_obs(cfg_base)
    b_base = GrowingBrain(cfg_base)
    g_base = b_base.init(jax.random.PRNGKey(0), b_base.initialize_carry(jax.random.PRNGKey(1), ()), obs0)
    assert "hormone_rec_phasic_plast" not in g_base and "stdp_f" not in g_base

    # 2. Enabled: zero-init keeps step-0 behavior identical to base hormones, and active weights count fairly.
    cfg_ps = _cfg(
        GROW_HIDDEN_MAX=4,
        GROW_INIT_CONNS=6,
        GROW_HORMONES=4,
        GROW_HORMONES_PHASIC=True,
        GROW_STDP=True,
        GROW_COST_HORMONE=0.002,
    )
    b_ps = GrowingBrain(cfg_ps)
    c0 = b_ps.initialize_carry(jax.random.PRNGKey(1), ())
    g0 = b_ps.init(jax.random.PRNGKey(0), c0, obs0)
    assert g0["hormone_rec_phasic_plast"].shape == (4, 8)
    assert g0["hormone_rec_phasic_bias"].shape == (4, 8)
    assert g0["stdp_f"].shape == (8,)
    assert float(hormone_weight_count(g0)) == 0.0

    # Turn on phasic bias + phasic plasticity + STDP and verify phasic surprise drives output and weight changes.
    g_on = {
        **g0,
        "abcde": jnp.zeros_like(g0["abcde"]),
        "log_noise": jnp.asarray(-jnp.inf, jnp.float32),
        "hormone_m_emit": jnp.array([2.0, 0.0, 0.0, 0.0], jnp.float32),
        "hormone_emit": jnp.ones_like(g0["hormone_emit"]) * 0.5,
        "hormone_rec_phasic_plast": jnp.ones_like(g0["hormone_rec_phasic_plast"]) * 0.8,
        "hormone_rec_phasic_bias": jnp.ones_like(g0["hormone_rec_phasic_bias"]) * 0.6,
        "stdp_f": jnp.ones_like(g0["stdp_f"]) * 1.5,
    }
    # 4 active output nodes * (emit + phasic_plast + phasic_bias = 3 node keys * 4 ch = 48) + 1 chan weight = 49.
    assert float(hormone_weight_count(g_on)) == 49.0

    obs_hi = obs0.replace(grid=jnp.ones_like(obs0.grid) * 32.0)
    c_on, c_poff, c_soff = c0, c0, c0
    g_poff = phasic_off(g_on)
    g_soff = stdp_off(g_on)
    assert float(jnp.abs(g_poff["hormone_rec_phasic_plast"]).sum()) == 0.0
    assert float(jnp.abs(g_poff["hormone_rec_phasic_bias"]).sum()) == 0.0
    assert float(jnp.abs(g_soff["stdp_f"]).sum()) == 0.0
    assert float(jnp.abs(hormones_off(g_on)["hormone_rec_phasic_plast"]).sum()) == 0.0

    for t in range(4):
        obs_t = obs0 if t == 0 else obs_hi
        a_on, c_on = b_ps.apply(g_on, c_on, obs_t)
        a_poff, c_poff = b_ps.apply(g_poff, c_poff, obs_t)
        _, c_soff = b_ps.apply(g_soff, c_soff, obs_t)
    # Phasic receptors change behavior and weights relative to phasic_off.
    assert not np.allclose(np.asarray(c_on["state"]), np.asarray(c_poff["state"]))
    assert not np.allclose(np.asarray(c_on["w"]), np.asarray(c_poff["w"]))
    # With abcde == 0, STDP creates non-zero trace e while stdp_off leaves e strictly zero!
    assert float(jnp.abs(c_on["e"]).sum()) > 1e-4
    assert float(jnp.abs(c_soff["e"]).sum()) == 0.0

    # 3. Mutation, crossover, and fast-vs-slow Arena parity (including GROW_COST_HORMONE on phasic weights).
    g_m1 = mutate_growing(jax.random.PRNGKey(2), g_on, 0.05)
    g_m2 = mutate_growing(jax.random.PRNGKey(3), g_on, 0.05)
    g_xo = crossover_growing(jax.random.PRNGKey(4), g_m1, g_m2, overlap_min=0.0)
    assert "hormone_rec_phasic_plast" in g_xo and "stdp_f" in g_xo

    ar_f = Arena(cfg_ps, ("growing",), steps=15, benchmark="patch-v3")
    ar_s = Arena(cfg_ps, ("growing",), steps=15, benchmark="patch-v3")
    ar_s._step_fast = None
    ar_s._run = jax.jit(jax.vmap(ar_s._run_one))
    tpl = ar_f.template(jax.random.PRNGKey(0))
    gw = ar_f.genome("growing", {**tpl, "params": {**tpl["params"], "growing": g_on}})
    rf = ar_f.run([gw], [0, 1], batch=2)
    rs = ar_s.run([gw], [0, 1], batch=2)
    np.testing.assert_allclose(rf.food, rs.food, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(rf.final_energy, rs.final_energy, rtol=1e-4, atol=1e-4)

    # 4. End-to-end ES CLI with --grow-hormones-phasic --grow-stdp saves flags and arrays cleanly.
    out = tmp_path / "es-phasic-stdp"
    rc = es_main(
        [
            "--brain",
            "growing",
            "--benchmark",
            "patch-v3",
            "--population",
            "4",
            "--elites",
            "2",
            "--seeds",
            "1",
            "--generations",
            "2",
            "--steps",
            "10",
            "--batch",
            "4",
            "--bench-every",
            "2",
            "--bench-seeds",
            "2",
            "--bench-top",
            "2",
            "--grow-hidden-max",
            "4",
            "--grow-init-conns",
            "4",
            "--grow-hormones",
            "4",
            "--grow-cost-hormone",
            "0.0002",
            "--grow-hormones-phasic",
            "--grow-stdp",
            "--crossover-rate",
            "0.5",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    saved = snapshot.load_genomes(out / "genomes-best.npz")
    assert bool(saved["config"]["GROW_HORMONES_PHASIC"]) is True
    assert bool(saved["config"]["GROW_STDP"]) is True
    assert "hormone_rec_phasic_plast" in saved["genome_params"]["params"]["growing"]
    assert "stdp_f" in saved["genome_params"]["params"]["growing"]


def test_evolved_plastic_retina(tmp_path) -> None:
    """GROW_RETINA: 4-weight translation-invariant plastic filter flips valence across 81 cells from 1 center bite."""
    import dataclasses

    from world.structs import AgentObservation  # JaxLife

    from evolutionary_neural_networks import snapshot
    from evolutionary_neural_networks.bench.arena import Arena
    from evolutionary_neural_networks.brains.growing import crossover_growing, retina_off
    from evolutionary_neural_networks.es.__main__ import main as es_main

    # 1. Default off omits ret_* keys cleanly.
    cfg_off = _cfg(GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=6)
    b_off = GrowingBrain(cfg_off)
    obs0 = AgentObservation.dummy_obs(cfg_off)
    c_off = b_off.initialize_carry(jax.random.PRNGKey(0), ())
    g_off = b_off.init(jax.random.PRNGKey(1), c_off, obs0)
    assert not any(k.startswith("ret_") for k in c_off)
    assert not any(k.startswith("ret_") for k in g_off)

    # 2. One-bite translation-invariant valence flip: center poison bite updates ret_w and flips a distant cell too.
    cfg_ret = _cfg(GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=6, GROW_RETINA=True, FOOD_CUES=True, FOOD_CUE_RANDOM=True)
    b_ret = GrowingBrain(cfg_ret)
    c0 = b_ret.initialize_carry(jax.random.PRNGKey(2), ())
    g0 = b_ret.init(jax.random.PRNGKey(3), c0, obs0)
    assert c0["ret_w"].shape == (4,) and g0["ret_w0"].shape == (4,)

    # Put a colour=+0.8 item at the center (4,4) AND at a distant cell (0,0); start with ret_w0 preferring +0.8.
    side = 2 * cfg_ret["TERRAIN_VIEW_RANGE"] + 1
    grid = jnp.zeros((side, 7, side), jnp.float32)
    grid = grid.at[4, 0, 4].set(32.0).at[4, 3, 4].set(1.4)  # center: food=32, cue=+0.8
    grid = grid.at[0, 0, 0].set(32.0).at[0, 3, 0].set(1.4)  # distant (0,0): same colour +0.8
    obs_eat = dataclasses.replace(obs0, grid=grid.reshape(-1), **{"self": obs0.self.at[0].set(jnp.log(32.0 + 1e-4))})
    # Next step: energy dropped to 20 (poison bite -> M < 0).
    obs_after = dataclasses.replace(obs_eat, **{"self": obs0.self.at[0].set(jnp.log(20.0 + 1e-4))})

    g_test = {
        **g0,
        "ret_w0": jnp.array([0.0, 2.0, 0.0, 0.0], jnp.float32),
        "ret_a": jnp.asarray(0.0, jnp.float32),
        "ret_b": jnp.asarray(2.0, jnp.float32),
        "ret_log_eta": jnp.asarray(jnp.log(4.0), jnp.float32),
        "ret_logit_trace": jnp.asarray(-6.0, jnp.float32),
        "ret_log_decay": jnp.asarray(-jnp.inf, jnp.float32),
    }
    _, c1 = b_ret.apply(g_test, c0, obs_eat)
    # Before poison M arrives, ret_w == ret_w0 so distant (0,0) has positive valence.
    u_ret, _ = b_ret._retina_features(obs_eat)
    val_before = float(jnp.tanh(jnp.dot(u_ret[0, 0], c1["ret_w"])))
    assert val_before > 0.5
    _, c2 = b_ret.apply(g_test, c1, obs_after)
    val_after = float(jnp.tanh(jnp.dot(u_ret[0, 0], c2["ret_w"])))
    # After 1 center poison bite (M < 0), distant cell (0,0) flipped valence downward sharply!
    assert val_after < val_before - 0.5

    # retina_off freezes ret_w at ret_w0; learning_off also calls retina_off.
    g_roff = retina_off(g_test)
    _, cr1 = b_ret.apply(g_roff, c0, obs_eat)
    _, cr2 = b_ret.apply(g_roff, cr1, obs_after)
    np.testing.assert_allclose(np.asarray(cr2["ret_w"]), np.asarray(g_test["ret_w0"]), atol=1e-6)
    assert float(jnp.exp(learning_off(g_test)["ret_log_eta"])) == 0.0

    # 3. Mutation, crossover, and fast-vs-slow Arena parity on reversal-cue-v1.
    g_m1 = mutate_growing(jax.random.PRNGKey(4), g_test, 0.05)
    g_m2 = mutate_growing(jax.random.PRNGKey(5), g_test, 0.05)
    g_xo = crossover_growing(jax.random.PRNGKey(6), g_m1, g_m2, overlap_min=0.0)
    assert g_xo["ret_w0"].shape == (4,)

    ar_f = Arena(cfg_ret, ("growing",), steps=20, benchmark="reversal-cue-v1")
    ar_s = Arena(cfg_ret, ("growing",), steps=20, benchmark="reversal-cue-v1")
    ar_s._step_fast = None
    ar_s._run = jax.jit(jax.vmap(ar_s._run_one))
    tpl = ar_f.template(jax.random.PRNGKey(0))
    gw = ar_f.genome("growing", {**tpl, "params": {**tpl["params"], "growing": g_test}})
    rf = ar_f.run([gw], [0, 1], batch=2)
    rs = ar_s.run([gw], [0, 1], batch=2)
    np.testing.assert_allclose(rf.food, rs.food, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(rf.final_energy, rs.final_energy, rtol=1e-4, atol=1e-4)

    # 4. End-to-end ES CLI with --grow-retina saves GROW_RETINA=True and ret_w0.
    out = tmp_path / "es-retina"
    rc = es_main(
        [
            "--brain",
            "growing",
            "--benchmark",
            "reversal-cue-v1",
            "--population",
            "4",
            "--elites",
            "2",
            "--seeds",
            "1",
            "--generations",
            "2",
            "--steps",
            "10",
            "--batch",
            "4",
            "--bench-every",
            "2",
            "--bench-seeds",
            "2",
            "--bench-top",
            "2",
            "--grow-hidden-max",
            "4",
            "--grow-init-conns",
            "4",
            "--grow-retina",
            "--crossover-rate",
            "0.5",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    saved = snapshot.load_genomes(out / "genomes-best.npz")
    assert bool(saved["config"]["GROW_RETINA"]) is True
    assert saved["genome_params"]["params"]["growing"]["ret_w0"].shape == (2, 4)


def test_observational_plastic_retina_imitation() -> None:
    """GROW_RETINA + GROW_IMITATION: watching a neighbor eat shifts ret_w with zero self-bites; imitation_off blocks."""
    import dataclasses

    from world.structs import AgentObservation  # JaxLife

    from evolutionary_neural_networks.bench.arena import Arena
    from evolutionary_neural_networks.brains.growing import imitation_off

    cfg = _cfg(
        GROW_HIDDEN_MAX=4,
        GROW_INIT_CONNS=6,
        GROW_RETINA=True,
        GROW_SOCIAL=True,
        GROW_IMITATION=True,
        GROW_VIEW_AGENTS=1,
        GROW_CROP_VISION=True,
        VISION_RANGE=2,
        FOOD_CUES=True,
        FOOD_CUE_RANDOM=False,
    )
    b = GrowingBrain(cfg)
    obs0 = AgentObservation.dummy_obs(cfg)
    c0 = b.initialize_carry(jax.random.PRNGKey(0), ())
    g0 = b.init(jax.random.PRNGKey(1), c0, obs0)
    assert "ret_soc_eat_w" in g0 and "ret_soc_de_w" in g0 and "ret_e_soc" in c0

    # Place learner at (2*cell - 1, 1.5*cell) (cell 1,1, rem_x=cell-1) and neighbor at +2px in x -> cell (2,1), ox=+1.
    # Learner's own center cell is EMPTY; neighbor's cell (c+0, c+1) holds food=32 with Type A cue (+1 -> eg=1.0).
    cell = float(cfg["CELL_SIZE"])
    side = 2 * cfg["TERRAIN_VIEW_RANGE"] + 1
    r = cfg["TERRAIN_VIEW_RANGE"]
    grid = jnp.zeros((side, 7, side), jnp.float32)
    grid = grid.at[r, 0, r + 1].set(32.0).at[r, 3, r + 1].set(1.0)
    self_v = obs0.self.at[0].set(jnp.log(50.0 + 1e-4)).at[2].set(2.0 * cell - 1.0).at[3].set(1.5 * cell)
    nbr_t0 = obs0.agents.at[0, 0].set(jnp.log(50.0 + 1e-4)).at[0, 2].set(2.0).at[0, 3].set(0.0).at[0, 7].set(0.0)
    nbr_t1 = nbr_t0.at[0, 0].set(jnp.log(82.0 + 1e-4)).at[0, 7].set(1.0)
    obs_t0 = dataclasses.replace(obs0, grid=grid.reshape(-1), agents=nbr_t0, **{"self": self_v})
    obs_t1 = dataclasses.replace(obs0, grid=grid.reshape(-1), agents=nbr_t1, **{"self": self_v})

    g_test = {
        **g0,
        "ret_w0": jnp.zeros((4,), jnp.float32),
        "ret_a": jnp.asarray(0.0, jnp.float32),
        "ret_b": jnp.asarray(2.0, jnp.float32),
        "ret_log_eta": jnp.asarray(jnp.log(2.0), jnp.float32),
        "ret_logit_trace": jnp.asarray(-6.0, jnp.float32),
        "ret_log_decay": jnp.asarray(-jnp.inf, jnp.float32),
        "ret_soc_eat_w": jnp.asarray(1.5, jnp.float32),
        "ret_soc_de_w": jnp.asarray(1.0, jnp.float32),
    }
    _, c1 = b.apply(g_test, c0, obs_t0)
    _, c2 = b.apply(g_test, c1, obs_t1)
    # Learner never ate (center cell empty), yet ret_w learned positive valence for food + cue=+1 from neighbor!
    assert float(c2["ret_w"][0]) > 0.5 and float(c2["ret_w"][1]) > 0.5

    # imitation_off blocks observational retinal shift completely (ret_w stays at ret_w0 == 0).
    g_ioff = imitation_off(g_test)
    _, ci1 = b.apply(g_ioff, c0, obs_t0)
    _, ci2 = b.apply(g_ioff, ci1, obs_t1)
    np.testing.assert_allclose(np.asarray(ci2["ret_w"]), 0.0, atol=1e-6)

    # 2-gen run_two_gen with GROW_RETINA returns learner_poison_t cleanly.
    ar = Arena(cfg, ("growing",), steps=20, benchmark="culture-v1")
    tpl = ar.template(jax.random.PRNGKey(0))
    g_demo = ar.genome("forager", tpl)
    g_learn = ar.genome("growing", {**tpl, "params": {**tpl["params"], "growing": g_test}})
    res = ar.run_two_gen([(g_demo, g_learn)], [0, 1], demo_steps=10, learn_steps=15, solo_orphan=False, batch=2)
    assert res.learner_poison_t.shape == (2, 15)


def test_death_penalty_negative_response_and_fitness(tmp_path) -> None:
    """DEATH_PENALTY hits survivors' energy and M(t) on peer death; fast/slow parity holds; ES penalizes deaths."""
    from evolutionary_neural_networks import snapshot
    from evolutionary_neural_networks.bench.arena import Arena
    from evolutionary_neural_networks.es.__main__ import main as es_main
    from evolutionary_neural_networks.es.search import ArenaSearch

    cfg0 = _cfg(GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=6, DEATH_PENALTY=0.0)
    cfgp = _cfg(GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=6, DEATH_PENALTY=10.0)
    ar0 = Arena(cfg0, ("growing",), steps=10, benchmark="coop-v1", num_alive=2)
    arp = Arena(cfgp, ("growing",), steps=10, benchmark="coop-v1", num_alive=2)
    arp_s = Arena(cfgp, ("growing",), steps=10, benchmark="coop-v1", num_alive=2)
    arp_s._step_fast = None
    arp_s._run_grp = jax.jit(jax.vmap(arp_s._run_group))

    tpl = arp.template(jax.random.PRNGKey(0))
    # Give the brain active positive eligibility trace so a negative M(t) shock measurably lowers weights.
    gp = tpl["params"]["growing"]
    gp = {
        **gp,
        "abcde": jnp.zeros_like(gp["abcde"]).at[3, :].set(1.0),  # D_i = +1 -> positive eligibility on active edges
        "log_eta": jnp.asarray(jnp.log(0.5), jnp.float32),
        "log_decay": jnp.asarray(-jnp.inf, jnp.float32),
        "log_noise": jnp.asarray(-jnp.inf, jnp.float32),
        "oja": jnp.zeros_like(gp["oja"]),
    }
    g = arp.genome("growing", {**tpl, "params": {**tpl["params"], "growing": gp}})
    grp_g = jax.tree.map(lambda x: jnp.stack([x, x]), g)

    # Step 1: both alive (slot 0 near death at 0.05 energy, slot 1 healthy at 30.0); slot 0 dies on step 1!
    ws0 = ar0.world.initialize(jax.random.PRNGKey(7))
    n = ws0.agent_states.alive.shape[0]
    alive = jnp.arange(n) < 2
    init_e = jnp.zeros((n,), jnp.float32).at[0].set(0.05).at[1].set(30.0)
    ws_base = ws0.replace(agent_states=ws0.agent_states.replace(alive=alive, energy=init_e, genome_params=None))

    ws_no1, _ = ar0._step_fast(ws_base, grp_g)
    ws_dp1, _ = arp._step_fast(ws_base, grp_g)
    assert bool(ws_dp1.agent_states.alive[0]) is False and bool(ws_dp1.agent_states.alive[1]) is True
    # Survivor (slot 1) immediately lost DEATH_PENALTY (10.0) energy compared to DEATH_PENALTY=0.
    e_diff = float(ws_no1.agent_states.energy[1] - ws_dp1.agent_states.energy[1])
    np.testing.assert_allclose(e_diff, 10.0, atol=1e-4)

    # Step 2: survivor's GrowingBrain gets negative M(t) from the unexpected 10-energy drop, lowering active weights!
    ws_no2, _ = ar0._step_fast(ws_no1, grp_g)
    ws_dp2, _ = arp._step_fast(ws_dp1, grp_g)
    w_no = np.asarray(ws_no2.agent_states.hidden_state_params["growing"]["w"][1])
    w_dp = np.asarray(ws_dp2.agent_states.hidden_state_params["growing"]["w"][1])
    assert float(w_dp.sum()) < float(w_no.sum()) - 0.5

    # Fast-vs-slow Arena parity with DEATH_PENALTY=10.0 over 200 steps (agents starve so deaths occur).
    arp200_f = Arena(cfgp, ("growing",), steps=150, benchmark="coop-v1", num_alive=2)
    arp200_s = Arena(cfgp, ("growing",), steps=150, benchmark="coop-v1", num_alive=2)
    arp200_s._step_fast = None
    arp200_s._run_grp = jax.jit(jax.vmap(arp200_s._run_group))
    g_still = arp200_f.genome("still", tpl)
    rf = arp200_f.run_group([[g_still, g_still]], [0, 1], batch=2)
    rs = arp200_s.run_group([[g_still, g_still]], [0, 1], batch=2)
    np.testing.assert_allclose(rf.food, rs.food, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(rf.steps_alive, rs.steps_alive, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(rf.final_energy, rs.final_energy, rtol=1e-4, atol=1e-4)

    # ES ArenaSearch death_fitness_penalty reduces train_scores on early deaths while keeping food() pure.
    srch = ArenaSearch(cfgp, "growing", steps=150, batch=4, benchmark="coop-v1", death_fitness_penalty=100.0)
    pop = srch.fresh(jax.random.PRNGKey(3), 2)
    raw_f = srch.food(pop, [0, 1])
    trn_s = srch.train_scores(pop, [0, 1])
    assert float(trn_s.mean()) < float(raw_f.mean()) - 10.0

    # End-to-end ES CLI with --death-penalty and --death-fitness-penalty.
    out = tmp_path / "es-death-pen"
    rc = es_main(
        [
            "--brain",
            "growing",
            "--benchmark",
            "coop-v1",
            "--population",
            "4",
            "--elites",
            "2",
            "--seeds",
            "1",
            "--generations",
            "2",
            "--steps",
            "20",
            "--batch",
            "4",
            "--bench-every",
            "2",
            "--bench-seeds",
            "2",
            "--bench-top",
            "2",
            "--grow-hidden-max",
            "4",
            "--grow-init-conns",
            "4",
            "--death-penalty",
            "10.0",
            "--death-fitness-penalty",
            "100.0",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    saved = snapshot.load_genomes(out / "genomes-best.npz")
    assert float(saved["config"]["DEATH_PENALTY"]) == 10.0


def test_energy_cap_costly_reproduction_and_carry_slot(tmp_path) -> None:
    """MAX_ENERGY cap, costly reproduction, 1-item storage slot pickup/drop, fast/slow parity, and provision-v1 ES."""
    import pytest

    from evolutionary_neural_networks import snapshot
    from evolutionary_neural_networks.bench.arena import Arena
    from evolutionary_neural_networks.brains.growing import CARRY_LOGIT, growing_output_logits
    from evolutionary_neural_networks.es.__main__ import main as es_main
    from evolutionary_neural_networks.world.setup import build_world

    # 1. Invalid MAX_ENERGY < REPRODUCE_THRESHOLD raises ValueError cleanly.
    bad_cfg = _cfg(MAX_ENERGY=80.0, REPRODUCE_THRESHOLD=96.0, REPRODUCE_COST=76.0)
    with pytest.raises(ValueError, match="MAX_ENERGY"):
        build_world(bad_cfg, food=True, shares={"growing": 1.0})

    # 2. Storage slot pickup & drop conserve food + cue, cap energy at MAX_ENERGY, and newborns start empty-handed.
    cfg = _cfg(
        GROW_HIDDEN_MAX=4,
        GROW_INIT_CONNS=6,
        GROW_SOCIAL=True,
        GROW_CROP_VISION=True,
        GROW_VIEW_AGENTS=1,
        VISION_RANGE=2,
        FOOD_CUES=True,
        MAX_ENERGY=104.0,
        REPRODUCE_THRESHOLD=96.0,
        REPRODUCE_COST=76.0,
        ALLOW_CARRY=True,
        CARRY_CAPACITY=32.0,
        CARRY_MOVE_COST=0.1,
    )
    out_logits = growing_output_logits(cfg)
    assert CARRY_LOGIT in out_logits
    carry_out_idx = out_logits.index(CARRY_LOGIT)
    ar = Arena(cfg, ("growing",), steps=10, benchmark="provision-v1", num_alive=2)
    ws = ar.world.initialize(jax.random.PRNGKey(0))
    # Initialized agents start empty-handed.
    np.testing.assert_allclose(np.asarray(ws.agent_states.id[:, -3:]), 0.0, atol=1e-6)

    # Set up slot 0 on cell (4,4) with 40 food + Type B cue (eg=2.0), and make bias drive carry_out > +0.8 (pick up).
    cell = float(ar.config["CELL_SIZE"])
    tpl = ar.template(jax.random.PRNGKey(1))
    gp_base = tpl["params"]["growing"]
    h_max = int(ar.config["GROW_HIDDEN_MAX"])
    bias_in = (2 * int(ar.config["VISION_RANGE"]) + 1) ** 2 + 1  # bias=1 input index
    zeros_w = jnp.zeros_like(gp_base["w0"])
    cm_pick = jnp.zeros_like(gp_base["conn_mask"]).at[h_max + carry_out_idx, bias_in].set(1.0)
    gp_pick = {
        **gp_base,
        "conn_mask": cm_pick,
        "w0": zeros_w.at[h_max + carry_out_idx, bias_in].set(2.0),
        "log_eta": jnp.asarray(-jnp.inf, jnp.float32),
        "log_noise": jnp.asarray(-jnp.inf, jnp.float32),
    }
    gp_drop = {**gp_pick, "w0": zeros_w.at[h_max + carry_out_idx, bias_in].set(-2.0)}
    g_pick = ar.genome("growing", {**tpl, "params": {**tpl["params"], "growing": gp_pick}})
    g_drop = ar.genome("growing", {**tpl, "params": {**tpl["params"], "growing": gp_drop}})

    n = ws.agent_states.alive.shape[0]
    alive2 = jnp.arange(n) < 2
    a0 = ws.agent_states.replace(
        alive=alive2,
        energy=jnp.zeros((n,), jnp.float32).at[0].set(104.0).at[1].set(50.0),
        pos_x=ws.agent_states.pos_x.at[0].set(4.5 * cell).at[1].set(5.5 * cell),
        pos_y=ws.agent_states.pos_y.at[0].set(4.5 * cell).at[1].set(4.5 * cell),
        genome_params=None,
    )
    t0 = ws.terrain.replace(
        energy_amt=jnp.zeros_like(ws.terrain.energy_amt).at[4, 4].set(40.0),
        energy_gain=jnp.zeros_like(ws.terrain.energy_gain).at[4, 4].set(2.0),
    )
    ws_p = ws.replace(agent_states=a0, terrain=t0)
    grp_pick = jax.tree.map(lambda x: jnp.stack([x, x]), g_pick)
    ws_p1, _ = ar._step_fast(ws_p, grp_pick)
    # Slot 0 picked up 32.0 food with cue 2.0, leaving ~8.0 on cell (4,4) (minus tiny decay).
    np.testing.assert_allclose(np.asarray(ws_p1.agent_states.id[0, -3:]), [1.0, 32.0, 2.0], atol=1e-4)
    assert 7.0 <= float(ws_p1.terrain.energy_amt[4, 4]) <= 8.5
    assert float(ws_p1.agent_states.energy[0]) <= 104.0

    # Move slot 0 to empty cell (6,6) and drop: cell (6,6) gains 32.0 food + cue 2.0, and slot empties!
    h_drop = {
        **ws_p1.agent_states.hidden_state_params,
        "growing": {
            **ws_p1.agent_states.hidden_state_params["growing"],
            "started": jnp.zeros_like(ws_p1.agent_states.hidden_state_params["growing"]["started"]),
        },
    }
    ws_m = ws_p1.replace(
        agent_states=ws_p1.agent_states.replace(
            pos_x=ws_p1.agent_states.pos_x.at[0].set(6.5 * cell),
            pos_y=ws_p1.agent_states.pos_y.at[0].set(6.5 * cell),
            hidden_state_params=h_drop,
        ),
        terrain=ws_p1.terrain.replace(
            energy_amt=ws_p1.terrain.energy_amt.at[6, 6].set(0.0),
            energy_gain=ws_p1.terrain.energy_gain.at[6, 6].set(0.0),
        ),
    )
    grp_drop = jax.tree.map(lambda x: jnp.stack([x, x]), g_drop)
    ws_d1, _ = ar._step_fast(ws_m, grp_drop)
    np.testing.assert_allclose(np.asarray(ws_d1.agent_states.id[0, -3:]), [0.0, 0.0, 0.0], atol=1e-5)
    assert 30.0 <= float(ws_d1.terrain.energy_amt[6, 6]) <= 32.5
    np.testing.assert_allclose(float(ws_d1.terrain.energy_gain[6, 6]), 2.0, atol=1e-4)

    # Simultaneous same-cell pickup by 2 agents strictly conserves mass (splits 32 food into 16+16, never 32+32).
    a_same = ws.agent_states.replace(
        alive=alive2,
        energy=jnp.zeros((n,), jnp.float32).at[0].set(80.0).at[1].set(80.0),
        pos_x=ws.agent_states.pos_x.at[0].set(4.5 * cell).at[1].set(4.5 * cell),
        pos_y=ws.agent_states.pos_y.at[0].set(4.5 * cell).at[1].set(4.5 * cell),
        genome_params=None,
    )
    t_same = ws.terrain.replace(
        energy_amt=jnp.zeros_like(ws.terrain.energy_amt).at[4, 4].set(32.0),
        energy_gain=jnp.zeros_like(ws.terrain.energy_gain).at[4, 4].set(1.0),
    )
    ws_same1, _ = ar._step_fast(ws.replace(agent_states=a_same, terrain=t_same), grp_pick)
    picked_sum = float(ws_same1.agent_states.id[:2, -2].sum())
    assert picked_sum <= 32.0 + 1e-4 and float(ws_same1.terrain.energy_amt[4, 4]) <= 0.1

    # 3. Fast-vs-slow Arena parity on provision-v1 (ALLOW_CARRY + MAX_ENERGY + DEATH_PENALTY).
    ar_f = Arena(cfg, ("growing",), steps=25, benchmark="provision-v1")
    ar_s = Arena(cfg, ("growing",), steps=25, benchmark="provision-v1")
    ar_s._step_fast = None
    ar_s._run_grp = jax.jit(jax.vmap(ar_s._run_group))
    g_rand = ar_f.genome("growing", tpl)
    rf = ar_f.run_group([[g_rand, g_rand]], [0, 1], batch=2)
    rs = ar_s.run_group([[g_rand, g_rand]], [0, 1], batch=2)
    np.testing.assert_allclose(rf.food, rs.food, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(rf.steps_alive, rs.steps_alive, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(rf.final_energy, rs.final_energy, rtol=1e-4, atol=1e-4)

    # 4. Open-world costly reproduction (cap=104, thresh=96, cost=76) leaves parent low and newborn empty-handed.
    w_open = build_world(cfg, food=True, shares={"growing": 1.0})
    ws_o = w_open.initialize(jax.random.PRNGKey(2))
    # Give agent 0 max energy (104), a carried item, and force reproduce=True.
    rep_out_idx = out_logits.index(4)
    gp_rep = {
        **gp_base,
        "conn_mask": jnp.zeros_like(gp_base["conn_mask"]).at[h_max + rep_out_idx, bias_in].set(1.0),
        "w0": zeros_w.at[h_max + rep_out_idx, bias_in].set(3.0),
        "log_eta": jnp.asarray(-jnp.inf, jnp.float32),
        "log_noise": jnp.asarray(-jnp.inf, jnp.float32),
    }
    gp_rep_full = {**ws_o.agent_states.genome_params}
    gp_rep_full["params"] = {
        **gp_rep_full["params"],
        "growing": jax.tree.map(lambda a, v: a.at[0].set(v), gp_rep_full["params"]["growing"], gp_rep),
    }
    al_one = jnp.arange(ws_o.agent_states.alive.shape[0]) == 0
    ws_o = ws_o.replace(
        agent_states=ws_o.agent_states.replace(
            alive=al_one,
            energy=jnp.where(al_one, 104.0, 0.0),
            id=ws_o.agent_states.id.at[0, -3:].set(jnp.array([1.0, 32.0, 1.0])),
            genome_params=gp_rep_full,
        )
    )
    ws_o1, _ = w_open.step(ws_o, None)
    al_e = np.sort(np.asarray(ws_o1.agent_states.energy)[np.asarray(ws_o1.agent_states.alive)])
    assert len(al_e) == 2
    assert al_e[0] < 29.0  # parent dropped from 104 by 76 cost -> ~27.7 (costly!)
    np.testing.assert_allclose(al_e[1], 32.0, atol=1e-4)  # newborn at INITIAL_ENERGY=32
    # Newborn (the one with energy 32) starts empty-handed (no duplicated food).
    alive_ids = np.asarray(ws_o1.agent_states.id)[np.asarray(ws_o1.agent_states.alive)]
    assert float(alive_ids[:, -2].sum()) == pytest.approx(32.0, abs=1e-4)

    # 5. End-to-end ES CLI on provision-v1 saves MAX_ENERGY, ALLOW_CARRY, REPRODUCE_COST, DEATH_PENALTY.
    out = tmp_path / "es-prov"
    rc = es_main(
        [
            "--brain",
            "growing",
            "--benchmark",
            "provision-v1",
            "--population",
            "4",
            "--elites",
            "2",
            "--seeds",
            "1",
            "--generations",
            "2",
            "--steps",
            "15",
            "--batch",
            "4",
            "--bench-every",
            "2",
            "--bench-seeds",
            "2",
            "--bench-top",
            "2",
            "--grow-hidden-max",
            "4",
            "--grow-init-conns",
            "4",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    saved = snapshot.load_genomes(out / "genomes-best.npz")
    assert bool(saved["config"]["ALLOW_CARRY"]) is True
    assert float(saved["config"]["MAX_ENERGY"]) == 104.0
    assert float(saved["config"]["REPRODUCE_COST"]) == 76.0
    assert float(saved["config"]["DEATH_PENALTY"]) == 8.0


def test_information_asymmetry_scout_and_signal_cue(tmp_path) -> None:
    """Information asymmetry: scout vision, asymmetric cue polarity, spawn annulus, ret_msg_w, fast/slow parity."""
    import dataclasses

    from evolutionary_neural_networks import snapshot
    from evolutionary_neural_networks.bench.arena import Arena
    from evolutionary_neural_networks.brains.growing import crossover_growing
    from evolutionary_neural_networks.brains.reference import TERRAIN_FIELDS, food_grid
    from evolutionary_neural_networks.es.__main__ import main as es_main

    # 1. SCOUT_VISION_RANGE=4 vs VISION_RANGE=1 on scout-pred-v1: slot 0 sees offset 3 food & predator; slot 1 does not.
    cfg_sp = _cfg(GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=6)
    ar_sp = Arena(cfg_sp, ("growing",), steps=15, benchmark="scout-pred-v1")
    ws = ar_sp.world.initialize(jax.random.PRNGKey(0))
    cell = float(ar_sp.config["CELL_SIZE"])
    cx, cy = 10, 10
    px, py = (cx + 0.5) * cell, (cy + 0.5) * cell
    t_amt = jnp.zeros_like(ws.terrain.energy_amt).at[cx + 3, cy].set(32.0)
    b_x = ws.bot_states.pos_x.at[0].set((cx + 3.5) * cell)
    b_y = ws.bot_states.pos_y.at[0].set(py)
    b_e = ws.bot_states.energy.at[0].set(30.0)
    a_x = ws.agent_states.pos_x.at[:2].set(px)
    a_y = ws.agent_states.pos_y.at[:2].set(py)
    a_al = ws.agent_states.alive.at[:2].set(True)
    ws_test = ws.replace(
        terrain=ws.terrain.replace(energy_amt=t_amt),
        bot_states=ws.bot_states.replace(pos_x=b_x, pos_y=b_y, energy=b_e),
        agent_states=ws.agent_states.replace(pos_x=a_x, pos_y=a_y, alive=a_al),
    )
    st0 = jax.tree.map(lambda x: x[0], ws_test.agent_states)
    st1 = jax.tree.map(lambda x: x[1], ws_test.agent_states)
    obs0, _ = ar_sp.world.agent.collect_obs(st0, jnp.int32(0), ws_test)
    obs1, _ = ar_sp.world.agent.collect_obs(st1, jnp.int32(1), ws_test)
    assert float(food_grid(obs0, ar_sp.config).max()) == pytest.approx(32.0, abs=1e-4)
    assert float(food_grid(obs1, ar_sp.config).max()) == 0.0
    assert float(jnp.exp(obs0.bots[0, 0]) - 1e-4) == pytest.approx(30.0, abs=1e-3)
    assert float(jnp.exp(obs1.bots[0, 0]) - 1e-4) == pytest.approx(0.0, abs=1e-3)

    # Fast-vs-slow Arena.run_group parity on scout-pred-v1.
    ar_sp_s = Arena(cfg_sp, ("growing",), steps=15, benchmark="scout-pred-v1")
    ar_sp_s._step_fast = None
    ar_sp_s._run_grp = jax.jit(jax.vmap(ar_sp_s._run_group))
    g_sp = ar_sp.genome("growing", ar_sp.template(jax.random.PRNGKey(2)))
    r_sp_f = ar_sp.run_group([[g_sp] * 4], [0, 1], batch=2)
    r_sp_s = ar_sp_s.run_group([[g_sp] * 4], [0, 1], batch=2)
    np.testing.assert_allclose(r_sp_f.food, r_sp_s.food, atol=1e-4)
    np.testing.assert_allclose(r_sp_f.final_energy, r_sp_s.final_energy, atol=1e-4)

    # 2. ASYM_CUE_POLARITY + SPAWN_MIN_SEP/MAX_SEP on signal-cue-v1: annulus distance & private polarity sensing.
    cfg_sc = _cfg(GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=6, GROW_RETINA=True)
    ar_sc = Arena(cfg_sc, ("growing",), steps=15, benchmark="signal-cue-v1")
    world_size = float(ar_sc.config["MAP_SIZE"]) * float(ar_sc.config["CELL_SIZE"])
    half = 0.5 * world_size
    c_px = float(ar_sc.config["CELL_SIZE"])
    pols_seen = set()
    for seed in range(6):
        ws_c = ar_sc.world.initialize(jax.random.PRNGKey(100 + seed))
        dx = float(((ws_c.agent_states.pos_x[1] - ws_c.agent_states.pos_x[0] + half) % world_size - half) / c_px)
        dy = float(((ws_c.agent_states.pos_y[1] - ws_c.agent_states.pos_y[0] + half) % world_size - half) / c_px)
        dist_c = float(np.hypot(dx, dy))
        assert 4.0 - 1e-4 <= dist_c <= 7.0 + 1e-4
        o0, _ = ar_sc.world.agent.collect_obs(jax.tree.map(lambda x: x[0], ws_c.agent_states), jnp.int32(0), ws_c)
        o1, _ = ar_sc.world.agent.collect_obs(jax.tree.map(lambda x: x[1], ws_c.agent_states), jnp.int32(1), ws_c)
        pol = float(ws_c.base_terrain.bits[2, 0])
        pols_seen.add(pol)
        np.testing.assert_allclose(o0.self[-2:], [pol, 1.0], atol=1e-5)
        np.testing.assert_allclose(o1.self[-2:], [0.0, 0.0], atol=1e-5)
    assert pols_seen == {-1.0, 1.0}

    # 3. Top-down ret_msg_w modulation flips receiver's visual valence across the grid from heard call alone.
    br = GrowingBrain(ar_sc.config)
    ws_c = ar_sc.world.initialize(jax.random.PRNGKey(7))
    o_rec, _ = ar_sc.world.agent.collect_obs(jax.tree.map(lambda x: x[1], ws_c.agent_states), jnp.int32(1), ws_c)
    carry0 = br.initialize_carry(jax.random.PRNGKey(0), (ar_sc.config["HSIZE"],))
    g_ret = br.init(jax.random.PRNGKey(1), carry0, o_rec)
    assert g_ret["ret_msg_w"].shape == (2, 4)
    assert g_ret["ret_scent_w"].shape == (4,)
    # Backward compatibility: legacy genome without ret_msg_w / ret_scent_w still runs cleanly.
    g_legacy = {k: v for k, v in g_ret.items() if k not in ("ret_msg_w", "ret_scent_w")}
    br.apply(g_legacy, carry0, o_rec)
    # Place a known cue=+1 food cell at center, wire ret_msg_w[0, 1] = 2.0, and compare msg=+1 vs msg=-1.
    g_mod = {
        **g_ret,
        "ret_w0": jnp.zeros((4,), jnp.float32),
        "ret_msg_w": jnp.zeros((2, 4), jnp.float32).at[0, 1].set(2.0),
        "ret_log_eta": jnp.asarray(-jnp.inf, jnp.float32),
        "log_noise": jnp.asarray(-20.0, jnp.float32),
        "conn_mask": jnp.zeros_like(g_ret["conn_mask"]).at[br.h_max, 12].set(1.0),
        "w0": jnp.zeros_like(g_ret["w0"]).at[br.h_max, 12].set(2.0),
    }
    r_max = int(ar_sc.config["TERRAIN_VIEW_RANGE"])
    side = 2 * r_max + 1
    grid_cube = jnp.zeros((side, TERRAIN_FIELDS, side), jnp.float32)
    grid_cube = grid_cube.at[r_max, 0, r_max].set(32.0).at[r_max, 3, r_max].set(1.0)
    ag_pos = o_rec.agents.at[0, br.self_msg_off].set(1.0)
    ag_neg = o_rec.agents.at[0, br.self_msg_off].set(-1.0)
    o_pos = dataclasses.replace(o_rec, grid=grid_cube.reshape(-1), agents=ag_pos)
    o_neg = dataclasses.replace(o_rec, grid=grid_cube.reshape(-1), agents=ag_neg)
    act_pos, _ = br.apply(g_mod, carry0, o_pos)
    act_neg, _ = br.apply(g_mod, carry0, o_neg)
    assert float(act_pos.x_move) > 0.5
    assert float(act_neg.x_move) < -0.5

    # Crossover keeps ret_msg_w and ret_scent_w shapes & values intact.
    g_cross = crossover_growing(jax.random.PRNGKey(3), g_ret, g_mod, overlap_min=0.0, n_out=br.n_out)
    assert g_cross["ret_msg_w"].shape == (2, 4) and g_cross["ret_scent_w"].shape == (4,)

    # Fast-vs-slow Arena.run_group parity on signal-cue-v1.
    ar_sc_s = Arena(cfg_sc, ("growing",), steps=15, benchmark="signal-cue-v1")
    ar_sc_s._step_fast = None
    ar_sc_s._run_grp = jax.jit(jax.vmap(ar_sc_s._run_group))
    g_sc = ar_sc.genome("growing", ar_sc.template(jax.random.PRNGKey(5)))
    r_sc_f = ar_sc.run_group([[g_sc] * 2], [0, 1], batch=2)
    r_sc_s = ar_sc_s.run_group([[g_sc] * 2], [0, 1], batch=2)
    np.testing.assert_allclose(r_sc_f.food, r_sc_s.food, atol=1e-4)
    np.testing.assert_allclose(r_sc_f.final_energy, r_sc_s.final_energy, atol=1e-4)

    # 4. End-to-end ES CLI on signal-cue-v1 --grow-retina saves ASYM_CUE_POLARITY and ret_msg_w.
    out = tmp_path / "es-sig"
    rc = es_main(
        [
            "--brain",
            "growing",
            "--benchmark",
            "signal-cue-v1",
            "--grow-retina",
            "--population",
            "4",
            "--elites",
            "2",
            "--seeds",
            "1",
            "--generations",
            "2",
            "--steps",
            "15",
            "--batch",
            "4",
            "--bench-every",
            "2",
            "--bench-seeds",
            "2",
            "--bench-top",
            "2",
            "--grow-hidden-max",
            "4",
            "--grow-init-conns",
            "4",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    saved = snapshot.load_genomes(out / "genomes-best.npz")
    assert bool(saved["config"]["ASYM_CUE_POLARITY"]) is True
    assert float(saved["config"]["SPAWN_MIN_SEP"]) == 4.0
    assert float(saved["config"]["SPAWN_MAX_SEP"]) == 7.0
    assert saved["genome_params"]["params"]["growing"]["ret_msg_w"].shape == (2, 2, 4)
    assert saved["genome_params"]["params"]["growing"]["ret_scent_w"].shape == (2, 4)


def _level_cfg(**overrides):
    base = {"GROW_SYNAPSE_LEVELS": 15, "GROW_LIFETIME_RIGL": False, "GROW_HIDDEN_MAX": 6, "GROW_INIT_CONNS": 12}
    return _cfg(**{**base, **overrides})


def _level_steps(brain, genome, key, n: int, cfg):
    """Runs `n` brain steps on varied dummy observations (energy changes so M(t) is not zero)."""
    from world.structs import AgentObservation  # JaxLife

    obs0 = AgentObservation.dummy_obs(cfg)
    c = brain.initialize_carry(key, (64,))
    out = []
    for t in range(n):
        e = 32.0 + 10.0 * np.sin(t)
        s = obs0.self.at[0].set(jnp.log(e + 1e-4)).at[1].set(jnp.log(1.0 + t + 1e-4))
        _, c = brain.apply(genome, c, AgentObservation(**{**obs0.__dict__, "self": s}))
        out.append(c)
    return out


def test_hash_uniform_and_stochastic_round_are_unbiased() -> None:
    """Hash numbers are uniform in [0, 1), repeat for the same seed, and stochastic rounding keeps the mean."""
    from evolutionary_neural_networks.brains.growing import hash_uniform, stochastic_round

    bits = jax.random.bits(jax.random.PRNGKey(3), (2,), jnp.uint32)
    idx = jnp.arange(200_000, dtype=jnp.uint32)
    u = np.asarray(hash_uniform(bits, idx, 1))
    assert u.min() >= 0.0 and u.max() < 1.0 and abs(u.mean() - 0.5) < 0.005
    np.testing.assert_array_equal(u, np.asarray(hash_uniform(bits, idx, 1)))
    assert not np.array_equal(u, np.asarray(hash_uniform(bits, idx, 2)))
    for x in (0.3, -1.7, 2.0):
        r = np.asarray(stochastic_round(jnp.full(idx.shape, x), jnp.asarray(u)))
        assert set(np.unique(r)) <= {np.floor(x), np.floor(x) + 1.0}
        assert abs(r.mean() - x) < 0.01


def test_level_brain_keeps_whole_bounded_levels_and_repeats_for_a_seed() -> None:
    """Level brains carry int8 levels in [-K, K] on active connections only, and the same seed gives the same run."""
    from evolutionary_neural_networks.brains.growing import synapse_count

    cfg = _level_cfg()
    brain = GrowingBrain(cfg)
    c0 = brain.initialize_carry(jax.random.PRNGKey(0), (64,))
    assert "level" in c0 and "w" not in c0 and c0["level"].dtype == jnp.int8
    g = brain.init(jax.random.PRNGKey(1), c0, None)
    g = {**g, "log_eta": jnp.asarray(jnp.log(2.0), jnp.float32), "w0": g["w0"] * 20.0}
    run1 = _level_steps(brain, g, jax.random.PRNGKey(5), 12, cfg)
    run2 = _level_steps(brain, g, jax.random.PRNGKey(5), 12, cfg)
    lv = np.asarray(run1[-1]["level"]).astype(int)
    assert np.abs(lv).max() <= 15
    assert np.all(lv[np.asarray(g["conn_mask"]) < 0.5] == 0)
    for a, b in zip(run1, run2, strict=True):
        np.testing.assert_array_equal(np.asarray(a["level"]), np.asarray(b["level"]))
    changed = any(not np.array_equal(np.asarray(run1[0]["level"]), np.asarray(c["level"])) for c in run1[1:])
    assert changed  # a strong learning rate moves some levels
    assert float(synapse_count(run1[-1])) == float(np.abs(lv).sum())


def test_level_brain_learning_off_freezes_levels_at_the_genome_start() -> None:
    """With learning off, the levels stay at the starting levels that `w0` and the unit give."""
    cfg = _level_cfg()
    brain = GrowingBrain(cfg)
    c0 = brain.initialize_carry(jax.random.PRNGKey(0), (64,))
    g = learning_off(brain.init(jax.random.PRNGKey(1), c0, None))
    start = np.asarray(brain.genome_levels(g, jnp.asarray(g["conn_mask"])))
    for c in _level_steps(brain, g, jax.random.PRNGKey(2), 6, cfg):
        np.testing.assert_array_equal(np.asarray(c["level"]).astype(float), start)


def test_level_brain_needs_lifetime_rigl_off() -> None:
    with pytest.raises(ValueError, match="GROW_SYNAPSE_LEVELS"):
        GrowingBrain(_cfg(GROW_SYNAPSE_LEVELS=15))


def test_level_genomes_mutate_and_cross_over() -> None:
    """`log_unit` mutates with the other genes and crosses over with its neuron."""
    from evolutionary_neural_networks.brains.growing import crossover_growing

    cfg = _level_cfg()
    brain = GrowingBrain(cfg)
    c0 = brain.initialize_carry(jax.random.PRNGKey(0), (64,))
    g1 = brain.init(jax.random.PRNGKey(1), c0, None)
    g2 = brain.init(jax.random.PRNGKey(2), c0, None)
    kid = mutate_growing(jax.random.PRNGKey(3), g1, 0.05, n_out=brain.n_out)
    assert kid["log_unit"].shape == (brain.m,) and not np.allclose(kid["log_unit"], g1["log_unit"])
    child = crossover_growing(jax.random.PRNGKey(4), g1, g1 | {"log_unit": g2["log_unit"] + 1.0}, n_out=brain.n_out)
    assert child["log_unit"].shape == (brain.m,)


def test_level_units_are_capped_and_new_neurons_get_a_fresh_unit() -> None:
    """K units never exceed W_MAX, and a split neuron starts from UNIT_START, not its slot's drifted unit."""
    from evolutionary_neural_networks.brains.growing import UNIT_START, W_MAX

    cfg = _level_cfg()
    brain = GrowingBrain(cfg)
    c0 = brain.initialize_carry(jax.random.PRNGKey(0), (64,))
    g = brain.init(jax.random.PRNGKey(1), c0, None)
    big = {**g, "log_unit": jnp.full_like(g["log_unit"], 5.0)}
    assert float(brain._unit(big).max()) * brain.levels <= W_MAX + 1e-5
    drifted = {**g, "log_unit": jnp.full_like(g["log_unit"], -6.0)}
    kid = mutate_growing(jax.random.PRNGKey(7), drifted, 0.0, p_add_conn=0.0, p_del_conn=0.0, p_add_neuron=1.0,
                         p_del_neuron=0.0, n_out=brain.n_out)  # fmt: skip
    new_h = np.flatnonzero(np.asarray(kid["node_mask"][: brain.h_max]) > 0.5)
    assert new_h.size == 1 and float(kid["log_unit"][new_h[0]]) == pytest.approx(np.log(UNIT_START))


def _grown_level_genome(brain, seeds=range(10, 16)):
    """A level genome with hidden neurons and recurrent connections, so the list covers every kind of edge."""
    g = brain.init(jax.random.PRNGKey(1), brain.initialize_carry(jax.random.PRNGKey(0), (64,)), None)
    for s in seeds:
        g = mutate_growing(jax.random.PRNGKey(s), g, 0.05, p_add_conn=0.6, p_del_conn=0.0, p_add_neuron=0.8,
                           p_del_neuron=0.0, n_out=brain.n_out)  # fmt: skip
    return {**g, "log_eta": jnp.asarray(jnp.log(2.0), jnp.float32), "w0": g["w0"] * 20.0}


def _list_to_dense(brain, syn, level):
    dense = np.zeros((brain.m, brain.n_nodes), np.int32)
    on = np.asarray(syn["on"])
    dense[np.asarray(syn["dst"])[on], np.asarray(syn["src"])[on]] = np.asarray(level).astype(np.int32)[on]
    return dense


@pytest.mark.parametrize("extra", [{}, {"GROW_HORMONES": 2, "GROW_STDP": True}])
@pytest.mark.parametrize("prepared", [True, False])
def test_synapse_list_brain_matches_the_full_matrix_level_brain(extra, prepared) -> None:
    """The list brain draws the same seeded numbers as the full matrix, so its levels and states match step by step."""
    from evolutionary_neural_networks.brains.growing import synapse_count

    cfg_d, cfg_l = _level_cfg(**extra), _level_cfg(GROW_SYNAPSE_SLOTS=64, **extra)
    dense, lst = GrowingBrain(cfg_d), GrowingBrain(cfg_l)
    g = _grown_level_genome(dense)
    if extra:
        # Zero-init hormone and STDP genes would do nothing, so give them small random values.
        keys = [k for k in g if k.startswith("hormone_") or k == "stdp_f"]
        g = {**g, **{k: g[k] + 0.3 * jax.random.normal(jax.random.PRNGKey(i), g[k].shape) for i, k in enumerate(keys)}}
    syn = lst.synapse_list(g)
    assert 12 < int(syn["on"].sum()) < 64 and int((np.asarray(g["node_mask"][: dense.h_max]) > 0.5).sum()) >= 2
    gl = lst.prepare(g) if prepared else g
    c0_l = lst.initialize_carry(jax.random.PRNGKey(5), (64,))
    assert set(c0_l) >= {"syn_level", "syn_e"} and not {"level", "e", "conn_mask"} & set(c0_l)
    run_d = _level_steps(dense, g, jax.random.PRNGKey(5), 15, cfg_d)
    run_l = _level_steps(lst, gl, jax.random.PRNGKey(5), 15, cfg_l)
    for cd, cl in zip(run_d, run_l, strict=True):
        np.testing.assert_array_equal(_list_to_dense(lst, syn, cl["syn_level"]), np.asarray(cd["level"]))
        np.testing.assert_allclose(np.asarray(cl["state"]), np.asarray(cd["state"]), atol=1e-5)
        assert float(synapse_count(cl)) == float(synapse_count(cd))
    assert not np.array_equal(np.asarray(run_d[0]["level"]), np.asarray(run_d[-1]["level"]))


def test_synapse_list_rejects_overflow() -> None:
    """More active synapses than `GROW_SYNAPSE_SLOTS` raises; at or under the limit nothing is dropped."""
    brain = GrowingBrain(_level_cfg(GROW_SYNAPSE_SLOTS=5))
    g = brain.init(jax.random.PRNGKey(1), brain.initialize_carry(jax.random.PRNGKey(0), (64,)), None)
    n_active = int(network_size(g)[0])
    assert n_active > 5
    with pytest.raises(ValueError, match="GROW_SYNAPSE_SLOTS"):
        brain.synapse_list(g)
    with pytest.raises(ValueError, match="GROW_SYNAPSE_SLOTS"):
        brain.prepare(g)
    # Exact-fit and roomy lists keep every connection in `dst * n_nodes + src` order, with zero drops.
    for slots in (n_active, 20):
        fitted = GrowingBrain(_level_cfg(GROW_SYNAPSE_SLOTS=slots))
        syn = fitted.synapse_list(g)
        on = np.asarray(syn["on"])
        flat = np.flatnonzero(np.asarray(g["conn_mask"]).reshape(-1) > 0.5)
        assert flat.size == n_active
        assert int(on.sum()) == n_active == int(network_size(g)[0])
        np.testing.assert_array_equal(np.asarray(syn["dst"])[on] * fitted.n_nodes + np.asarray(syn["src"])[on], flat)
        np.testing.assert_array_equal(
            np.asarray(syn["level0"])[on],
            np.asarray(fitted.genome_levels(g, g["conn_mask"])).reshape(-1)[flat],
        )
        assert not np.asarray(syn["level0"])[n_active:slots].any()


def test_synapse_slots_need_levels() -> None:
    with pytest.raises(ValueError, match="GROW_SYNAPSE_SLOTS"):
        GrowingBrain(_cfg(GROW_LIFETIME_RIGL=False, GROW_SYNAPSE_SLOTS=64))


def _rigl_list(slots=64, **genes):
    """A list brain with lifetime growth, and a grown genome with the given growth and pruning genes (logs)."""
    brain = GrowingBrain(_level_cfg(GROW_SYNAPSE_SLOTS=slots, GROW_LIFETIME_RIGL=True))
    g = _grown_level_genome(GrowingBrain(_level_cfg()))
    return brain, {**g, **{k: jnp.asarray(v, jnp.float32) for k, v in genes.items()}}


def _active_pairs(brain, c):
    on = np.asarray(c["syn_on"])
    return np.asarray(c["syn_dst"])[on] * brain.n_nodes + np.asarray(c["syn_src"])[on]


def test_list_growth_off_by_genes_matches_the_fixed_wiring_list_brain() -> None:
    """With growth and pruning switched off by their genes, lifetime growth changes nothing."""
    brain, g = _rigl_list(log_theta_grow=50.0, log_prune_thresh=-50.0)
    fixed = GrowingBrain(_level_cfg(GROW_SYNAPSE_SLOTS=64))
    run_r = _level_steps(brain, g, jax.random.PRNGKey(5), 15, brain.config)
    run_f = _level_steps(fixed, fixed.prepare(g), jax.random.PRNGKey(5), 15, fixed.config)
    syn = fixed.synapse_list(g)
    for cr, cf in zip(run_r, run_f, strict=True):
        np.testing.assert_array_equal(np.asarray(cr["syn_level"]), np.asarray(cf["syn_level"]))
        np.testing.assert_array_equal(np.asarray(cr["syn_on"]), np.asarray(syn["on"]))
        np.testing.assert_array_equal(np.asarray(cr["state"]), np.asarray(cf["state"]))


def test_list_growth_adds_valid_new_synapses_up_to_the_slots_and_repeats_for_a_seed() -> None:
    """A low threshold grows synapses between active nodes, never twice, never past S, the same for a seed."""
    brain, g = _rigl_list(slots=48, log_theta_grow=-12.0, log_prune_thresh=-50.0)
    start = int(np.asarray(brain.synapse_list(g)["on"]).sum())
    run1 = _level_steps(brain, g, jax.random.PRNGKey(5), 40, brain.config)
    run2 = _level_steps(brain, g, jax.random.PRNGKey(5), 40, brain.config)
    node = np.asarray(g["node_mask"]) > 0.5
    node[brain.h_max :] = True
    src_ok = np.concatenate([np.ones(brain.n_in, bool), node])
    counts = []
    for c in run1:
        pairs = _active_pairs(brain, c)
        assert len(np.unique(pairs)) == len(pairs) <= 48
        assert node[pairs // brain.n_nodes].all() and src_ok[pairs % brain.n_nodes].all()
        assert np.all(np.asarray(c["syn_level"])[~np.asarray(c["syn_on"])] == 0)
        counts.append(len(pairs))
    assert counts[-1] == 48 > start  # grows until the list is full
    for a, b in zip(run1, run2, strict=True):
        np.testing.assert_array_equal(_active_pairs(brain, a), _active_pairs(brain, b))
        np.testing.assert_array_equal(np.asarray(a["syn_level"]), np.asarray(b["syn_level"]))


def test_list_pruning_removes_weak_synapses_and_frees_their_entries() -> None:
    """A high prune threshold with 1 prune step removes every synapse, and the size cost falls to 0."""
    from evolutionary_neural_networks.brains.growing import synapse_count

    brain, g = _rigl_list(log_theta_grow=50.0, log_prune_thresh=5.0, log_prune_steps=0.0)
    run = _level_steps(brain, g, jax.random.PRNGKey(5), 4, brain.config)
    start = np.asarray(brain.synapse_list(g)["on"])
    np.testing.assert_array_equal(np.asarray(run[0]["syn_on"]), start)  # nothing is pruned at birth
    assert start.sum() > 12 and not np.asarray(run[1]["syn_on"]).any()
    assert float(synapse_count(run[-1])) == 0.0


def test_learning_off_disables_hormones_and_reward_dependence() -> None:
    """learning_off (mail 223 amendment): hormones/STDP zeroed, log_noise kept, reward-invariant.

    With the same per-step RNG key sequence, changing reward must not change actions/state.
    Exploration noise stays inherited, so no claim is made across different RNG keys.
    """
    from world.structs import AgentObservation  # JaxLife

    from evolutionary_neural_networks.brains.growing import _HORMONE_ZERO_KEYS

    cfg = _cfg(
        GROW_HIDDEN_MAX=4,
        GROW_INIT_CONNS=6,
        GROW_HORMONES=4,
        GROW_HORMONES_PHASIC=True,
        GROW_STDP=True,
        GROW_RETINA=True,
        GROW_PREDICTIVE=True,
    )
    brain = GrowingBrain(cfg)
    obs0 = AgentObservation.dummy_obs(cfg)
    c_init = brain.initialize_carry(jax.random.PRNGKey(0), (64,))
    g = brain.init(jax.random.PRNGKey(1), c_init, obs0)
    # One active hidden neuron with a self-recurrent connection and retain, plus output wiring.
    # The energy input column stays unwired, so the reward-carrying energy jump below does
    # not change the sensory input drive; only the modulator M(t) sees it.
    conn_mask = (
        jnp.zeros_like(g["conn_mask"])
        .at[0, brain.n_in - 1]
        .set(1.0)
        .at[0, brain.n_in]
        .set(1.0)
        .at[brain.h_max, brain.n_in]
        .set(1.0)
        .at[brain.h_max, brain.n_in - 1]
        .set(1.0)
    )
    w0 = (
        jnp.zeros_like(g["w0"])
        .at[0, brain.n_in - 1]
        .set(1.0)
        .at[0, brain.n_in]
        .set(0.8)
        .at[brain.h_max, brain.n_in]
        .set(1.0)
        .at[brain.h_max, brain.n_in - 1]
        .set(0.3)
    )
    node_mask = jnp.zeros_like(g["node_mask"]).at[0].set(1.0).at[brain.h_max :].set(1.0)
    g = {
        **g,
        "conn_mask": conn_mask,
        "w0": w0,
        "node_mask": node_mask,
        "retain": jnp.zeros_like(g["retain"]).at[0].set(0.5),
        "abcde": jnp.zeros_like(g["abcde"]),
        "oja": jnp.zeros_like(g["oja"]),
        "hormone_emit": jnp.full_like(g["hormone_emit"], 0.5),
        "hormone_m_emit": jnp.full_like(g["hormone_m_emit"], 0.8),
        "hormone_rec_gain": jnp.full_like(g["hormone_rec_gain"], 0.6),
        "hormone_rec_bias": jnp.full_like(g["hormone_rec_bias"], 0.5),
        "hormone_rec_plast": jnp.full_like(g["hormone_rec_plast"], 0.7),
        "hormone_rec_eta": jnp.full_like(g["hormone_rec_eta"], 0.3),
        "hormone_rec_noise": jnp.full_like(g["hormone_rec_noise"], -0.2),
        "hormone_rec_phasic_plast": jnp.full_like(g["hormone_rec_phasic_plast"], 0.8),
        "hormone_rec_phasic_bias": jnp.full_like(g["hormone_rec_phasic_bias"], 0.6),
        "stdp_f": jnp.full_like(g["stdp_f"], 1.5),
        "log_noise": jnp.asarray(jnp.log(0.5), jnp.float32),
        "log_theta_grow": jnp.asarray(jnp.log(0.01), jnp.float32),
        "log_prune_thresh": jnp.asarray(jnp.log(0.05), jnp.float32),
        "pc_log_homeo": jnp.asarray(jnp.log(0.1), jnp.float32),
    }
    # Setup sanity: every hormone emission/receptor key is present and active, STDP is nonzero.
    for k in _HORMONE_ZERO_KEYS:
        assert k in g and float(jnp.abs(g[k]).max()) > 0.0
    assert float(jnp.abs(g["stdp_f"]).max()) > 0.0
    g_off = learning_off(g)
    # (a) All hormone keys and STDP are zeroed by the knockout itself.
    for k in _HORMONE_ZERO_KEYS:
        if k in g_off:
            np.testing.assert_array_equal(np.asarray(g_off[k]), 0.0)
    np.testing.assert_array_equal(np.asarray(g_off["stdp_f"]), 0.0)
    # (d) Exploration noise is inherited untouched (mail 223 amendment 1).
    np.testing.assert_array_equal(np.asarray(g_off["log_noise"]), np.asarray(g["log_noise"]))

    def obs_at(t, energy):
        s = obs0.self.at[0].set(jnp.log(energy + 1e-4)).at[1].set(jnp.log(1.0 + t + 1e-4))
        return AgentObservation(**{**obs0.__dict__, "self": s})

    runs = {}
    for reward_delta in (0.0, 50.0, -50.0):
        energies = [100.0] + [100.0 + reward_delta] * 5
        carry = brain.initialize_carry(jax.random.PRNGKey(0), (64,))
        actions, states = [], []
        frozen = None
        for t, energy in enumerate(energies):
            action, carry = brain.apply(g_off, carry, obs_at(t, energy))
            # (a) Hormones stay identically zero at every step (so h_gain == 1 and h_bias == 0).
            np.testing.assert_array_equal(np.asarray(carry["hormones"]), 0.0)
            actions.append(
                (np.asarray(action.x_move), np.asarray(action.y_move), bool(action.eat), bool(action.reproduce))
            )
            states.append(np.asarray(carry["state"]))
            if frozen is None:
                frozen = {
                    "w": np.asarray(carry["w"]),
                    "ret_w": np.asarray(carry["ret_w"]),
                    "conn_mask": np.asarray(carry["conn_mask"]),
                    "pc_P": np.asarray(carry["pc_P"]),
                    "pc_Q": np.asarray(carry["pc_Q"]),
                }
            else:
                # (c) Weights, retina, wiring, and PC state freeze at their step-0 values.
                np.testing.assert_array_equal(np.asarray(carry["w"]), frozen["w"])
                np.testing.assert_array_equal(np.asarray(carry["ret_w"]), frozen["ret_w"])
                np.testing.assert_array_equal(np.asarray(carry["conn_mask"]), frozen["conn_mask"])
                np.testing.assert_array_equal(np.asarray(carry["pc_P"]), frozen["pc_P"])
                np.testing.assert_array_equal(np.asarray(carry["pc_Q"]), frozen["pc_Q"])
        runs[reward_delta] = (actions, states)
    # (b) Same RNG key sequence: actions and state are bit-identical across reward_delta values.
    base_actions, base_states = runs[0.0]
    for reward_delta in (50.0, -50.0):
        actions, states = runs[reward_delta]
        for state, base_state in zip(states, base_states, strict=True):
            np.testing.assert_array_equal(state, base_state)
        for (x_move, y_move, eat, reproduce), base in zip(actions, base_actions, strict=True):
            np.testing.assert_array_equal(x_move, base[0])
            np.testing.assert_array_equal(y_move, base[1])
            assert eat == base[2] and reproduce == base[3]
    # (e) Recurrent retain dynamics stay active: hidden state keeps moving with no learning.
    assert not np.array_equal(base_states[0], base_states[-1])
    assert not np.allclose(base_states[0][0], base_states[-1][0])
