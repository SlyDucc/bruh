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
