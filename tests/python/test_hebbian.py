"""The Hebbian brain: zero weights at birth, the learning rule, and its place in worlds and the arena."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")

from world.structs import AgentObservation  # noqa: E402

from evolutionary_neural_networks.brains.hebbian import (  # noqa: E402
    RETAIN_MAX,
    HebbianBrain,
    learning_off,
    memory_off,
    upgrade_carry,
    upgrade_genome,
)
from evolutionary_neural_networks.world.config import food_world_config  # noqa: E402
from evolutionary_neural_networks.world.setup import build_world  # noqa: E402


def _brain():
    return HebbianBrain(food_world_config(num_agents=16, map_size=16, seed=0))


def _obs(brain, energy, food_at=None):
    obs = AgentObservation.dummy_obs(brain.config)
    side = 2 * brain.config["TERRAIN_VIEW_RANGE"] + 1
    grid = np.zeros((side, 7, side), np.float32)
    if food_at is not None:
        grid[food_at[0], 0, food_at[1]] = 32.0
    self_obs = obs.self.at[0].set(jnp.log(energy + 1e-4))
    return AgentObservation(jnp.asarray(grid.reshape(-1)), obs.agents, obs.bots, self_obs)  # a field is named self


def _genome(brain, b=0.0, e=0.0, noise=1e-6, trace=0.0, eta=0.1):
    """A rule with only the B and E terms, no decay, a chosen trace and noise, no memory, and zero starting weights."""
    g = {**brain.init(jax.random.PRNGKey(0), None, None), **memory_off(brain.hidden)}
    g["w1_0"], g["w2_0"] = jnp.zeros_like(g["w1_0"]), jnp.zeros_like(g["w2_0"])
    for layer in ("l1", "l2"):
        n = g[layer]["abcde"].shape[1]
        g[layer] = {
            "abcde": jnp.stack([jnp.zeros(n), jnp.full(n, b), jnp.zeros(n), jnp.zeros(n), jnp.full(n, e)]),
            "log_eta": jnp.log(eta),
            "logit_trace": jnp.asarray(-30.0 if trace == 0.0 else np.log(trace / (1 - trace))),
            "log_decay": jnp.asarray(-80.0),
            "log_noise": jnp.log(noise),
        }
    return g


def test_genome_is_small_and_weights_start_at_zero() -> None:
    brain = _brain()
    carry = brain.initialize_carry(jax.random.PRNGKey(1), (64,))
    genome = brain.init(jax.random.PRNGKey(2), carry, None)
    rule = sum(x.size for k, x in genome.items() if k not in ("w1_0", "w2_0") for x in jax.tree.leaves(x))
    assert rule < 500  # about 190 for the rule, 200 for the memory
    assert genome["w1_0"].shape == (brain.hidden, brain.n_in) and genome["w2_0"].shape == (brain.n_out, brain.hidden)
    assert not np.any(np.asarray(carry["w1"])) and not np.any(np.asarray(carry["w2"]))
    assert not np.any(np.asarray(carry["wr"])) and not np.any(np.asarray(carry["h"]))


def test_no_learning_when_energy_changes_as_expected() -> None:
    """Energy that falls by exactly the cost of living (the starting baseline) gives M = 0."""
    brain = _brain()
    g, carry = _genome(brain, b=1.0), brain.initialize_carry(jax.random.PRNGKey(1), (64,))
    for k in range(3):
        _, carry = brain.apply(g, carry, _obs(brain, 30.0 - 0.25 * k, food_at=(4, 5)))
    assert np.allclose(np.asarray(carry["w1"]), 0.0, atol=1e-5)  # the trace builds up, but M stays 0


def test_more_energy_strengthens_the_inputs_that_were_active() -> None:
    """B term: after a step with food in view, a rise in energy strengthens the weights from that input."""
    brain = _brain()
    g, carry = _genome(brain, b=1.0), brain.initialize_carry(jax.random.PRNGKey(1), (64,))
    _, carry = brain.apply(g, carry, _obs(brain, 30.0, food_at=(4, 5)))  # first step: M = 0, trace = B pre
    _, carry = brain.apply(g, carry, _obs(brain, 36.0))  # it ate: about +6 in one step, M > 0
    w1 = np.asarray(carry["w1"])
    food_input = 4 * 9 + 5
    assert np.all(w1[:, food_input] > 0)  # the input that was on grew for every hidden neuron
    assert np.allclose(np.delete(w1, [food_input, w1.shape[1] - 2, w1.shape[1] - 1], axis=1), 0.0)
    # Less energy weakens it instead.
    carry2 = brain.initialize_carry(jax.random.PRNGKey(1), (64,))
    _, carry2 = brain.apply(g, carry2, _obs(brain, 30.0, food_at=(4, 5)))
    _, carry2 = brain.apply(g, carry2, _obs(brain, 10.0))
    assert np.all(np.asarray(carry2["w1"])[:, food_input] < 0)


def test_a_birth_is_a_reward_and_its_cost_is_not_a_loss() -> None:
    """After a birth, M = +1 even though the parent lost the birth cost; a failed request is no birth."""
    brain = _brain()
    c = brain.config
    g = _genome(brain, b=1.0)

    def after_request(energy_before):
        carry = brain.initialize_carry(jax.random.PRNGKey(1), (64,))
        _, carry = brain.apply(g, carry, _obs(brain, energy_before, food_at=(4, 5)))
        paid = c["REPRODUCE_COST"] if energy_before >= c["REPRODUCE_THRESHOLD"] else 0.0
        obs = _obs(brain, energy_before - paid)
        obs = AgentObservation(obs.grid, obs.agents, obs.bots, obs.self.at[4 + 5].set(1.0))  # it asked to reproduce
        _, after = brain.apply(g, carry, obs)
        return carry, after

    food_input = 4 * 9 + 5
    carry, after = after_request(c["REPRODUCE_THRESHOLD"] + 4.0)
    w = np.asarray(after["w1"])[:, food_input]
    np.testing.assert_allclose(w, 0.1 * 1.0 * np.asarray(carry["e1"])[:, food_input], rtol=1e-5)  # eta * M(=1) * e
    assert np.all(w > 0) and float(after["baseline"]) == float(carry["baseline"])
    _, failed = after_request(c["REPRODUCE_THRESHOLD"] - 4.0)  # no child, no cost: energy unchanged
    assert np.all(np.abs(np.asarray(failed["w1"])[:, food_input]) < np.abs(w).min() / 10)


def test_node_perturbation_reinforces_the_noise_that_paid() -> None:
    """E term: after positive M, each weight moves in the direction of the noise its neuron had."""
    brain = _brain()
    g, carry = _genome(brain, e=1.0, noise=0.5), brain.initialize_carry(jax.random.PRNGKey(3), (64,))
    _, carry1 = brain.apply(g, carry, _obs(brain, 30.0, food_at=(2, 2)))
    _, carry2 = brain.apply(g, carry1, _obs(brain, 36.0))
    bias = brain.n_in - 1
    noise_sign = np.sign(np.asarray(carry1["e1"])[:, bias])  # e1[:, bias] = E * noise * 1
    assert np.all(np.sign(np.asarray(carry2["w1"])[:, bias]) == noise_sign)


def test_newborn_starts_with_its_genome_weights() -> None:
    """On its first step an agent acts with the genome's starting weights; later steps keep the learned ones."""
    brain = _brain()
    g = _genome(brain, noise=1e-6)
    w1_0 = jnp.zeros_like(g["w1_0"]).at[:, -1].set(2.0)  # every hidden neuron gets a strong bias
    w2_0 = jnp.zeros_like(g["w2_0"]).at[0].set(1.0)  # x_move follows the hidden layer
    g = {**g, "w1_0": w1_0, "w2_0": w2_0}
    carry = brain.initialize_carry(jax.random.PRNGKey(1), (64,))
    assert not np.any(np.asarray(carry["w1"]))  # a newborn's state is still empty
    action, carry = brain.apply(g, carry, _obs(brain, 30.0))
    np.testing.assert_allclose(np.asarray(carry["w1"]), np.asarray(w1_0), atol=1e-6)  # no decay in _genome
    np.testing.assert_allclose(np.asarray(carry["h"]), np.tanh(2.0), atol=1e-4)
    assert float(action.x_move) > 0.5
    g2 = {**g, "w1_0": -w1_0}
    _, carry2 = brain.apply(g2, carry, _obs(brain, 29.75))
    np.testing.assert_allclose(np.asarray(carry2["w1"]), np.asarray(w1_0), atol=1e-6)  # started: genome ignored


def test_learning_off_keeps_the_starting_weights() -> None:
    """With learning off, the weights stay at the genome's starting weights even when energy changes a lot."""
    brain = _brain()
    g = brain.init(jax.random.PRNGKey(3), None, None)  # a fresh genome: learning, decay, and memory on
    off = learning_off(g)
    carry = brain.initialize_carry(jax.random.PRNGKey(1), (64,))
    for energy, food in ((30.0, (4, 5)), (40.0, None), (20.0, (1, 1)), (35.0, None)):
        _, carry = brain.apply(off, carry, _obs(brain, energy, food_at=food))
    np.testing.assert_allclose(np.asarray(carry["w1"]), np.clip(np.asarray(g["w1_0"]), -4, 4), atol=1e-6)
    np.testing.assert_allclose(np.asarray(carry["w2"]), np.clip(np.asarray(g["w2_0"]), -4, 4), atol=1e-6)
    assert not np.any(np.asarray(carry["wr"]))
    on = brain.initialize_carry(jax.random.PRNGKey(1), (64,))
    for energy, food in ((30.0, (4, 5)), (40.0, None)):
        _, on = brain.apply(g, on, _obs(brain, energy, food_at=food))
    assert not np.allclose(np.asarray(on["w1"]), np.asarray(carry["w1"]))  # with learning on, they change


def test_water_is_minus_one_in_the_food_inputs() -> None:
    from evolutionary_neural_networks.world.config import WATER_MOVE_COST

    config = food_world_config(food={"WATER_BODIES": 2}, num_agents=16, map_size=16, seed=0)
    brain = HebbianBrain(config)
    obs = _obs(brain, 30.0, food_at=(4, 5))
    side = 2 * config["TERRAIN_VIEW_RANGE"] + 1
    grid = np.asarray(obs.grid).reshape(side, 7, side).copy()
    grid[:, 1, :] = 1.0
    grid[2, 1, 3] = WATER_MOVE_COST
    obs = obs.replace(grid=jnp.asarray(grid.reshape(-1))) if hasattr(obs, "replace") else obs._replace(
        grid=jnp.asarray(grid.reshape(-1)))  # fmt: skip
    x = np.asarray(brain.inputs(obs))
    assert x.shape == (side * side + 2,)  # the genome size does not change
    assert x[2 * side + 3] == -1.0 and x[4 * side + 5] > 0
    assert np.sum(x[: side * side] < 0) == 1
    dry = np.asarray(_brain().inputs(obs))  # a world without water: move_cost is not read
    assert dry[2 * side + 3] == 0.0


def test_oja_term_shrinks_the_weights_of_active_neurons() -> None:
    """With no Hebbian terms and no decay, only the Oja term changes the weights: the larger the output, the more."""
    brain = _brain()
    g = _genome(brain, noise=1e-6)
    w1_0 = jnp.zeros_like(g["w1_0"]).at[:, -1].set(2.0)  # every hidden neuron gets a strong bias: h near 1
    w2_0 = jnp.zeros_like(g["w2_0"]).at[0].set(1.0)
    g = {**g, "w1_0": w1_0, "w2_0": w2_0}
    with_oja = {**g, "l1": {**g["l1"], "oja": jnp.full((brain.hidden,), 1.0)},
                "l2": {**g["l2"], "oja": jnp.full((brain.n_out,), 1.0)}}  # fmt: skip
    carry = brain.initialize_carry(jax.random.PRNGKey(1), (64,))
    _, plain = brain.apply({**g, "l1": {**g["l1"], "oja": jnp.zeros(brain.hidden)}}, carry, _obs(brain, 30.0))
    np.testing.assert_allclose(np.asarray(plain["w1"]), np.asarray(w1_0), atol=1e-6)  # oja 0: unchanged
    _, shrunk = brain.apply(with_oja, carry, _obs(brain, 30.0))
    h = np.asarray(shrunk["h"])
    expected = 2.0 * (1.0 - 0.1 * h**2)  # eta 0.1 in _genome
    np.testing.assert_allclose(np.asarray(shrunk["w1"])[:, -1], expected, rtol=1e-5)
    assert np.all(np.asarray(shrunk["w1"])[:, -1] < 2.0)


def test_genomes_without_oja_get_it_off_and_act_as_before() -> None:
    brain = _brain()
    g = brain.init(jax.random.PRNGKey(5), None, None)
    old = {k: ({kk: vv for kk, vv in v.items() if kk != "oja"} if isinstance(v, dict) else v) for k, v in g.items()}
    up = upgrade_genome(old, n_in=brain.n_in)
    for layer in ("l1", "l2", "lr"):
        assert np.all(np.asarray(up[layer]["oja"]) == 0.0)
        assert np.all(np.asarray(g[layer]["oja"]) > 0.0)  # fresh genomes start with it on
    carry = brain.initialize_carry(jax.random.PRNGKey(1), (64,))
    a_old, c_old = brain.apply(old, carry, _obs(brain, 30.0, food_at=(4, 5)))
    a_up, c_up = brain.apply(up, carry, _obs(brain, 30.0, food_at=(4, 5)))
    for k in ("w1", "w2", "wr", "h"):
        np.testing.assert_array_equal(np.asarray(c_old[k]), np.asarray(c_up[k]))


def test_memory_off_is_the_feedforward_brain() -> None:
    """With memory_off genes, wr stays 0 and the last hidden output has no effect on the next step."""
    brain = _brain()
    g = _genome(brain, b=1.0, e=1.0, noise=0.3, trace=0.5)
    carry = brain.initialize_carry(jax.random.PRNGKey(1), (64,))
    for k in range(5):
        _, carry = brain.apply(g, carry, _obs(brain, 30.0 + 3 * k, food_at=(k, 4)))
    assert not np.any(np.asarray(carry["wr"])) and np.any(np.asarray(carry["h"]))
    obs = _obs(brain, 40.0, food_at=(1, 1))
    _, a = brain.apply(g, carry, obs)
    _, b = brain.apply(g, {**carry, "h": jnp.zeros_like(carry["h"])}, obs)
    np.testing.assert_array_equal(np.asarray(a["h"]), np.asarray(b["h"]))


def test_leaky_neurons_keep_part_of_their_last_output() -> None:
    brain = _brain()
    g = {**_genome(brain, noise=1e-6), "retain": jnp.full((brain.hidden,), 0.8)}
    carry = brain.initialize_carry(jax.random.PRNGKey(1), (64,))
    carry = {**carry, "h": jnp.full((brain.hidden,), 0.5)}  # weights 0, so tanh(...) is about 0
    _, carry = brain.apply(g, carry, _obs(brain, 30.0))
    np.testing.assert_allclose(np.asarray(carry["h"]), 0.4, atol=1e-5)
    g = {**g, "retain": jnp.full((brain.hidden,), 5.0)}
    _, after = brain.apply(g, carry, _obs(brain, 30.0))
    np.testing.assert_allclose(np.asarray(after["h"]), RETAIN_MAX * 0.4, atol=1e-5)  # clipped


def test_recurrent_weights_learn_with_their_own_rule() -> None:
    """B term of the recurrent rule: after a rise in energy, weights from hidden neurons that were active grow."""
    brain = _brain()
    g = _genome(brain, noise=1e-6)
    g = {**g, "lr": {**g["lr"], "abcde": g["lr"]["abcde"].at[1].set(1.0)}}  # B = 1 for every hidden neuron
    carry = brain.initialize_carry(jax.random.PRNGKey(1), (64,))
    carry = {**carry, "h": jnp.zeros((brain.hidden,)).at[3].set(0.9)}
    _, carry = brain.apply(g, carry, _obs(brain, 30.0))  # first step: M = 0; the trace is B h_prev
    _, carry = brain.apply(g, carry, _obs(brain, 36.0))  # it ate, M > 0
    wr = np.asarray(carry["wr"])
    assert np.all(wr[:, 3] > 0) and np.allclose(np.delete(wr, 3, axis=1), 0.0)


def test_upgrade_adds_memory_that_does_nothing() -> None:
    brain = _brain()
    genome = brain.init(jax.random.PRNGKey(2), None, None)
    old = {"l1": genome["l1"], "l2": genome["l2"]}
    batch = jax.tree.map(lambda x: jnp.stack([x, x, x]), old)
    up = upgrade_genome(batch, n_in=brain.n_in)
    assert up["retain"].shape == (3, brain.hidden) and up["lr"]["abcde"].shape == (3, 5, brain.hidden)
    assert not np.any(np.asarray(up["retain"])) and not np.any(np.asarray(up["lr"]["abcde"]))
    assert up["w1_0"].shape == (3, brain.hidden, brain.n_in) and not np.any(np.asarray(up["w1_0"]))
    assert not np.any(np.asarray(up["w2_0"])) and up["w2_0"].shape == (3, brain.n_out, brain.hidden)
    np.testing.assert_array_equal(upgrade_genome(genome)["w1_0"], genome["w1_0"])  # already complete: unchanged
    with pytest.raises(ValueError, match="n_in"):
        upgrade_genome(old)
    carry = brain.initialize_carry(jax.random.PRNGKey(1), (64,))
    old_carry = jax.tree.map(
        lambda x: jnp.stack([x, x]), {k: v for k, v in carry.items() if k not in ("wr", "er", "h")}
    )
    new_carry = upgrade_carry(old_carry)
    assert new_carry["wr"].shape == (2, brain.hidden, brain.hidden) and new_carry["h"].shape == (2, brain.hidden)


def _run(shares, steps=60):
    from evolutionary_neural_networks.world import stepper

    config = food_world_config(food={"FOOD_SPAWN_PER_STEP": 4}, num_agents=16, map_size=16, seed=0)
    world = build_world(config, food=True, shares=shares)
    ws = stepper.make_init(world)(jax.random.PRNGKey(0))
    return jax.jit(lambda s: jax.lax.fori_loop(0, steps, lambda _, s: world.step(s, None)[0], s))(ws)


def test_hebbian_agents_learn_in_the_world() -> None:
    a = _run({"hebbian": 1.0}).agent_states
    alive = np.asarray(a.alive)
    w1 = np.asarray(a.hidden_state_params["hebbian"]["w1"])
    assert alive.any() and np.all(np.isfinite(w1))
    assert np.abs(w1[alive]).max() > 0  # their weights moved away from zero during life


def test_every_newborn_starts_from_zero() -> None:
    """At every step, children and random agents start with zero weights and no energy seen."""
    from evolutionary_neural_networks.world import stepper

    food = {"FOOD_SPAWN_PER_STEP": 4, "REPRODUCE_THRESHOLD": 40.0, "REPRODUCE_COST": 36.0}  # births come soon
    config = food_world_config(food=food, num_agents=16, map_size=16, seed=0)
    world = build_world(config, food=True, shares={"hebbian": 1.0})

    def body(s, _):
        s, _ = world.step(s, None)
        a, carry = s.agent_states, s.agent_states.hidden_state_params["hebbian"]
        newborn = a.alive & (a.age == 0)
        w = jnp.abs(carry["w1"]).max(axis=(1, 2)) + carry["started"]
        return s, (newborn.sum(), jnp.where(newborn, w, 0.0).max())

    ws = stepper.make_init(world)(jax.random.PRNGKey(0))
    _, (born, worst) = jax.jit(lambda s: jax.lax.scan(body, s, None, 300))(ws)
    assert int(born.sum()) > 0 and float(worst.max()) == 0.0


def test_old_snapshot_loads_with_memory_off(tmp_path) -> None:
    """A snapshot saved before the memory existed gets memory_off genes and an empty memory, and still runs."""
    from evolutionary_neural_networks import snapshot
    from evolutionary_neural_networks.world import stepper

    config = food_world_config(food={"FOOD_SPAWN_PER_STEP": 4}, num_agents=16, map_size=16, seed=0)
    world = build_world(config, food=True, shares={"hebbian": 1.0})
    ws = stepper.make_init(world)(jax.random.PRNGKey(0))
    a = ws.agent_states
    genome = a.genome_params
    old_params = {k: v for k, v in genome["params"]["hebbian"].items() if k in ("l1", "l2")}  # rule only
    old_carry = {k: v for k, v in a.hidden_state_params["hebbian"].items() if k not in ("wr", "er", "h")}
    a = a.replace(
        genome_params={**genome, "params": {"hebbian": old_params}}, hidden_state_params={"hebbian": old_carry}
    )
    path = snapshot.save(tmp_path / "old.pkl", config, ["hebbian"], ws.replace(agent_states=a), {}, {"hebbian": 1})
    loaded = snapshot.load(path)["world_state"]
    params = loaded.agent_states.genome_params["params"]["hebbian"]
    assert not np.any(params["retain"]) and not np.any(params["lr"]["abcde"])
    assert not np.any(params["w1_0"]) and not np.any(params["w2_0"])
    assert jax.tree.structure(loaded) == jax.tree.structure(jax.device_get(ws))
    stepped = jax.jit(lambda s: jax.lax.fori_loop(0, 20, lambda _, s: world.step(s, None)[0], s))(loaded)
    assert np.all(np.isfinite(np.asarray(stepped.agent_states.energy)))


def test_hebbian_and_lstm_share_a_world() -> None:
    a = _run({"lstm": 0.5, "hebbian": 0.5}).agent_states
    assert all(np.all(np.isfinite(np.asarray(x))) for x in jax.tree.leaves(a.hidden_state_params["hebbian"]))


def test_arena_scores_a_hebbian_genome() -> None:
    from evolutionary_neural_networks.bench.arena import Arena

    arena = Arena(food_world_config(num_agents=16, map_size=16), ("hebbian",), steps=50)
    template = arena.template(jax.random.PRNGKey(0))
    res = arena.run([arena.genome("hebbian", template)], seeds=[0, 1], batch=2)
    assert np.all(np.isfinite(res.food)) and np.all(np.isfinite(res.final_energy))  # it runs; no score claimed


def test_hebbian_inputs_encode_cues_as_plus_and_minus() -> None:
    """With FOOD_CUES, Type A cells enter as +food/food_max and Type B cells enter as -food/food_max."""
    config = food_world_config(food={"FOOD_CUES": True, "FOOD_PATCHES": 0}, num_agents=16, map_size=16, seed=0)
    world = build_world(config, food=True, shares={"hebbian": 1.0})
    ws = world.initialize(jax.random.PRNGKey(0))
    c = world.agent.config
    a = jax.tree.map(lambda x: x[0], ws.agent_states)
    cx, cy = int(a.pos_x // c["CELL_SIZE"]), int(a.pos_y // c["CELL_SIZE"])
    e = jnp.zeros_like(ws.terrain.energy_amt).at[(cx + 1) % 16, cy].set(32.0).at[(cx - 1) % 16, cy].set(32.0)
    g = jnp.zeros_like(ws.terrain.energy_gain).at[(cx + 1) % 16, cy].set(1.0).at[(cx - 1) % 16, cy].set(2.0)
    ws2 = ws.replace(terrain=ws.terrain.replace(energy_amt=e, energy_gain=g))
    obs, _ = world.agent.collect_obs(a, 0, ws2)
    brain = world.agent.network.brains["hebbian"]
    inp = np.asarray(brain.inputs(obs))
    r = c["TERRAIN_VIEW_RANGE"]
    side = 2 * r + 1
    grid = inp[: side * side].reshape(side, side)
    assert len(inp) == side * side + 2
    assert grid[r, r + 1] == pytest.approx(0.5) and grid[r, r - 1] == pytest.approx(-0.5)
    assert grid[r, r] == 0.0


def test_hebbian_inputs_encode_random_cue_colours() -> None:
    """With FOOD_CUE_RANDOM, cells enter as colour * food / food_max and keep the 83-input shape."""
    config = food_world_config(
        food={"FOOD_CUES": True, "FOOD_CUE_RANDOM": True, "FOOD_PATCHES": 0}, num_agents=16, map_size=16, seed=0
    )
    world = build_world(config, food=True, shares={"hebbian": 1.0})
    ws = world.initialize(jax.random.PRNGKey(0))
    c = world.agent.config
    a = jax.tree.map(lambda x: x[0], ws.agent_states)
    cx, cy = int(a.pos_x // c["CELL_SIZE"]), int(a.pos_y // c["CELL_SIZE"])
    c_a, c_b = 0.8, -0.4
    e = jnp.zeros_like(ws.terrain.energy_amt).at[(cx + 1) % 16, cy].set(32.0).at[(cx - 1) % 16, cy].set(32.0)
    g = (
        jnp.zeros_like(ws.terrain.energy_gain)
        .at[(cx + 1) % 16, cy]
        .set(1.0 + 0.5 * c_a)
        .at[(cx - 1) % 16, cy]
        .set(1.0 + 0.5 * c_b)
    )
    ws2 = ws.replace(terrain=ws.terrain.replace(energy_amt=e, energy_gain=g))
    obs, _ = world.agent.collect_obs(a, 0, ws2)
    inp = np.asarray(world.agent.network.brains["hebbian"].inputs(obs))
    r = c["TERRAIN_VIEW_RANGE"]
    side = 2 * r + 1
    grid = inp[: side * side].reshape(side, side)
    assert len(inp) == side * side + 2
    assert grid[r, r + 1] == pytest.approx(0.5 * c_a, abs=1e-5)
    assert grid[r, r - 1] == pytest.approx(0.5 * c_b, abs=1e-5)
    assert grid[r, r] == 0.0
