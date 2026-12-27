"""Check world initialization, feedback, living bodies, resets and deterministic rollouts."""

from dataclasses import replace

import pytest
import torch
from _schedule_helpers import _assert_same_tree

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.io import BrainObs
from evolutionary_neural_networks.scenarios.world import (
    WorldConfig,
    act_step,
    alive_means,
    food_energy_gain,
    init_world,
    reset_bodies,
    resolve_step,
    run_steps,
    settle_step,
)
from evolutionary_neural_networks.sim_adapter.agents.bodies import is_passable
from evolutionary_neural_networks.sim_adapter.cells import Config, initial_cells
from evolutionary_neural_networks.sim_adapter.step import pass_rates_for_ticks, run_ticks
from evolutionary_neural_networks.tensors import tree_leaves, tree_map, tree_stack

pytestmark = pytest.mark.xdist_group("worldstep")

CFG = WorldConfig(grid=Config(8, 8, 8), max_agents=2, physics_ticks=1)


@pytest.fixture(scope="module")
def genomes(canonical_brain):
    obs = BrainObs.zeros(canonical_brain.config)
    carry = canonical_brain.initialize_carry(rng.key(1), None)
    genome = canonical_brain.init(rng.key(2), carry, obs)
    return tree_stack([genome, genome])


def test_init_world_defaults(chem, canonical_brain) -> None:
    assert canonical_brain.n_out == 13
    state = init_world(CFG, chem, canonical_brain, rng.key(0))
    pos = state.bodies.pos
    assert pos.tolist() == [[1, 1, 1], [6, 1, 6]]
    assert is_passable(state.cells.material[pos.unbind(-1)], chem).all()
    assert state.bodies.alive.all() and state.bodies.grounded.all()
    alone = init_world(replace(CFG, max_agents=1), chem, canonical_brain, rng.key(0))
    assert alone.bodies.pos.tolist() == [[4, 1, 1]]
    assert state.tick == 0 and state.step == 0
    assert state.last_reward_delta.shape == (2,)
    assert not state.last_reward_delta.any()
    assert state.brain_carry["state"].shape == (2, canonical_brain.m)


def test_metrics_count_only_the_living(chem, canonical_brain) -> None:
    state = init_world(CFG, chem, canonical_brain, rng.key(0))
    bodies = state.bodies.replace(
        alive=torch.tensor([True, False]), energy=torch.tensor([30.0, 50.0]), health=torch.tensor([40.0, 70.0])
    )
    dead = bodies.replace(alive=torch.zeros(2, dtype=torch.bool))
    both = bodies.replace(alive=torch.ones(2, dtype=torch.bool))
    count, energy, health = alive_means(tree_stack([bodies, dead, both]))
    assert count.tolist() == [1, 0, 2]
    assert energy.tolist() == [30.0, 0.0, 40.0]
    assert health.tolist() == [40.0, 0.0, 55.0]
    fed = both.replace(energy=both.energy + 5.0)
    assert food_energy_gain(both, fed, torch.tensor([9.0, 9.0])).tolist() == [5.0, 5.0]
    assert food_energy_gain(bodies, fed, torch.tensor([9.0, 9.0])).tolist() == [5.0, 0.0]
    assert food_energy_gain(both, fed, torch.tensor([0.0, 9.0])).tolist() == [0.0, 5.0]
    assert food_energy_gain(fed, both, torch.tensor([9.0, 9.0])).tolist() == [0.0, 0.0]


def test_rollout_matches_loop_and_is_deterministic(chem, canonical_brain, canonical_step_world, genomes) -> None:
    state = init_world(CFG, chem, canonical_brain, rng.key(0))
    original = tree_map(torch.clone, state)
    first, first_metrics = canonical_step_world(state, genomes)
    last, last_metrics = canonical_step_world(first, genomes)
    final, metrics = run_steps(state, genomes, chem, canonical_brain, CFG, 2)
    _assert_same_tree(final, last, "loop state")
    _assert_same_tree(metrics, tree_stack([first_metrics, last_metrics]), "loop metrics")
    assert final.tick == 2 and final.step == 2
    assert first_metrics["alive_count"] == 2
    for leaf in tree_leaves((first, final, metrics)):
        assert torch.isfinite(leaf).all()
    replay = run_steps(state, genomes, chem, canonical_brain, CFG, 2)
    _assert_same_tree(replay, (final, metrics), "replay")
    _assert_same_tree(state, original, "starting state")


def test_batched_rollout_distinguishes_seeds_and_matches_single_world(chem, canonical_brain, genomes) -> None:
    keys = torch.stack([rng.key(100 + i) for i in range(4)])
    states = init_world(CFG, chem, canonical_brain, keys)
    batched_genomes = tree_stack([genomes] * len(keys))
    first = run_steps(states, batched_genomes, chem, canonical_brain, CFG, 2, rate_start_tick=0)
    second = run_steps(states, batched_genomes, chem, canonical_brain, CFG, 2, rate_start_tick=0)
    _assert_same_tree(first, second, "batch replay")
    final, _ = first
    assert final.key.unique(dim=0).shape == (4, 2)
    assert torch.isfinite(final.bodies.energy).all()
    assert torch.isfinite(final.bodies.health).all()
    for index, key in enumerate(keys):
        state = init_world(CFG, chem, canonical_brain, key)
        expected = run_steps(state, genomes, chem, canonical_brain, CFG, 2)
        for single, batch in zip(tree_leaves(expected), tree_leaves(first), strict=True):
            # Changing the batch width can change reduction order in brain matrix products.
            if single.dtype == torch.float32:
                torch.testing.assert_close(single, batch[index], rtol=1e-5, atol=1e-6)
            else:
                assert torch.equal(single, batch[index])


def test_dead_agent_is_isolated(chem, canonical_brain, canonical_step_world, genomes) -> None:
    state = init_world(CFG, chem, canonical_brain, rng.key(3))
    bodies = state.bodies.replace(
        alive=torch.tensor([True, False]), energy=torch.tensor([100.0, 42.0]), health=torch.tensor([100.0, 33.0])
    )
    current = state.replace(bodies=bodies)
    dead_carry = tree_map(lambda x: x[1].clone(), state.brain_carry)
    dead_pos = state.bodies.pos[1].clone()
    for _ in range(3):
        current, metrics = canonical_step_world(current, genomes)
        assert metrics["alive_count"] == 1
        assert metrics["reward_delta"][1] == 0
        assert torch.equal(current.bodies.pos[1], dead_pos)
        assert current.bodies.energy[1] == 42.0
        assert current.bodies.health[1] == 33.0
        _assert_same_tree(tree_map(lambda x: x[1], current.brain_carry), dead_carry, "dead agent memory")
    assert torch.isfinite(current.bodies.energy[0])
    assert torch.isfinite(current.bodies.health[0])


def test_small_step_conserves_air_rock_water_counts(chem, canonical_brain, canonical_step_world, genomes) -> None:
    cells = initial_cells(CFG.grid, chem)
    material = cells.material.clone()
    rock, water = chem.names.index("rock"), chem.names.index("water")
    material[1, 2, 1] = material[2, 2, 2] = rock
    material[1, 3, 2] = material[2, 3, 1] = water
    state = init_world(CFG, chem, canonical_brain, rng.key(0), cells=cells.replace(material=material))
    state = state.replace(bodies=state.bodies.replace(alive=torch.zeros(2, dtype=torch.bool)))
    before = torch.bincount(material.flatten().long())
    assert {chem.names[int(i)] for i in before.nonzero().flatten()} == {"air", "bedrock", "rock", "water"}
    out, metrics = canonical_step_world(state, genomes)
    assert torch.equal(torch.bincount(out.cells.material.flatten().long()), before)
    assert out.tick == 1 and out.step == 1
    assert not any(value.any() for value in metrics.values())
    _assert_same_tree(out.brain_carry, state.brain_carry, "all dead")


def test_reset_bodies_persists_cells_and_tick(chem, canonical_brain) -> None:
    state = init_world(CFG, chem, canonical_brain, rng.key(0))
    material = state.cells.material.clone()
    material[4, 4, 4] = chem.names.index("wood")
    cells = state.cells.replace(material=material)
    dead = state.bodies.replace(
        alive=torch.zeros(2, dtype=torch.bool),
        energy=torch.zeros(2),
        inv_has=torch.ones((2, 1), dtype=torch.bool),
    )
    state = state.replace(
        cells=cells, bodies=dead, tick=state.tick + 7, step=state.step + 3, last_reward_delta=torch.ones(2)
    )
    spawn = state.bodies.pos
    reset = reset_bodies(state, CFG, chem, canonical_brain, rng.key(1), spawn_pos=spawn)
    assert chem.names[int(reset.cells.material[4, 4, 4])] == "wood"
    _assert_same_tree(reset.cells, cells, "persistent cells")
    assert reset.bodies.alive.all()
    assert reset.bodies.energy[0] == pytest.approx(CFG.body.initial_energy)
    assert not reset.bodies.inv_has.any()
    assert torch.equal(reset.bodies.pos, spawn)
    assert reset.tick == 7 and reset.step == 0
    assert not reset.last_reward_delta.any()
    fresh = init_world(CFG, chem, canonical_brain, rng.key(1))
    _assert_same_tree(reset.brain_carry, fresh.brain_carry, "new memories")


@pytest.mark.parametrize("food", ["fruit", "rot"])
def test_feedback_agrees_across_split_and_full_steps(chem, canonical_logit_brain, food):
    cells = initial_cells(CFG.grid, chem)
    cells.material[2, 1, 1] = chem.names.index(food)
    state = init_world(CFG, chem, canonical_logit_brain, rng.key(3), cells=cells)
    logits = torch.zeros(2, 13)
    logits[0, 8] = 1
    after, eaten, resolved = resolve_step(state, logits, state.brain_carry, chem, CFG, record_events=True)
    action = act_step(state.cells, state.bodies, logits, chem, CFG.body, state.key, record_events=True)
    _assert_same_tree((resolved, eaten, after.key), (action.resolved, action.food_eaten, action.next_key), "act")
    acted_cells, bodies, cost = action.resolved[:3]
    final_cells = run_ticks(
        acted_cells,
        chem,
        action.physics_key,
        state.tick,
        CFG.physics_ticks,
        rates=pass_rates_for_ticks(CFG.physics_ticks),
    )
    settled, feedback = settle_step(
        bodies, final_cells, chem, CFG.body, action.energy_before, action.health_before, cost
    )
    _assert_same_tree((after.cells, after.bodies, after.last_reward_delta), (final_cells, settled, feedback), "settle")
    expected = (
        settled.energy - state.bodies.energy + cost + CFG.body.health_m_weight * (settled.health - state.bodies.health)
    )
    torch.testing.assert_close(feedback, expected, atol=0, rtol=0)
    if food == "fruit":
        assert eaten[0] == 60.0
        assert feedback[0] == pytest.approx(50.35)
    else:
        assert eaten[0] == 0.0
        assert bodies.health[0] == 95.0
        assert settled.health[0] == 95.5
        assert feedback[0] == pytest.approx(0.5, abs=1e-5)
    assert feedback[1] == pytest.approx(0, abs=1e-5)


def test_terminal_feedback_is_delivered_once(chem, canonical_logit_brain, canonical_step_logit):
    state = init_world(CFG, chem, canonical_logit_brain, rng.key(4))
    state = state.replace(
        bodies=state.bodies.replace(energy=torch.tensor([0.25, 100.0]), health=torch.tensor([1.0, 100.0]))
    )
    genomes = torch.zeros(2, 13)
    dead, metrics = canonical_step_logit(state, genomes)
    assert metrics["alive"].tolist() == [False, True]
    assert metrics["reward_delta"].tolist() == [-1.0, 0.0]
    assert torch.equal(dead.last_reward_delta, metrics["reward_delta"])
    frozen, metrics = canonical_step_logit(dead, genomes)
    assert not metrics["reward_delta"].any()
    assert frozen.bodies.energy[0] == 0 and frozen.bodies.health[0] == 0
