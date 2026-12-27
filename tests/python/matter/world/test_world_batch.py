"""Compare independent native worlds with a mixed batch through a full movement cycle."""

from operator import itemgetter

import pytest
import torch
from _schedule_helpers import _assert_same_tree

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.scenarios.world import (
    WorldConfig,
    advance_world,
    init_world,
    reset_bodies,
    run_steps,
    step_world,
)
from evolutionary_neural_networks.scenarios.world.step import observe_world
from evolutionary_neural_networks.sim_adapter.cells import Config, initial_cells
from evolutionary_neural_networks.tensors import tree_map, tree_stack

CFG = WorldConfig(Config(8, 8, 8), max_agents=2, physics_ticks=1)


def _batch_inputs(chem):
    keys = rng.split(rng.key(39), 6).reshape(2, 3, 2)
    cells = tree_stack([tree_stack([initial_cells(CFG.grid, chem)] * 3)] * 2)
    cells.material[0, 1, 2:5, 5, 2:5] = chem.names.index("water")
    cells.material[1, :, 2, 1, 2] = chem.names.index("fruit")
    cells.material[1, 2, 2, 1, 2] = chem.names.index("rot")
    spawn = torch.tensor([[1, 1, 2], [2, 1, 1]], dtype=torch.int32).expand(2, 3, 2, 3)
    genomes = torch.zeros(2, 3, 2, 13)
    genomes[..., 0, 8] = 1
    genomes[1, 1, 1, 5] = genomes[1, 1, 1, 8] = 1
    genomes[0, 2, 1, 1] = 1
    return keys, cells, spawn, genomes


def test_batch_matches_independent_worlds_at_each_step(chem, canonical_logit_brain):
    brain = canonical_logit_brain
    keys, cells, spawn, genomes = _batch_inputs(chem)
    state = init_world(CFG, chem, brain, keys, spawn, cells)
    sites = [(i, j) for i in range(2) for j in range(3)]
    singles = {
        idx: init_world(CFG, chem, brain, keys[idx], spawn[idx], tree_map(itemgetter(idx), cells)) for idx in sites
    }
    expected_history = []
    for tick in range(8):
        readings = observe_world(state, chem, CFG)
        state, metrics = step_world(state, genomes, chem, brain, CFG, record_events=True)
        expected_history.append({name: value for name, value in metrics.items() if name != "action_events"})
        if tick == 0:
            assert metrics["food_eaten"].sum(-1).tolist() == [[0, 0, 0], [60, 60, 0]]
        for idx in sites:
            obs = observe_world(singles[idx], chem, CFG)
            singles[idx], expected = step_world(singles[idx], genomes[idx], chem, brain, CFG, record_events=True)
            actual = tree_map(itemgetter(idx), (state, metrics, readings))
            _assert_same_tree(actual, (singles[idx], expected, obs), f"world {idx} tick {tick}")

    initial = init_world(CFG, chem, brain, keys, spawn, cells)
    final, history = run_steps(initial, genomes, chem, brain, CFG, 8)
    assert history["alive_count"].shape == (2, 3, 8)
    assert history["reward_delta"].shape == (2, 3, 8, 2)
    _assert_same_tree(final, state, "rollout with and without events")
    _assert_same_tree(history, tree_stack(expected_history, dim=2), "every step with and without events")


@pytest.mark.parametrize("length", [0, -1])
def test_empty_rollouts_keep_world_and_agent_axes(chem, canonical_logit_brain, length):
    keys, cells, spawn, genomes = _batch_inputs(chem)
    state = init_world(CFG, chem, canonical_logit_brain, keys, spawn, cells)
    final, empty = run_steps(state, genomes, chem, canonical_logit_brain, CFG, length)
    _, single = run_steps(state, genomes, chem, canonical_logit_brain, CFG, 1)
    _assert_same_tree(final, state, "empty rollout")
    _assert_same_tree(empty, tree_map(lambda x: x[:, :, :0], single), "empty time axis")


def test_reset_keeps_per_world_clocks_and_replaces_feedback(chem, canonical_logit_brain):
    keys, cells, spawn, genomes = _batch_inputs(chem)
    state = init_world(CFG, chem, canonical_logit_brain, keys, spawn, cells)
    state, _ = step_world(state, genomes, chem, canonical_logit_brain, CFG)
    assert state.last_reward_delta.any()
    state = state.replace(tick=torch.arange(6, dtype=torch.int32).reshape(2, 3))
    next_keys = rng.fold_in(keys, 9)
    reset = reset_bodies(state, CFG, chem, canonical_logit_brain, next_keys, spawn)
    _assert_same_tree(reset.cells, state.cells, "persistent batch")
    assert torch.equal(reset.bodies.pos, spawn)
    assert torch.equal(reset.tick, state.tick)
    assert not reset.step.any()
    assert not reset.last_reward_delta.any()
    assert (reset.key != state.key).any(dim=-1).all()


def test_inactive_agents_cannot_eat(chem, canonical_logit_brain):
    keys, cells, spawn, genomes = _batch_inputs(chem)
    state = init_world(CFG, chem, canonical_logit_brain, keys, spawn, cells)
    enabled = state.bodies.alive.clone()
    enabled[1, 0, 0] = False
    after, meals, logits, resolved = advance_world(
        state, genomes, chem, canonical_logit_brain, CFG, can_act=enabled, snapshot=False
    )
    assert resolved == ()
    assert not logits[1, 0, 0].any()
    assert meals[1, 0, 0] == 0
    assert meals[1, 1].sum() == 60
    assert after.bodies.alive.all()


def test_a_transposed_population_cannot_silently_swap_worlds_and_agents(chem, canonical_logit_brain):
    keys, cells, spawn, genomes = _batch_inputs(chem)
    state = init_world(CFG, chem, canonical_logit_brain, keys, spawn, cells)
    with pytest.raises(ValueError, match="world and agent"):
        step_world(state, genomes.transpose(1, 2), chem, canonical_logit_brain, CFG)


def test_hidden_meal_rule_changes_feedback_only_after_the_first_bite(chem, canonical_logit_brain):
    fruit = chem.names.index("fruit")
    cells = initial_cells(CFG.grid, chem)
    cells.material[2, 1, 1] = fruit
    state = init_world(CFG, chem, canonical_logit_brain, rng.key(4), cells=cells)
    pairs = tree_stack([state, state])
    energy, toxicity = chem.energy.repeat(2, 1), chem.toxicity.repeat(2, 1)
    energy[1, fruit], toxicity[1, fruit] = 0.0, 25.0
    hidden = chem.replace(energy=energy, toxicity=toxicity)
    obs = observe_world(pairs, hidden, CFG)
    _assert_same_tree(tree_map(itemgetter(0), obs), tree_map(itemgetter(1), obs), "before the bite")

    logits = torch.zeros(2, 2, 13)
    logits[:, 0, 8] = 1.0
    after, meals, _, resolved = advance_world(pairs, logits, hidden, canonical_logit_brain, CFG)
    assert meals.tolist() == [[60, 0], [0, 0]]
    assert resolved[1].health[:, 0].tolist() == [100, 75]
    assert after.last_reward_delta[0, 0] > 0
    assert after.last_reward_delta[1, 0] < 0
    _assert_same_tree(tree_map(itemgetter(0), after.cells), tree_map(itemgetter(1), after.cells), "after the bite")
    assert torch.equal(after.key[0], after.key[1])
