"""Check paired choice scoring, changing colors, and continuous survival."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.io import BrainAction
from evolutionary_neural_networks.scenarios.evaluation import lifetime as evaluator
from evolutionary_neural_networks.scenarios.tasks import lifetime
from evolutionary_neural_networks.scenarios.tasks.stage2 import build_stage2_cells
from evolutionary_neural_networks.scenarios.world import WorldConfig, init_world
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.tensors import tree_leaves, tree_map, tree_stack, updated


def test_schedule_redraws_both_colors_within_one_life():
    starts, rules, colors = lifetime.schedule(17, 8, 4000)
    for actual, expected in zip(lifetime.schedule(17, 8, 4000), (starts, rules, colors), strict=True):
        np.testing.assert_array_equal(actual, expected)
    assert starts[0] == 0 and min(np.diff(np.r_[starts, 4000])) >= 2
    assert len(set(np.diff(starts))) > 1
    assert len(np.unique(colors.reshape(-1, 3), axis=0)) == 16
    assert np.any(rules) and not np.all(rules)


@pytest.mark.parametrize(
    ("a", "b", "score"),
    [
        ([1, 1, -1, -1], [-1, -1, 1, 1], 0),
        ([1, -1, -1, 1], [-1, 1, 1, -1], 0),
        ([1, 1, -1, 1], [-1, 1, 1, 1], 1),
        ([1, -1, -1, -1], [-1, -1, 1, -1], -1),
        ([0, 1, 1, 1], [1, 1, 1, 0], 0),
    ],
)
def test_opposite_rules_cancel_clock_and_fixed_preferences(a, b, score):
    choices = np.array([a, b])[:, None, None, :, None]
    values, coverage = evaluator.score_choices(choices, np.array([[0, 2]]))
    assert values[0] == score
    assert coverage == (0 if 0 in a else 1)


def test_forage_survival_affects_fitness_and_checkpoint(monkeypatch):
    def scores(ctx, genomes, seeds, keys):
        return np.ones((2, 1, 1, 2, 2)), np.zeros((1, 1), int)

    monkeypatch.setattr(evaluator, "paired_choices", scores)
    alive = np.array([[[0, 100]]])
    ctx = SimpleNamespace(
        args=SimpleNamespace(
            color_periods=1,
            forage_steps=100,
            forage_weight=0.25,
            agents_per_world=2,
            eval_seeds=1,
            seed=7,
            sparse_synapses=False,
        ),
        brain=None,
        forage=SimpleNamespace(episode=lambda *args: (alive, alive)),
    )
    fitness, row = evaluator.measure(ctx, None, [0], [0])
    np.testing.assert_allclose(fitness, [1, 1.25])
    result = evaluator.evaluate_best(ctx, 3, {"x": torch.ones(1)}, None)
    assert result.key == (row["fitness_mean"],)


class Eat:
    """Keep trying to eat and record the feedback from every step."""

    def initialize_carry(self, key, obs=None):
        return torch.zeros(2)

    def apply(self, params, carry, obs):
        return BrainAction(logits=updated(torch.zeros(13), 8, 1.0)), carry + torch.stack(
            [torch.ones_like(obs.reward_delta), obs.reward_delta]
        )


def test_continuous_survival_and_feedback_across_recoloring():
    chem = compile_catalog()
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=1, physics_ticks=1)
    cells, spawn = build_stage2_cells(cfg.grid, chem, 14, 1, per_cue=0)
    cells = cells.replace(material=updated(cells.material, (5, 3, 4), chem.names.index("fruit")))
    brain = Eat()
    initial = init_world(cfg, chem, brain, rng.key(0), spawn, cells)
    initial = initial.replace(bodies=initial.bodies.replace(health=torch.ones(1), energy=torch.zeros(1)))
    pair = lifetime.chemistry(chem)
    sites = lifetime.food_sites(cells, chem)
    plan = (torch.tensor([0, 128]), torch.tensor([True, False]), torch.as_tensor(lifetime.schedule(14, 2, 256)[2]))
    for t, i in [(0, 0), (127, 0), (128, 1)]:
        active = lifetime.active_chemistry(pair, plan, t)
        np.testing.assert_array_equal(active.color[lifetime.cue_ids(chem)], plan[2][i])

    final = initial
    trace = []
    for _ in range(256):
        final, choice = lifetime.transition(sites, final, torch.zeros(1), brain, cfg, pair, plan)
        trace.append((choice, final.bodies.alive, final.last_reward_delta, final.brain_carry))
    meals, alive, rewards, carry = tree_stack(trace)
    assert alive.all() and int(final.step) == 256
    np.testing.assert_array_equal(carry[:, 0, 0], np.arange(1, 257))
    assert meals[0, 0] == -1 and rewards[0, 0] == -25
    assert (meals[:128] < 0).sum() > 1 and (meals[128:] > 0).any()
    np.testing.assert_array_equal(carry[1:, 0, 1], rewards[:-1, 0].cumsum(0))


class BodyReflex:
    """Walk and bite, and turn while the body feels hurt. It ignores the reward and has no memory."""

    def initialize_carry(self, key, obs=None):
        return torch.zeros(())

    def apply(self, params, carry, obs):
        turn = torch.where(obs.scalar[1] < 0.99, 1.0, 0.0)  # health
        slots = torch.arange(13)
        return BrainAction(logits=torch.where(slots == 0, turn, ((slots == 1) | (slots == 8)).float())), carry


def test_a_reflex_on_the_body_senses_cannot_tell_the_rules_apart():
    chem = compile_catalog()
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=1, physics_ticks=1)
    brain = BodyReflex()
    states, genomes, starts, rules, colors = batched_worlds(cfg, chem, brain)
    run = lifetime.make_world_run(chem, brain, cfg, 17)
    _, choices = run(states, genomes, starts, rules, colors)
    _, swapped = run(states, genomes, starts, ~rules, colors)
    assert np.count_nonzero(choices) > 1
    np.testing.assert_array_equal(choices, -swapped)


class PoseReflex:
    """Walk and bite, and turn after poison. Only the facing can keep the answer, because the brain keeps nothing.

    Some views also cause a turn, so that the agent does not stop at a wall.
    """

    def initialize_carry(self, key, obs=None):
        return torch.zeros(())

    def apply(self, params, carry, obs):
        wander = torch.sum(obs.spatial) * 7 % 1 < 0.3
        turn = torch.where((obs.reward_delta < 0) | wander, 1.0, 0.0)
        slots = torch.arange(13)
        return BrainAction(logits=torch.where(slots == 0, turn, ((slots == 1) | (slots == 8)).float())), carry


@pytest.mark.parametrize(("meal_rest", "mirrored"), [(0, False), (2, True)])
def test_only_a_meal_rest_hides_the_rule_from_a_brain_without_memory(meal_rest, mirrored):
    chem = compile_catalog()
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=1, physics_ticks=1)
    brain = PoseReflex()
    states, genomes, starts, rules, colors = batched_worlds(cfg, chem, brain, steps=60)
    run = lifetime.make_world_run(chem, brain, cfg, 60, meal_rest=meal_rest)
    _, choices = run(states, genomes, starts, rules, colors)
    _, swapped = run(states, genomes, starts, ~rules, colors)
    assert (np.count_nonzero(choices, axis=1) > 2).all()
    assert np.array_equal(choices, -swapped) == mirrored


def test_a_resting_agent_feels_the_reward_but_cannot_act():
    chem = compile_catalog()
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=1, physics_ticks=1)
    cells, spawn = build_stage2_cells(cfg.grid, chem, 14, 1, per_cue=17)
    brain = PoseReflex()
    initial = init_world(cfg, chem, brain, rng.key(0), spawn, cells)
    pair, fixed = lifetime.meals_only(lifetime.chemistry(chem), cfg)
    plan = (
        torch.zeros(1, dtype=torch.int32),
        torch.zeros(1, dtype=torch.bool),
        torch.as_tensor(lifetime.schedule(14, 1, 40)[2]),
    )
    sites = lifetime.food_sites(cells, chem)

    state = lifetime.start_awake(initial)
    trace = []
    for _ in range(40):
        state, choice = lifetime.transition(sites, state, torch.zeros(1), brain, fixed, pair, plan, meal_rest=3)
        trace.append(
            (choice[0], state.rest[0], state.last_reward_delta[0], state.bodies.pos[0], state.bodies.facing[0])
        )
    choices, rest, reward, pos, facing = tree_stack(trace)
    meals = np.flatnonzero(np.asarray(choices)[:-3])
    assert len(meals) > 3
    for meal in meals:
        np.testing.assert_array_equal(rest[meal : meal + 4], [3, 2, 1, 0])
        np.testing.assert_array_equal(np.asarray(reward[meal : meal + 4]) != 0, [True, False, False, False])
        assert (pos[meal : meal + 4] == pos[meal]).all() and (facing[meal : meal + 4] == facing[meal]).all()


def batched_worlds(cfg, chem, brain, steps=17):
    """Return the rollout inputs of two worlds with different cells, keys and color plans."""
    states, plans = [], []
    for seed in (3, 4):
        cells, spawn = build_stage2_cells(cfg.grid, chem, seed, cfg.max_agents, per_cue=4)
        states.append(init_world(cfg, chem, brain, rng.key(seed), spawn, cells))
        plans.append(lifetime.schedule(seed, 2, steps))
    states = tree_stack(states)
    return states, torch.zeros((2, cfg.max_agents)), *(torch.as_tensor(np.stack(x)) for x in zip(*plans, strict=True))


@pytest.mark.parametrize("physics_ticks", [1, 2, 4, 8])
def test_shared_pass_schedule_keeps_states_and_choices(physics_ticks):
    """A shared batch clock gives the same result as each world's own tick, across color boundaries."""
    chem = compile_catalog()
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=2, physics_ticks=physics_ticks)
    brain = Eat()
    inputs = batched_worlds(cfg, chem, brain)
    pair = lifetime.chemistry(chem)

    def per_world_schedule(state, genomes, *plan):
        sites = lifetime.food_sites(state.cells, chem)
        choices = []
        for _ in range(17):
            state, choice = lifetime.transition(sites, state, genomes, brain, cfg, pair, plan)
            choices.append(choice)
        return state, torch.stack(choices)

    expected = tree_stack([per_world_schedule(*tree_map(lambda x, i=i: x[i], inputs)) for i in range(2)])
    actual = lifetime.make_world_run(chem, brain, cfg, 17)(*inputs)
    assert expected[1].any()
    for a, b in zip(tree_leaves(actual), tree_leaves(expected), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_paired_worlds_keep_meal_times_and_swap_rewards(monkeypatch):
    """A fixed controller sees identical meal timing under opposite rules across a partial batch."""
    chem = compile_catalog()
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=2, physics_ticks=1)
    brain = BodyReflex()
    args = SimpleNamespace(steps=17, agents_per_world=2, color_periods=2)
    run = lifetime.make_rollout(chem, brain, cfg, args.steps)
    ctx = SimpleNamespace(args=args, cfg=cfg, chem=chem, brain=brain, run=run)
    monkeypatch.setattr(evaluator, "MAX_WORLDS", 8)
    choices, _ = evaluator.paired_choices(ctx, torch.zeros((3, 2)), [3, 4], [rng.key(3), rng.key(4)])
    assert choices.any()
    np.testing.assert_array_equal(choices[0], -choices[1])
