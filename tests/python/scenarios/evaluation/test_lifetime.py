"""Check paired choice scoring, changing colors, and continuous survival."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from matter_physics import native

from evolutionary_neural_networks.brains.io import BrainAction
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES
from evolutionary_neural_networks.matter.world import WorldConfig, init_world
from evolutionary_neural_networks.scenarios.evaluation import lifetime as evaluator
from evolutionary_neural_networks.scenarios.tasks import lifetime
from evolutionary_neural_networks.scenarios.tasks.stage2 import build_stage2_cells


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
    result = evaluator.evaluate_best(ctx, 3, {"x": np.ones(1)}, None)
    assert result.key == (row["fitness_mean"],)


class Eat:
    """Keep trying to eat and record the feedback from every step."""

    def initialize_carry(self, key, obs=None):
        return jnp.zeros(2)

    def apply(self, params, carry, obs):
        return BrainAction(logits=jnp.zeros(13).at[8].set(1.0)), carry + jnp.stack([1.0, obs.reward_delta])


def test_continuous_survival_and_feedback_across_recoloring():
    chem = compile_catalog()
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=1, physics_ticks=1)
    cells, spawn = build_stage2_cells(cfg.grid, chem, 14, 1, per_cue=0)
    cells = cells.replace(material=cells.material.at[5, 3, 4].set(chem.names.index("fruit")))
    brain = Eat()
    initial = init_world(cfg, chem, brain, jax.random.PRNGKey(0), spawn, cells)
    initial = initial.replace(bodies=initial.bodies.replace(health=jnp.ones(1), energy=jnp.zeros(1)))
    pair = lifetime.chemistry(chem)
    sites = lifetime.food_sites(cells, chem)
    plan = (jnp.array([0, 128]), jnp.array([True, False]), jnp.asarray(lifetime.schedule(14, 2, 256)[2]))
    for t, i in [(0, 0), (127, 0), (128, 1)]:
        active = lifetime.active_chemistry(pair, plan, t)
        np.testing.assert_array_equal(active.color[lifetime.cue_ids(chem)], plan[2][i])

    def step(state, _):
        nxt, choice = lifetime.transition(sites, state, jnp.zeros(1), brain, cfg, pair, plan)
        return nxt, (choice, nxt.bodies.alive, nxt.last_reward_delta, nxt.brain_carry)

    final, (meals, alive, rewards, carry) = jax.lax.scan(step, initial, None, length=256)
    assert alive.all() and int(final.step) == 256
    np.testing.assert_array_equal(carry[:, 0, 0], np.arange(1, 257))
    assert meals[0, 0] == -1 and rewards[0, 0] == -25
    assert (meals[:128] < 0).sum() > 1 and (meals[128:] > 0).any()
    np.testing.assert_array_equal(carry[1:, 0, 1], np.cumsum(rewards[:-1, 0]))


class BodyReflex:
    """Walk and bite, and turn while the body feels hurt. It ignores the reward and has no memory."""

    def initialize_carry(self, key, obs=None):
        return jnp.zeros(())

    def apply(self, params, carry, obs):
        turn = jnp.where(obs.scalar[1] < 0.99, 1.0, 0.0)  # health
        return BrainAction(logits=jnp.zeros(13).at[jnp.array([0, 1, 8])].set(jnp.stack([turn, 1.0, 1.0]))), carry


def test_a_reflex_on_the_body_senses_cannot_tell_the_rules_apart():
    chem = compile_catalog()
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=1, physics_ticks=1)
    brain = BodyReflex()
    states, genomes, starts, rules, colors = batched_worlds(cfg, chem, brain)
    run = jax.jit(jax.vmap(lifetime.make_world_run(chem, brain, cfg, 17)))
    _, choices = run(states, genomes, starts, rules, colors)
    _, swapped = run(states, genomes, starts, ~rules, colors)
    assert np.count_nonzero(choices) > 1
    np.testing.assert_array_equal(choices, -swapped)


class PoseReflex:
    """Walk and bite, and turn after poison. Only the facing can keep the answer, because the brain keeps nothing.

    Some views also cause a turn, so that the agent does not stop at a wall.
    """

    def initialize_carry(self, key, obs=None):
        return jnp.zeros(())

    def apply(self, params, carry, obs):
        wander = jnp.sum(obs.spatial) * 7 % 1 < 0.3
        turn = jnp.where((obs.reward_delta < 0) | wander, 1.0, 0.0)
        return BrainAction(logits=jnp.zeros(13).at[jnp.array([0, 1, 8])].set(jnp.stack([turn, 1.0, 1.0]))), carry


@pytest.mark.parametrize(("meal_rest", "mirrored"), [(0, False), (2, True)])
def test_only_a_meal_rest_hides_the_rule_from_a_brain_without_memory(meal_rest, mirrored):
    chem = compile_catalog()
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=1, physics_ticks=1)
    brain = PoseReflex()
    states, genomes, starts, rules, colors = batched_worlds(cfg, chem, brain, steps=60)
    run = jax.jit(jax.vmap(lifetime.make_world_run(chem, brain, cfg, 60, meal_rest=meal_rest)))
    _, choices = run(states, genomes, starts, rules, colors)
    _, swapped = run(states, genomes, starts, ~rules, colors)
    assert (np.count_nonzero(choices, axis=1) > 2).all()
    assert np.array_equal(choices, -swapped) == mirrored


def test_a_resting_agent_feels_the_reward_but_cannot_act():
    chem = compile_catalog()
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=1, physics_ticks=1)
    cells, spawn = build_stage2_cells(cfg.grid, chem, 14, 1, per_cue=17)
    brain = PoseReflex()
    initial = init_world(cfg, chem, brain, jax.random.PRNGKey(0), spawn, cells)
    pair, fixed = lifetime.meals_only(lifetime.chemistry(chem), cfg)
    plan = (jnp.zeros(1, jnp.int32), jnp.zeros(1, bool), jnp.asarray(lifetime.schedule(14, 1, 40)[2]))
    sites = lifetime.food_sites(cells, chem)

    def step(state, _):
        nxt, choice = lifetime.transition(sites, state, jnp.zeros(1), brain, fixed, pair, plan, meal_rest=3)
        return nxt, (choice[0], nxt.rest[0], nxt.last_reward_delta[0], nxt.bodies.pos[0], nxt.bodies.facing[0])

    _, (choices, rest, reward, pos, facing) = jax.lax.scan(step, lifetime.start_awake(initial), None, length=40)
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
        states.append(init_world(cfg, chem, brain, jax.random.PRNGKey(seed), spawn, cells))
        plans.append(lifetime.schedule(seed, 2, steps))
    states = jax.tree.map(lambda *xs: jnp.stack(xs), *states)
    return states, jnp.zeros((2, cfg.max_agents)), *(jnp.asarray(np.stack(x)) for x in zip(*plans, strict=True))


@pytest.mark.parametrize(("physics_ticks", "residues"), [(1, (0, 1)), (2, (0, 2)), (4, (0, 4)), (8, (0,))])
def test_schedule_residues_cover_one_repeat_of_the_pass_rates(physics_ticks, residues):
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=2, physics_ticks=physics_ticks)
    assert lifetime.schedule_residues(cfg, "cpu") == (None,)
    assert lifetime.schedule_residues(cfg, "gpu") == residues


def test_shared_pass_schedule_keeps_states_and_choices():
    chem = compile_catalog()
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=2, physics_ticks=4)
    brain = Eat()
    inputs = batched_worlds(cfg, chem, brain)
    pair = lifetime.chemistry(chem)

    def per_world_schedule(initial, genomes, *plan):
        sites = lifetime.food_sites(initial.cells, chem)
        return jax.lax.scan(
            lambda state, _: lifetime.transition(sites, state, genomes, brain, cfg, pair, plan), initial, length=17
        )

    with native.reference():
        expected = jax.jit(jax.vmap(per_world_schedule))(*inputs)
    assert np.any(expected[1])
    for schedule in ((None,), lifetime.schedule_residues(cfg, "gpu")):
        # 17 steps leave a remainder after the two-step blocks of the accelerator schedule.
        actual = jax.jit(jax.vmap(lifetime.make_world_run(chem, brain, cfg, 17, schedule)))(*inputs)
        jax.tree.map(np.testing.assert_array_equal, actual, expected)


@native.reference()
def test_batched_rollout_skips_passes_that_are_not_due():
    chem = compile_catalog()
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=2, physics_ticks=4)
    brain = Eat()
    inputs = batched_worlds(cfg, chem, brain)
    pair = lifetime.chemistry(chem)

    def branches(run):
        return str(jax.make_jaxpr(run)(*inputs)).count("cond[")

    def per_world_step(initial, genomes, *plan):
        sites = lifetime.food_sites(initial.cells, chem)
        return lifetime.transition(sites, initial, genomes, brain, cfg, pair, plan)

    gated = sum(rate > 1 for rate in DEFAULT_PASS_RATES)
    assert branches(lifetime.make_rollout(chem, brain, cfg, 2)) == branches(jax.vmap(per_world_step)) + gated
