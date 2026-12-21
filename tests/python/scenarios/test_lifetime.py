"""Check paired choice scoring, rule changes, and reward memory across physical resets."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.io import BrainAction
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.world import WorldConfig, init_world
from evolutionary_neural_networks.scenarios import lifetime_eval as evaluator
from evolutionary_neural_networks.scenarios.tasks import lifetime
from evolutionary_neural_networks.scenarios.tasks.stage2 import build_stage2_cells


def test_schedule_covers_stationary_and_reversals():
    counts = set()
    colors = set()
    for seed in range(64):
        rules, rgb = lifetime.schedule(seed, 8)
        np.testing.assert_array_equal(lifetime.schedule(seed, 8)[0], rules)
        edges = np.flatnonzero(np.diff(rules)) + 1
        assert min(np.diff(np.r_[0, edges, 8])) >= 2
        assert np.all(rgb[0] != rgb[1])
        counts.add(len(edges))
        colors.add(rgb.tobytes())
    assert counts == {0, 1, 2, 3}
    assert len(colors) == 64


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
    values, coverage = evaluator.score_choices(choices, np.array([[0, 0, 1, 1]]))
    assert values[0] == score
    assert coverage == (0 if 0 in a else 1)


def test_forage_survival_affects_fitness_and_checkpoint(monkeypatch):
    def scores(ctx, genomes, seeds, keys):
        return np.ones((2, 1, 1, 2, 2)), np.zeros((1, 2))

    monkeypatch.setattr(evaluator, "paired_choices", scores)
    alive = np.array([[[0, 100]]])
    ctx = SimpleNamespace(
        args=SimpleNamespace(forage_steps=100, forage_weight=0.25, agents_per_world=2, eval_seeds=1, seed=7),
        brain=None,
        forage=SimpleNamespace(episode=lambda *args: (alive, alive)),
    )
    fitness, row = evaluator.measure(ctx, None, [0], [0])
    np.testing.assert_allclose(fitness, [1, 1.25])
    result = evaluator.evaluate_best(ctx, 3, {"x": np.ones(1)}, None)
    assert result.key == (row["fitness_mean"],)


class RememberReward:
    """Eat once, then choose whether to eat in the next scene from the remembered feedback."""

    def initialize_carry(self, key, obs=None):
        return jnp.array([0.0, 0.0])

    def apply(self, params, carry, obs):
        age, memory = carry
        eat = (age == params) | ((age == 4) & (memory > 0))
        logits = jnp.zeros(13).at[8].set(jnp.where(eat, 1.0, -1.0))
        return BrainAction(logits=logits), jnp.stack([age + 1, memory + obs.reward_delta])


def test_reward_changes_choice_in_fresh_scene():
    chem = compile_catalog()
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=1, physics_ticks=1)
    cells, spawn = build_stage2_cells(cfg.grid, chem, 14, 1, per_cue=0)
    cells = cells.replace(material=cells.material.at[5, 3, 4].set(chem.names.index("fruit")))
    brain = RememberReward()
    state = init_world(cfg, chem, brain, jax.random.PRNGKey(0), spawn, cells)
    layouts = lifetime.layouts_for(cells, spawn, 14, 2)
    layouts[1] = layouts[0]
    states = jax.tree.map(lambda x: jnp.stack([x] * 4), state)
    # A fatal meal still counts when the remaining health is smaller than the toxicity.
    states = states.replace(bodies=states.bodies.replace(health=states.bodies.health.at[3, 0].set(5.0)))
    colors = jnp.stack([lifetime.schedule(14, 2)[1]] * 4)
    rules = jnp.array([[False, False], [True, True]] * 2)
    run = lifetime.make_rollout(chem, brain, cfg, 6)
    # Eat at the start or the final step of trial one to cover pending feedback at the boundary.
    (choices,) = run(states, jnp.array([[0], [0], [2], [2]]), rules, colors, jnp.stack([layouts] * 4))
    np.testing.assert_array_equal(choices[:, :, 0], [[1, 1], [-1, 0]] * 2)
