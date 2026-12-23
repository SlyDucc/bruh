"""Check the paired lifetime rollouts and the setup of the lifetime stage."""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.scenarios.evaluation import lifetime
from evolutionary_neural_networks.scenarios.runner.stage_runner import RunOptions

STEPS, SEEDS, GROUPS, AGENTS = 4, (3, 5), 3, 2


def _options(**changes):
    return RunOptions(**{"seed": 1, "gens": 1, "eval_every": 1, "elites": 1, "mut_std": 0.0, **changes})


@pytest.fixture
def paired(monkeypatch):
    """Return a context whose rollout reports its inputs: genome + 100 * first rule + 1000 * second start."""
    plans = {
        3: (np.array([0, 1]), np.array([True, False]), np.zeros((2, 2, 3))),
        5: (np.array([0, 2]), np.array([False, False]), np.zeros((2, 2, 3))),
    }
    monkeypatch.setattr(lifetime, "build_stage2_cells", lambda grid, chem, seed, agents: ({"seed": seed}, np.zeros(3)))
    monkeypatch.setattr(lifetime, "build_batched_states", lambda *args: jnp.repeat(args[3]["seed"], args[6]))
    monkeypatch.setattr(lifetime, "schedule", lambda seed, periods, steps: plans[seed])
    alive = np.ones((2 * len(SEEDS) * GROUPS, AGENTS), bool)

    def run(states, genomes, starts, rules, colors):
        np.testing.assert_array_equal(starts[:, 1], np.where(states == 3, 1, 2))
        value = genomes + 100 * rules[:, :1] + 1000 * starts[:, 1:] + 10_000 * states[:, None]
        return jnp.repeat(value[:, None], STEPS, axis=1), alive

    args = _options(steps=STEPS, agents_per_world=AGENTS, color_periods=2)
    return SimpleNamespace(args=args, cfg=SimpleNamespace(grid=None), chem=None, brain=None, run=run), alive


def test_pairs_differ_only_in_the_hidden_rule(paired):
    ctx, _alive = paired
    genomes = np.arange(GROUPS * AGENTS).reshape(GROUPS, AGENTS)
    choices, starts = lifetime.paired_choices(ctx, genomes, SEEDS, [jnp.zeros(2)] * 2)
    np.testing.assert_array_equal(starts, [[0, 1], [0, 2]])
    assert choices.shape == (2, 2, GROUPS, STEPS, AGENTS)
    for rule_set, first_rules in enumerate(([1, 0], [0, 1])):
        for index, seed in enumerate(SEEDS):
            expected = genomes + 100 * first_rules[index] + 1000 * (index + 1) + 10_000 * seed
            np.testing.assert_array_equal(choices[rule_set, index], np.repeat(expected[:, None], STEPS, axis=1))


def test_a_lost_agent_stops_the_run(paired):
    ctx, alive = paired
    alive[4, 1] = False
    with pytest.raises(RuntimeError, match="lost an agent"):
        lifetime.paired_choices(ctx, np.zeros((GROUPS, AGENTS)), SEEDS, [jnp.zeros(2)] * 2)


def test_validation_uses_its_own_worlds(monkeypatch):
    seen = []

    def measure(ctx, genomes, seeds, keys):
        seen.extend(seeds)
        return np.ones(2), {"fitness_mean": 1.0}

    monkeypatch.setattr(lifetime, "measure", measure)
    ctx = SimpleNamespace(args=_options(agents_per_world=2, eval_seeds=3))
    lifetime.evaluate_best(ctx, 0, {"x": np.ones(1)}, None)
    assert seen == [20_000, 20_001, 20_002]


@pytest.fixture
def setup(monkeypatch):
    """Return `(setup, worlds)`: the stage setup without a population, and the config of each foraging evaluator."""
    worlds = []
    monkeypatch.setattr(lifetime, "make_rollout", lambda chem, brain, cfg, steps: ("run", brain, cfg.grid))
    monkeypatch.setattr(lifetime, "ForagingEvaluator", lambda chem, cfg, steps, mix: worlds.append((cfg, steps, mix)))
    context = lambda args, brain, config, init, **fields: SimpleNamespace(brain=brain, **fields)  # noqa: E731
    monkeypatch.setattr(lifetime, "stage_context", context)
    return lifetime.setup, worlds


def test_growth_replaces_the_brain_of_every_rollout(setup):
    start, worlds = setup
    ctx = start(_options(grid=(20, 10, 20), agents_per_world=4, forage_steps=7, auto_grow=True))
    ((forage, steps, mix),) = worlds
    assert (forage.grid, forage.max_agents, steps) == (Config(32, 16, 32), 4, 7)
    assert set(mix.names) == {"arid", "ecosystem", "forest", "highlands", "wetland"}
    wider = SimpleNamespace(config="wider", h_max=48)
    ctx.capacity.rebuild(wider)
    assert ctx.brain is wider and (ctx.brain_cfg, ctx.h_max) == ("wider", 48)
    assert ctx.run == ("run", wider, Config(20, 10, 20))
    assert len(worlds) == 2 and worlds[1] == worlds[0]


def test_classic_scores_do_not_resume_as_lifetime_scores(setup):
    args = SimpleNamespace(resume_population="old.npz", population=SimpleNamespace(state={"arguments": {}}))
    with pytest.raises(ValueError, match="--init-population"):
        setup[0](args)
