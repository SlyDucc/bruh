"""Check the paired lifetime rollouts and the setup of the lifetime stage."""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.scenarios.evaluation import lifetime
from evolutionary_neural_networks.scenarios.runner.stage_runner import RunOptions, StageResult
from evolutionary_neural_networks.scenarios.stage_common import train_keys, train_world_seeds, train_worlds

STEPS, SEEDS, GROUPS, AGENTS = 4, (3, 5), 3, 2


def _options(**changes):
    return RunOptions(**{"seed": 1, "gens": 1, "eval_every": 1, "elites": 1, "mut_std": 0.0, **changes})


@pytest.fixture
def paired(monkeypatch):
    """Record each rollout batch and encode its seed, schedule and genome in the choices."""
    plans = {
        3: (np.array([0, 1]), np.array([True, False]), np.full((2, 2, 3), 3)),
        5: (np.array([0, 2]), np.array([False, False]), np.full((2, 2, 3), 5)),
    }
    monkeypatch.setattr(lifetime, "build_stage2_cells", lambda grid, chem, seed, agents: ({"seed": seed}, np.zeros(3)))
    monkeypatch.setattr(lifetime, "build_batched_states", lambda *args: jnp.repeat(args[3]["seed"], args[6]))
    monkeypatch.setattr(lifetime, "schedule", lambda seed, periods, steps: plans[seed])
    alive = np.ones((2 * len(SEEDS) * GROUPS, AGENTS), bool)
    batches = []

    def run(states, genomes, starts, rules, colors):
        offset = sum(len(batch[0]) for batch in batches)
        batches.append((states, genomes, starts, rules, colors))
        np.testing.assert_array_equal(starts[:, 1], np.where(states == 3, 1, 2))
        np.testing.assert_array_equal(colors[:, 0, 0, 0], states)
        value = genomes + 100 * rules[:, :1] + 1000 * starts[:, 1:] + 10_000 * states[:, None]
        return value[:, None] + jnp.arange(STEPS)[:, None], alive[offset : offset + len(states)]

    args = _options(steps=STEPS, agents_per_world=AGENTS, color_periods=2)
    ctx = SimpleNamespace(args=args, cfg=SimpleNamespace(grid=None), chem=None, brain=None, run=run)
    return ctx, alive, batches


@pytest.mark.parametrize(("limit", "widths"), [(128, [12]), (8, [8, 4])])
def test_pairs_differ_only_in_the_hidden_rule(paired, monkeypatch, limit, widths):
    ctx, _alive, batches = paired
    monkeypatch.setattr(lifetime, "MAX_WORLDS", limit)
    genomes = np.arange(GROUPS * AGENTS).reshape(GROUPS, AGENTS)
    choices, starts = lifetime.paired_choices(ctx, genomes, SEEDS, [jnp.zeros(2)] * 2)
    assert [len(batch[0]) for batch in batches] == widths
    for states, genes, boundaries, rules, colors in batches:
        for values in (states, genes, boundaries, colors):
            np.testing.assert_array_equal(*np.split(values, 2))
        first, second = np.split(rules, 2)
        np.testing.assert_array_equal(first, ~second)
    np.testing.assert_array_equal(starts, [[0, 1], [0, 2]])
    assert choices.shape == (2, 2, GROUPS, STEPS, AGENTS)
    for rule_set, first_rules in enumerate(([1, 0], [0, 1])):
        for index, seed in enumerate(SEEDS):
            expected = genomes + 100 * first_rules[index] + 1000 * (index + 1) + 10_000 * seed
            np.testing.assert_array_equal(choices[rule_set, index], expected[:, None] + np.arange(STEPS)[:, None])


@pytest.mark.parametrize("lost_row", [0, 4, 8, 10], ids=["full", "full-inverted", "tail", "tail-inverted"])
def test_a_lost_agent_stops_the_run(paired, monkeypatch, lost_row):
    ctx, alive, _batches = paired
    monkeypatch.setattr(lifetime, "MAX_WORLDS", 8)
    alive[lost_row, 1] = False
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
    monkeypatch.setattr(
        lifetime, "make_rollout", lambda chem, brain, cfg, steps, meal_rest: ("run", brain, cfg.grid, meal_rest)
    )
    monkeypatch.setattr(lifetime, "ForagingEvaluator", lambda chem, cfg, steps, mix: worlds.append((cfg, steps, mix)))
    context = lambda args, brain, config, init, **fields: SimpleNamespace(brain=brain, **fields)  # noqa: E731
    monkeypatch.setattr(lifetime, "stage_context", context)
    return lifetime.setup, worlds


def test_growth_replaces_the_brain_of_every_rollout(setup):
    start, worlds = setup
    ctx = start(_options(grid=(20, 10, 20), agents_per_world=4, forage_steps=7, auto_grow=True, meal_rest=5))
    ((forage, steps, mix),) = worlds
    assert (forage.grid, forage.max_agents, steps) == (Config(32, 16, 32), 4, 7)
    assert set(mix.names) == {"arid", "ecosystem", "forest", "highlands", "wetland"}
    wider = SimpleNamespace(config="wider", h_max=48)
    ctx.capacity.rebuild(wider)
    assert ctx.brain is wider and (ctx.brain_cfg, ctx.h_max) == ("wider", 48)
    assert ctx.run == ("run", wider, Config(20, 10, 20), 5)
    assert len(worlds) == 2 and worlds[1] == worlds[0]


def test_classic_scores_do_not_resume_as_lifetime_scores(setup):
    args = SimpleNamespace(resume_population="old.npz", population=SimpleNamespace(state={"arguments": {}}))
    with pytest.raises(ValueError, match="--init-population"):
        setup[0](args)


@pytest.fixture
def scored(monkeypatch):
    """Record each scoring launch. A genome scores its own value, plus the bonus of its index in later launches."""
    calls = []

    def measure(ctx, genomes, seeds, keys):
        ids = np.asarray(genomes["x"])
        calls.append((ids, list(seeds), np.asarray(keys)))
        fitness = ids.reshape(-1) + (0.0 if len(calls) == 1 else 10.0 * (ids.reshape(-1) == 4))
        return fitness, {"fitness_mean": float(fitness.mean()), "fitness_best": float(fitness.max())}

    monkeypatch.setattr(lifetime, "measure", measure)
    return calls


def test_default_selection_scores_the_population_once(scored):
    args = _options(seed=7, pop=8, agents_per_world=2, elites=2, seeds=3)
    fitness, row = lifetime.train_step(SimpleNamespace(args=args), 5, {"x": jnp.arange(8.0)})
    ((ids, seeds, keys),) = scored
    assert ids.shape == (4, 2) and seeds == train_world_seeds(7, 5, 3, 10_000)
    np.testing.assert_array_equal(keys, train_keys(7, 5, 3))
    np.testing.assert_array_equal(fitness, np.arange(8.0))
    assert set(row) == {"fitness_mean", "fitness_best"}


def test_finalists_run_on_new_worlds_and_supply_every_elite(scored):
    args = _options(seed=7, pop=8, agents_per_world=2, elites=2, seeds=2, finalists=4, finalist_seeds=6)
    fitness, row = lifetime.train_step(SimpleNamespace(args=args), 5, {"x": jnp.arange(8.0)})
    (_, before, keys_before), (ids, after, keys_after) = scored
    assert ids.shape == (2, 2) and sorted(ids.reshape(-1)) == [4, 5, 6, 7]
    worlds = dict(zip(train_world_seeds(7, 5, 8, 10_000), train_keys(7, 5, 8), strict=True))
    assert len(before) == 2 and sorted(before + after) == sorted(worlds)
    for seed, key in zip(before + after, np.concatenate([keys_before, keys_after]), strict=True):
        np.testing.assert_array_equal(key, worlds[seed])
    np.testing.assert_allclose(fitness, [0, 1, 2, 3, 4 + 10 * 6 / 8, 5, 6, 7])
    # Genome 4 takes the place of genome 6 beside genome 7.
    assert (row["fitness_best"], row["fitness_finalist_mean"], row["finalist_swaps"]) == (11.5, 8.0, 1)


@pytest.mark.parametrize("run_seed", [0, 3000, 6001])
def test_first_scores_cover_every_landscape_equally(run_seed):
    firsts = [seed % 5 for gen in range(5) for seed, _ in train_worlds(run_seed, gen, 2, 8, 10_000)[:2]]
    assert np.bincount(firsts).tolist() == [2] * 5


def test_holdout_scores_the_saved_checkpoint_with_the_brain_of_its_size(scored):
    small, grown = (GrowingBrain(matter_brain_config(hidden_max=size), float_slots=64) for size in (4, 6))
    ctx = SimpleNamespace(args=_options(agents_per_world=2, holdout_seeds=3), brain=grown)
    rebuilt = []
    ctx.capacity = SimpleNamespace(rebuild=lambda brain: rebuilt.append((brain.config, brain.slots)))
    genome = {"x": np.ones(1), "node_mask": np.ones(small.m)}
    champion = {"x": np.full(1, 2.0), "node_mask": np.ones(grown.m)}
    result = StageResult({}, {}, 0, champion, best_single=genome, best_meta={"float_slots": 64})
    final = lifetime.finalize(ctx, result, None)
    assert rebuilt == [(small.config, 64), (grown.config, 64)]
    assert [seeds for _, seeds, _ in scored] == [[31_000, 31_001, 31_002]] * 2
    outcome = final.holdout_outcome
    assert (outcome["final_holdout_fitness_mean"], outcome["holdout_fitness_mean"]) == (2.0, 1.0)
    assert not any("memory_off" in name for name in outcome)
    with_memory = {**champion, "write": np.ones(1)}
    same = {**genome, "node_mask": np.ones(grown.m)}
    rebuilt.clear()
    scored.clear()
    result_with_memory = StageResult({}, {}, 0, with_memory, best_single=same, best_meta={"float_slots": 64})
    assert "final_holdout_memory_off_fitness_mean" in lifetime.finalize(ctx, result_with_memory, None).holdout_outcome
    assert len(scored) == 3
    rebuilt.clear()
    lifetime.finalize(
        ctx,
        StageResult(
            {}, {}, 0, champion, best_single={**genome, "node_mask": np.ones(grown.m)}, best_meta={"float_slots": 64}
        ),
        None,
    )
    assert not rebuilt
    ctx.args = _options(agents_per_world=2)
    assert lifetime.finalize(ctx, result, None) is result
