"""Check how inherited layer costs change training selection while task scores stay raw."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.evaluation import building, comm, foraging, lifetime, stage2, stage3
from evolutionary_neural_networks.scenarios.evolution.layer_cost import layer_cost
from evolutionary_neural_networks.scenarios.evolution.layer_trial import LayerTrials
from evolutionary_neural_networks.scenarios.evolution.paired_race import PairedRace
from evolutionary_neural_networks.scenarios.evolution.selection import MemorySelection
from evolutionary_neural_networks.scenarios.runner.stage_runner import RunOptions


def _options(**changes):
    return RunOptions(
        seed=0,
        gens=1,
        eval_every=1,
        elites=1,
        mut_std=0.0,
        pop=4,
        seeds=2,
        steps=1000,
        survival_weight=0.125,
        **changes,
    )


@pytest.fixture
def genomes():
    return {
        "id": torch.arange(4),
        "node_mask": torch.ones(4, 2),
        "conn_mask": torch.ones(4, 2, 3),
        "layer_count": torch.tensor([3, 5, 1, 3]),
        "layer_gate": torch.zeros(4, 5),
    }


class _Worlds:
    def __init__(self, food=10.0):
        self.food = food
        self.task = building.DAM

    def take_stats(self):
        return {"steps_planned": 0, "steps_run": 0}

    def episode(self, brain, grouped, pairs, **kwargs):
        food = np.full((len(pairs), *grouped["id"].shape), self.food, dtype=np.float32)
        return food, np.zeros_like(food)

    def episode_grouped(self, brain, grouped, schedules):
        food, alive = self.episode(brain, grouped, schedules)
        if grouped["id"].shape == (2, 2):
            return food, food, alive
        return food, alive, np.zeros((len(schedules), 4, 6))


def _context(**changes):
    return SimpleNamespace(
        args=_options(**changes),
        evaluator=_Worlds(),
        brain=None,
        groups=4,
        agents=1,
        brain_cfg=SimpleNamespace(n_outputs=1),
    )


def test_inherited_depth_overrides_capacity_and_legacy_genomes_use_their_full_depth(genomes):
    args = SimpleNamespace(pop=4, layer_cost=0.5)
    np.testing.assert_array_equal(layer_cost(args, genomes), [1, 2, 0, 1])
    del genomes["layer_count"]
    np.testing.assert_array_equal(layer_cost(args, genomes), [2] * 4)
    np.testing.assert_array_equal(layer_cost(args, {"fixed": torch.ones(4)}), [0] * 4)


@pytest.mark.parametrize("module", [foraging, stage2, stage3, building, comm])
def test_generation_charges_once_across_seeds_and_coevolving_partners(genomes, module):
    ctx = _context(mode="coev")
    if module is stage2:
        ctx.groups = ctx.agents = 2
    if module is comm:
        ctx.scout_brain = None
        ctx.evaluator.episode = lambda *_: {
            "group_food": np.full(8, 10.0),
            "alive": np.zeros((8, 2)),
            "trial_correct": np.zeros((8, 1)),
        }
    fitness, row = module.train_step(ctx, 0, genomes)
    np.testing.assert_array_equal(fitness, [9.75, 9.50, 10, 9.75])
    assert row["fitness_mean"] == 9.75
    assert row.get("food_mean", row.get("post_food_mean")) == 10.0


def test_normalized_survival_charges_both_hidden_neurons_and_layers(genomes):
    ctx = _context(food_weight=0.0, neuron_cost=0.01)
    fitness, _ = foraging.train_step(ctx, 0, genomes)
    np.testing.assert_array_equal(fitness, np.array([-0.012, -0.014, -0.01, -0.012], np.float32), strict=True)


def test_zero_cost_and_fixed_size_preserve_food_fitness_and_dtype(genomes):
    ctx = _context()
    for population, fee in ((genomes, 0.0), ({"id": genomes["id"]}, 0.5)):
        ctx.args = SimpleNamespace(**{**vars(ctx.args), "layer_cost": fee})
        fitness, _ = foraging.train_step(ctx, 0, population)
        np.testing.assert_array_equal(fitness, np.full(4, 10, dtype=np.float32), strict=True)


def test_memory_charges_before_elite_order_without_inventing_evidence_on_empty_worlds(genomes):
    ctx = _context(selection="memory")
    ctx.evaluator = _Worlds(food=0)
    ranks, row = foraging.train_step(ctx, 0, genomes)
    assert row["fitness_mean"] == 0
    np.testing.assert_array_equal(ranks, [0.5] * 4)
    memory = MemorySelection(elites=1, lcb_weight=0)
    prior = {"count": [3, 0, 0, 0], "total": [1.5, 0, 0, 0]}
    memory.restore(prior, 4)
    values, ages = memory.observe(ranks, cost=layer_cost(ctx.args, genomes))
    assert memory.snapshot() == prior
    np.testing.assert_allclose(values, [0.498, 0.496, 0.5, 0.498])
    assert ages == {"elite_age_max": 0, "elite_scores_mean": 0}
    assert memory.candidate(values)[0] == 2


def test_surviving_longer_without_eating_cannot_unlock_depth_with_default_food_weight(genomes):
    ctx = _context(selection="memory", layer_window=2)
    ctx.capacity = SimpleNamespace(will_widen=False)
    trials = LayerTrials(ctx.args, None)
    for gen, steps in enumerate([10, 10, 100, 100, 100, 100, 100, 100]):
        ctx.evaluator.episode = lambda *_, count=steps, **kw: (np.zeros((2, 4, 1)), np.full((2, 4, 1), count))
        ranks, row = foraging.train_step(ctx, gen, genomes)
        trials.observe(row, ranks, ctx.capacity)
        assert row["fitness_mean"] == ctx.args.survival_weight * steps
        assert not row["layer_ready"]
    assert trials.mutation.eligible is None
    assert row["layer_fitness_mean"] == 0


def test_survival_memory_ranks_foodless_genomes_per_seed_and_tracks_raw_depth_scores(genomes):
    ctx = _context(selection="memory", food_weight=0.0, agents_per_world=2)
    ctx.groups = 2
    ctx.capacity = object()

    def episode(brain, grouped, pairs, **kwargs):
        ids = np.asarray(grouped["id"])
        food = np.array([[0, 1000, 0, 0], [0, 1000, 0, 0]], dtype=np.float32)
        alive = np.array([[1000, 500, 250, 250], [750, 500, 1000, 250]], dtype=np.float32)
        return food[:, ids], alive[:, ids]

    ctx.evaluator.episode = episode
    ranks, row = foraging.train_step(ctx, 0, genomes)
    np.testing.assert_allclose(ranks, np.array([5, 3, 3.5, 0.5]) / 6)
    scores = 0.125 * np.array([0.875, 0.5, 0.625, 0.25])
    np.testing.assert_allclose(row["parent_fitness"], scores)
    assert row["layer_fitness_mean"] == row["fitness_mean"] == scores.mean()
    assert row["fitness_best"] == scores.max()
    assert row["alive_frac"] == 0.5625
    assert row["food_mean"] == 250
    assert row["food_best"] == 1000


def test_memory_preserves_raw_ranks_and_charges_once_after_averaging(genomes):
    memory = MemorySelection(elites=1, lcb_weight=0.125)
    cost = layer_cost(SimpleNamespace(pop=4, layer_cost=0.125), genomes)
    for _ in range(4):
        values, _ = memory.observe(np.array([1.0, 0.25, 0.0, 0.75]), cost=cost)
    assert memory.snapshot() == {"count": [4] * 4, "total": [4.0, 1.0, 0.0, 3.0]}
    np.testing.assert_array_equal(values, [0.6875, -0.3125, -0.0625, 0.4375])
    index, row, _ = memory.candidate(values)
    assert index == 0
    assert row == {"candidate_score_mean": 1.0, "candidate_score_count": 4}


@pytest.mark.parametrize("two_rounds", [False, True])
def test_paired_gate_pays_before_challenger_screening_and_champion_swap(genomes, two_rounds):
    options = {"finalists": 2, "finalist_seeds": 3} if two_rounds else {"paired_gate": True}
    ctx = _context(**options)
    ctx.paired_race = PairedRace(elites=1, min_swap_worlds=2)
    fitness, row = foraging.train_step(ctx, 0, genomes)
    np.testing.assert_array_equal(fitness, [0, 0, 100, 0])
    assert row["race_best_diff"] == 0.25
    assert row["race_best_n"] == (3 if two_rounds else 2)
    assert row["fitness_mean"] == (9.875 if two_rounds else 9.75)


@pytest.mark.parametrize(
    "options, expected",
    [
        ({"selection": "memory"}, [11, 12, 13, 14]),
        ({"paired_gate": True}, [10.25, 11, 12.5, 13.25]),
        ({"finalists": 2, "finalist_seeds": 3}, [21.25, -np.inf, -np.inf, 24.25]),
    ],
)
def test_depth_trials_use_individual_training_scores_without_changing_selection(genomes, options, expected):
    def episode(brain, grouped, pairs, **kwargs):
        base = 10 if len(pairs) == 2 else 20
        food = base + 2 * np.arange(len(pairs))[:, None, None] + np.asarray(grouped["id"])
        return food, np.zeros_like(food)

    def run(growing):
        ctx = _context(neuron_cost=0.0 if "selection" in options else 0.5, **options)
        ctx.evaluator.episode = episode
        if growing:
            ctx.capacity = object()
        if ctx.args.paired_gate or ctx.args.finalists:
            ctx.paired_race = PairedRace(elites=1, min_swap_worlds=2)
        fitness, row = foraging.train_step(ctx, 0, genomes)
        row.pop("train_s")
        return fitness, row

    baseline, metrics = run(False)
    selection, row = run(True)
    scores = row.pop("parent_fitness")
    np.testing.assert_array_equal(scores, expected)
    assert scores[np.isfinite(scores)].mean() == row.pop("layer_fitness_mean", row["fitness_mean"])
    np.testing.assert_array_equal(selection, baseline, strict=True)
    assert row == metrics


@pytest.mark.parametrize("finalists", [0, 2])
def test_lifetime_charges_before_screening_and_pools_shuffled_finalists_once(genomes, finalists, monkeypatch):
    ctx = _context(finalists=finalists, finalist_seeds=6 if finalists else 0)

    def measure(ctx, batch, seeds, keys):
        ids = np.asarray(batch["id"]).reshape(-1)
        scores = np.array([0.80, 0.90, 0.799, 0.798])[ids] if len(seeds) < 6 else np.full(len(ids), 0.10)
        return scores, {"fitness_mean": float(scores.mean()), "fitness_best": float(scores.max())}

    monkeypatch.setattr(lifetime, "measure", measure)
    fitness, row = lifetime.train_step(ctx, 0, genomes)
    assert row["fitness_mean"] == pytest.approx(0.82225)
    if finalists:
        np.testing.assert_allclose(fitness[[1, 2]], [0.296, 0.27475])
        assert fitness[[0, 3]].max() < fitness[2]
        assert row["fitness_best"] == pytest.approx(0.296)
        assert row["fitness_finalist_mean"] == pytest.approx(0.098)
    else:
        np.testing.assert_allclose(fitness, [0.798, 0.896, 0.799, 0.796])
        assert row["fitness_best"] == pytest.approx(0.896)
    best = {name: values[1] for name, values in genomes.items()}
    assert lifetime.evaluate_best(ctx, 0, best, genomes).key == (0.90,)


@pytest.mark.parametrize("finalists", [0, 1, 2])
def test_lifetime_keeps_the_earlier_genome_when_extra_survival_exactly_pays_for_depth(finalists, monkeypatch):
    ctx = _context(
        forage_steps=1000,
        forage_weight=0.25,
        color_periods=1,
        finalists=finalists,
        finalist_seeds=2 if finalists else 0,
    )
    genomes = {"id": torch.arange(4), "layer_count": torch.tensor([1, 2, 1, 1])}

    def no_meals(ctx, batch, seeds, keys):
        return np.zeros((2, len(seeds), len(batch["id"]), 4, 1)), np.zeros((len(seeds), 1), int)

    def forage(brain, batch, pairs):
        # Four more steps at 0.25 / 1000 cover the 0.001 fee.
        steps = np.array([500, 504, 0, 0], dtype=np.float32)[np.asarray(batch["id"])]
        alive = np.stack([steps] * len(pairs))
        return np.zeros_like(alive), alive

    monkeypatch.setattr(lifetime, "paired_choices", no_meals)
    ctx.forage = SimpleNamespace(episode=forage)
    fitness, row = lifetime.train_step(ctx, 0, genomes)
    assert fitness.argmax() == 0
    assert fitness.dtype == np.float32
    assert row["fitness_best"] == 0.125
    if finalists:
        assert row["fitness_finalist_mean"] == 0.125
    if finalists != 1:
        assert fitness[0] == fitness[1]


def test_lifetime_without_layer_fees_keeps_full_precision(genomes, monkeypatch):
    ctx = _context(layer_cost=0.0)
    scores = np.array([0.125, 0.125 + 1e-9, 0.0, 0.0])
    monkeypatch.setattr(lifetime, "measure", lambda *_: (scores.copy(), {}))
    fitness, _ = lifetime.train_step(ctx, 0, genomes)
    np.testing.assert_array_equal(fitness, scores, strict=True)


@pytest.mark.parametrize("module", [foraging, stage2, stage3, building, comm, lifetime])
def test_break_even_survival_does_not_buy_a_layer(module, monkeypatch):
    args = RunOptions(
        seed=0,
        gens=1,
        pop=2,
        elites=1,
        eval_every=1,
        mut_std=0.1,
        mode="coev",
        steps=4000,
        survival_weight=0.05,
        color_periods=1,
        forage_steps=1000,
    )
    genomes = {"layer_count": torch.tensor([1, 2])}
    base = 239 if module is lifetime else 302
    alive = np.array([[[base], [base + 4]]], np.float32)
    food = np.full_like(alive, 60)
    evaluator = _Worlds()
    evaluator.episode = lambda *_: (food, alive)
    evaluator.episode_grouped = lambda *_: (food, alive, np.zeros((1, 2, 6)))
    if module is stage2:
        evaluator.episode_grouped = lambda *_: (food, food, alive)
    if module is comm:
        evaluator.episode = lambda *_: {
            "group_food": food.reshape(2),
            "alive": alive.reshape(2, 1),
            "trial_correct": np.zeros((2, 1)),
        }
    if module is lifetime:
        monkeypatch.setattr(lifetime, "paired_choices", lambda *_: (np.zeros((2, 1, 2, 4, 1)), np.zeros((1, 1), int)))
    ctx = SimpleNamespace(
        args=args, evaluator=evaluator, forage=evaluator, brain=None, scout_brain=None, groups=2, agents=1
    )
    scores, _ = module.train_step(ctx, 0, genomes)
    assert scores[0] == scores[1]
