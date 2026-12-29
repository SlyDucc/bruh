"""Check the Stage 1 rank scores, shared-world scores, end-of-run holdout, and setup wiring."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.evaluation import competitive, foraging, foraging_race
from evolutionary_neural_networks.scenarios.evolution.placement import population_order, slot_order
from evolutionary_neural_networks.scenarios.runner.stage_runner import RunOptions, StageResult
from evolutionary_neural_networks.scenarios.world import WorldConfig
from evolutionary_neural_networks.sim_adapter.cells import Config

# Rows are world seeds. In the first world every genome eats far more than in the second.
FOOD = np.array([[1000.0, 1010.0, 1020.0, 1030.0], [3.0, 2.0, 1.0, 1.0]])
ALIVE = np.array([[10.0, 10.0, 10.0, 10.0], [10.0, 10.0, 0.0, 40.0]])


class _Worlds:
    """Give each genome the food and life of its tag, and record the tags and the slot orders."""

    def __init__(self, *config):
        self.config, self.calls = config, []

    def take_stats(self):
        return {"steps_run": 0, "steps_planned": 0}

    def episode(self, brain, genomes, seed_keys, slot_orders=None):
        tags = np.asarray(genomes["tag"])
        self.calls.append((tags, [seed for seed, _key in seed_keys], slot_orders))
        shown = tags.astype(int) % 4
        off = np.where(tags >= 4, 0.5, 1.0)  # A knockout genome keeps its tag plus 4 and eats half.
        return FOOD[:, shown] * off, ALIVE[:, shown]

    def episode_pair_mean(self, brain, genomes, knockout, seed_keys):
        return tuple(float(self.episode(brain, arm, seed_keys)[0].mean()) for arm in (genomes, knockout))


def _options(**changes):
    return RunOptions(
        **{"seed": 3, "gens": 9, "eval_every": 1, "elites": 1, "mut_std": 0.0, "pop": 4, "steps": 100, **changes}
    )


def test_memory_scores_rank_each_world_with_survival():
    args = _options(seeds=2, agents_per_world=2, survival_weight=0.1, selection="memory")
    ctx = SimpleNamespace(args=args, evaluator=_Worlds(), brain=None, groups=2)
    fitness, row = foraging.train_step(ctx, 5, {"tag": torch.arange(4.0)})
    # The ranks are 0 1 2 3 and 2 1 0 3: survival lifts the last genome of the second world from a tie to the top.
    np.testing.assert_allclose(fitness, np.array([1.0, 1.0, 1.0, 3.0]) / 3)
    assert row["alive_frac"] == pytest.approx(ALIVE.mean() / 100)


def _ctx(monkeypatch, mode, **changes):
    monkeypatch.setattr(foraging, "learning_off", lambda genome: {"tag": genome["tag"] + 4})
    monkeypatch.setattr(competitive, "learning_off", lambda genome: {"tag": genome["tag"] + 4})
    args = _options(eval_mode=mode, run_knockout=True, survival_weight=0.1, **changes)
    pairs = [(31_000, 0), (31_001, 0)]
    worlds = _Worlds()
    ctx = SimpleNamespace(args=args, brain=None, brain_cfg="config", groups=1, random_food=1.0)
    ctx.evaluator = ctx.shared_evaluator = worlds
    ctx.eval_pairs = ctx.holdout_pairs = pairs
    return ctx, worlds


def test_shared_scores_belong_to_the_candidate(monkeypatch):
    """The placement is random, so each score must return to its genome, for the candidate and its knockout."""
    ctx, worlds = _ctx(monkeypatch, "shared")
    genomes = {"tag": torch.arange(4.0)}
    row = foraging.evaluate_best(ctx, 6, {"tag": torch.tensor(3.0)}, genomes).row_updates
    assert row["eval_food_plastic"] == FOOD[:, 3].mean()
    assert row["eval_food_knockout"] == FOOD[:, 3].mean() / 2
    assert row["eval_alive_frac"] == ALIVE[:, 3].mean() / 100
    assert row["eval_competitive_rank"] == 1.0
    for _tags, seeds, slots in worlds.calls:
        np.testing.assert_array_equal(slots, [slot_order(3, 6, seed, 4) for seed in seeds])
    np.testing.assert_array_equal(worlds.calls[0][0][0], population_order(3, 6, 4))
    np.testing.assert_array_equal(np.sort(worlds.calls[1][0][0]), [0, 1, 2, 7])


def test_large_shared_worlds_use_parallel_actions():
    base = WorldConfig(grid=Config(8, 8, 8))
    flags = [competitive.shared_world_config(base, pop).body.parallel_actions for pop in (15, 16)]
    assert flags == [False, True]


@pytest.mark.parametrize("mode", ["clone", "shared"])
def test_end_holdout_scores_and_saves_the_best_checkpoint(monkeypatch, mode):
    ctx, worlds = _ctx(monkeypatch, mode)
    saved = []
    writer = SimpleNamespace(save_checkpoint=lambda *args: saved.append(args))
    best, last = {"tag": torch.tensor(2.0)}, {"tag": torch.tensor(1.0)}
    result = StageResult(
        best_payload=(9.0, 1.0),
        last_payload=(5.0, 1.0),
        best_gen=4,
        last_best_single=last,
        best_single=best,
        best_genomes={"tag": torch.arange(4.0)},
        best_idx=2,
        best_meta={"gen": 4, "eval_food_plastic": 9.0},
    )
    final = foraging.finalize(ctx, result, writer)
    assert final.holdout_outcome["holdout_food_plastic"] == FOOD[:, 2].mean()
    assert final.holdout_outcome["holdout_food_knockout"] == FOOD[:, 2].mean() / 2
    if mode == "shared":
        np.testing.assert_array_equal(worlds.calls[0][2], [slot_order(3, 4, seed, 4) for seed in (31_000, 31_001)])
    ((genome, config, meta),) = saved
    assert genome is best and config == "config" and meta == final.best_meta
    assert meta["gen"] == 4 and meta["holdout_food_plastic"] == FOOD[:, 2].mean()


def test_all_baselines_run_in_every_validation_world():
    pairs, calls = [(10_000, 0), (10_001, 0), (10_002, 0)], []

    def episode(brain, genomes, seed_keys):
        copies = len(genomes["target_rgb"] if isinstance(genomes, dict) else genomes)
        calls.append((type(brain).__name__, copies, seed_keys))
        return np.array([[len(calls)]]), None

    random_food, _name, blind_food, reactive_food = foraging._baselines(SimpleNamespace(episode=episode), 2, 16, pairs)
    assert (random_food, blind_food, reactive_food) == (1.0, 2.0, 3.0)
    assert calls == [("RandomAgent", 1, pairs), ("BlindForager", 16, pairs), ("ReactiveForager", 1, pairs)]


@pytest.mark.parametrize(
    ("mode", "eval_groups", "grid", "copies"),
    [
        ("clone", None, Config(12, 10, 12), 4),
        ("clone", 2, Config(12, 10, 12), 2),
        ("shared", 2, Config(16, 10, 16), 4),
    ],
)
def test_controls_use_the_validation_grid_and_blind_copy_count(monkeypatch, mode, eval_groups, grid, copies):
    calls = []

    def episode(self, brain, genomes, pairs):
        shape = (genomes["target_rgb"] if isinstance(genomes, dict) else genomes).shape[:2]
        calls.append((type(brain).__name__, self._cfg.grid, self._cfg.max_agents, shape))
        return np.zeros((len(pairs), *shape)), None

    monkeypatch.setattr(foraging.ForagingEvaluator, "episode", episode)
    monkeypatch.setattr(foraging, "stage_context", lambda *args, **fields: SimpleNamespace(**fields))
    args = _options(
        pop=8, agents_per_world=2, grid=(12, 10, 12), eval_grid=(16, 10, 16), eval_mode=mode, eval_groups=eval_groups
    )
    ctx = foraging.setup(args, "chem")
    assert ctx.groups == 4 and ctx.evaluator._cfg.grid == Config(12, 10, 12)
    assert calls == [
        ("RandomAgent", grid, 2, (1, 2)),
        ("BlindForager", grid, 2, (copies, 2)),
        ("ReactiveForager", grid, 2, (1, 2)),
    ]


def test_setup_wires_the_worlds_of_each_phase(monkeypatch):
    monkeypatch.setattr(foraging, "ForagingEvaluator", _Worlds)
    monkeypatch.setattr(foraging, "make_brain", lambda config: None)
    monkeypatch.setattr(foraging, "_baselines", lambda *args: (1.0, "random", 2.0, 3.0))
    monkeypatch.setattr(foraging, "stage_context", lambda *args, **fields: SimpleNamespace(**fields))
    args = _options(pop=16, agents_per_world=4, eval_seeds=3, eval_mode="shared", grid=(8, 8, 8), fluid_flow=True)
    ctx = foraging.setup(replace(args, eval_grid=(16, 10, 16), holdout_seeds=2), "chem")
    train, shared = ctx.evaluator.config[1], ctx.shared_evaluator.config[1]
    assert (train.grid, train.max_agents, train.fluid_flow) == (Config(8, 8, 8), 4, True)
    assert (shared.grid, shared.max_agents, shared.fluid_flow) == (Config(16, 10, 16), 16, True)
    assert ctx.groups == 4
    assert [seed for seed, _key in ctx.eval_pairs] == [10_000, 10_001, 10_002]
    assert [seed for seed, _key in ctx.holdout_pairs] == [31_000, 31_001]
    other = foraging.setup(replace(args, seed=4), "chem")
    assert not np.array_equal(ctx.eval_pairs[0][1], other.eval_pairs[0][1])


def test_finalists_use_their_own_placement_stream_and_restore_subset_order():
    worlds = _Worlds()
    ctx = SimpleNamespace(args=_options(agents_per_world=2), evaluator=worlds, brain=None)
    indices = np.array([2, 0, 3, 1])
    pairs = [(21, None), (22, None)]
    food, alive = foraging_race.placed_subset(ctx, 6, {"tag": torch.arange(4)}, indices, pairs)
    seed = ctx.args.seed + 101
    tags, _, slots = worlds.calls[0]
    np.testing.assert_array_equal(tags.ravel(), indices[population_order(seed, 6, 4)])
    np.testing.assert_array_equal(slots, [slot_order(seed, 6, world, 2) for world, _ in pairs])
    np.testing.assert_array_equal(food, FOOD[:, indices].reshape(2, 2, 2))
    np.testing.assert_array_equal(alive, ALIVE[:, indices].reshape(2, 2, 2))
