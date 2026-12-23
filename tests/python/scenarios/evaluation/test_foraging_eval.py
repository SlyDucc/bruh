"""Check Stage 1 foraging world alignment, spawn selection, baselines, and scoring without compiling physics."""

from __future__ import annotations

from argparse import Namespace
from types import SimpleNamespace

import numpy as np
import pytest

from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.world import WorldConfig
from evolutionary_neural_networks.scenarios.environments import EnvironmentMix, spawn
from evolutionary_neural_networks.scenarios.environments import registry as environment_registry
from evolutionary_neural_networks.scenarios.evaluation import foraging
from evolutionary_neural_networks.scenarios.evolution.placement import population_order, slot_order
from evolutionary_neural_networks.scenarios.runner.stage_runner import RunOptions, StageResult, run_stage_loop

SEED_PAIRS = [(10, 1), (20, 2)]


class _NoStats:
    """A rollout or evaluator stand-in that reports no compile time and no steps."""

    def take_stats(self):
        return {"compile_s": 0.0, "steps_run": 0, "steps_planned": 0}


@pytest.fixture
def evaluator(monkeypatch):
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=2, physics_ticks=1)
    launches = []
    compiled = []

    def cells(name, grid, chem, seed):
        assert chem == "chem" and name == "ecosystem"
        return seed

    def spawns(world_cells, chem, count, layout, seed):
        assert chem == "chem" and count == 2 and layout == "spread"
        return np.full((count, 3), world_cells, dtype=np.int32)

    def states(world_cfg, chem, brain, cells_batch, spawn_batch, keys, groups):
        assert world_cfg == cfg and chem == "chem"
        np.testing.assert_array_equal(keys, cells_batch // 10)
        assert spawn_batch.shape == (len(keys), 2, 3)
        assert len(keys) * groups <= max(groups, foraging.MAX_WORLDS)
        return np.repeat(cells_batch, groups)

    class FakeRollout(_NoStats):
        def food_alive(self, brain, state, genomes):
            if id(brain) not in compiled:
                compiled.append(id(brain))
            launches.append(len(state))
            food = np.stack([genomes + state[:, None], np.ones_like(genomes)], axis=1)
            alive = np.stack([genomes * 2, np.full_like(genomes, 3)], axis=1)
            return food.sum(axis=1), alive.sum(axis=1)

    monkeypatch.setattr(foraging, "jnp", np)
    monkeypatch.setattr(environment_registry, "build_environment_cells", cells)
    monkeypatch.setattr(foraging, "spawn_pos", spawns)
    monkeypatch.setattr(foraging, "build_batched_states", states)
    runner = foraging.ForagingEvaluator("chem", cfg, steps=5)
    runner._rollout = FakeRollout()
    return runner, launches, compiled


@pytest.mark.parametrize(("limit", "expected"), [(3, [2, 2]), (1, [1, 1, 1, 1])])
def test_whole_seed_batches_and_oversized_seeds_reuse_rollout(evaluator, monkeypatch, limit, expected):
    runner, launches, compiled = evaluator
    monkeypatch.setattr(foraging, "MAX_WORLDS", limit)
    brain = object()
    genomes = np.array([[1, 2], [3, 4]], dtype=np.float32)
    food, alive = runner.episode(brain, genomes, SEED_PAIRS)
    assert launches == expected
    assert len(compiled) == 1
    np.testing.assert_array_equal(food, [[[12, 13], [14, 15]], [[22, 23], [24, 25]]])
    np.testing.assert_array_equal(alive, [[[5, 7], [9, 11]], [[5, 7], [9, 11]]])


def test_paired_evaluation_matches_single_and_reuses_rollout(evaluator):
    runner, launches, compiled = evaluator
    brain = object()
    plastic = np.array([[2, 4]], dtype=np.float32)
    knockout = np.array([[0, 0]], dtype=np.float32)
    pair_plastic, pair_ko = runner.episode_pair_mean(brain, plastic, knockout, SEED_PAIRS)
    single_plastic = foraging._eval_mean_food(runner, brain, plastic, SEED_PAIRS)
    single_ko = foraging._eval_mean_food(runner, brain, knockout, SEED_PAIRS)
    assert pair_plastic == pytest.approx(single_plastic)
    assert pair_ko == pytest.approx(single_ko)
    assert launches == [4, 2, 2]
    assert len(compiled) == 1


def test_spawn_pos_picks_safe_interior_cells_and_rejects_shortage(monkeypatch):
    chem = SimpleNamespace(names=["air", "soil", "fire", "water"])
    material = np.zeros((5, 5, 5), dtype=np.uint8)
    material[:, 1, :] = 1  # soil floor
    material[1, 1, 1] = 2  # fire floor: unsafe
    material[2, 1, 2] = 3  # water floor: unsafe
    material[3, 2, 3] = 2  # fire in cell: unsafe
    monkeypatch.setattr(spawn, "is_passable", lambda mat, _c: (mat == 0) | (mat == 2) | (mat == 3))
    spots = foraging.spawn_pos(SimpleNamespace(material=material), chem, count=3)
    assert spots.shape == (3, 3)
    for x, y, z in spots:
        assert 1 <= x <= 3 and y == 2 and 1 <= z <= 3
        assert material[x, y, z] == 0 and material[x, y - 1, z] == 1
    with pytest.raises(ValueError, match="only 6 spawn cells"):
        foraging.spawn_pos(SimpleNamespace(material=material), chem, count=7)


def test_reactive_baseline_receives_one_group_of_agent_parameters():
    class Recorder:
        def episode(self, brain, genomes, pairs):
            if isinstance(genomes, dict):
                expected = np.broadcast_to(brain.default_params()["target_rgb"], (1, 2, 3, 3))
                np.testing.assert_array_equal(genomes["target_rgb"], expected)
                return np.full((len(pairs), 1, 2), 3.0), None
            return np.ones((len(pairs), 1, 2)), None

    random, _, blind, reactive = foraging._baselines(Recorder(), 2, 3, SEED_PAIRS)
    assert (random, blind, reactive) == (1.0, 1.0, 3.0)


@pytest.mark.parametrize("failed_control", ["RandomAgent", "BlindForager", "ReactiveForager"])
def test_required_control_failure_stops_setup(failed_control):
    class BrokenControl:
        def episode(self, brain, grouped_genomes, seed_keys):
            if type(brain).__name__ == failed_control:
                raise RuntimeError(f"{failed_control} failed")
            return np.ones((len(seed_keys), 1, 2)), None

    with pytest.raises(RuntimeError, match=f"{failed_control} failed"):
        foraging._baselines(BrokenControl(), 2, 3, SEED_PAIRS)


def test_build_summary_handles_zero_random_and_best_checkpoint():
    args = Namespace(seed=3, pop=8, agents_per_world=4, gens=2, steps=20)
    ctx = SimpleNamespace(
        args=args,
        random_food=0.0,
        random_name="local-random",
        blind_food=3.0,
        reactive_food=1.2,
        baseline_timings={"baseline_s": 2.0},
    )
    result = StageResult(best_payload=(4.0, 1.0), last_payload=(2.0, 2.0), best_gen=0, last_best_single=None)
    summary, line = foraging.build_summary(ctx, result, started=0.0)
    assert summary["stage1_pass"] is True
    assert summary["best_gen"] == 0
    assert summary["eval_food_plastic"] == 4.0
    assert (summary["best_eval_food_plastic"], summary["final_eval_food_plastic"]) == (4.0, 2.0)
    assert summary["ratio_vs_random"] == "inf"
    assert summary["knockout_ratio"] == pytest.approx(0.25)
    assert summary["baseline_s"] == 2.0 and summary["blind_food"] == 3.0
    assert "stage1_pass=True" in line and "ratio_vs_random=inf" in line


def test_environment_mix_and_spawn_layout_reach_each_seed(monkeypatch):
    """World seed `s` uses `names[s % len(names)]`, and the spawn layout and seed pass through (ADR 0024)."""
    built, spawned = [], []

    def cells(name, grid, chem, seed):
        built.append((name, seed))
        return np.full((2, 2), seed)

    def spawns(world_cells, chem, count, layout, seed):
        spawned.append((layout, seed))
        return np.zeros((count, 3), np.int32)

    monkeypatch.setattr(foraging, "jnp", np)
    monkeypatch.setattr(environment_registry, "build_environment_cells", cells)
    monkeypatch.setattr(foraging, "spawn_pos", spawns)
    monkeypatch.setattr(foraging, "build_batched_states", lambda *args: args[3])
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=2, physics_ticks=1)
    worlds = EnvironmentMix(names=("wetland", "arid"))
    runner = foraging.ForagingEvaluator("chem", cfg, steps=5, worlds=worlds, spawn="cluster")
    runner._seed_worlds([(4, 1), (7, 2)], object(), 1)
    assert built == [("wetland", 4), ("arid", 7)]
    assert spawned == [("cluster", 4), ("cluster", 7)]


def test_spawn_slot_orders_permute_the_cells_of_each_seed(monkeypatch):
    """Agent slot `k` of seed `i` starts at spawn cell `slot_orders[i][k]` (ADR 0026 rule 3)."""
    cells = np.arange(9).reshape(3, 3)
    monkeypatch.setattr(foraging, "jnp", np)
    monkeypatch.setattr(environment_registry, "build_environment_cells", lambda name, grid, chem, seed: np.zeros(1))
    monkeypatch.setattr(foraging, "spawn_pos", lambda world_cells, chem, count, layout, seed: cells + 100 * seed)
    monkeypatch.setattr(foraging, "build_batched_states", lambda *args: args[4])
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=3, physics_ticks=1)
    runner = foraging.ForagingEvaluator("chem", cfg, steps=5)
    plain = runner._seed_worlds([(1, 0), (2, 0)], object(), 1)
    np.testing.assert_array_equal(plain, [cells + 100, cells + 200])
    monkeypatch.setattr(foraging, "MAX_WORLDS", 1)
    batches = []

    def score(brain, states, genomes):
        batches.append(states)
        return states[:, :, 0], states[:, :, 1]

    monkeypatch.setattr(runner, "_food_alive", score)
    runner.episode(object(), np.zeros((1, 3)), [(1, 0), (2, 0)], slot_orders=[[2, 0, 1], [1, 2, 0]])
    assert len(batches) == 2
    mixed = np.concatenate(batches)
    np.testing.assert_array_equal(mixed, [(cells + 100)[[2, 0, 1]], (cells + 200)[[1, 2, 0]]])


class _PlacementProbe(_NoStats):
    """An evaluator that gives each genome its own value as food, plus a bonus in the second seed."""

    def __init__(self):
        self.calls = []

    def episode(self, brain, grouped_genomes, seed_keys, **kwargs):
        self.calls.append((np.asarray(grouped_genomes), [seed for seed, _key in seed_keys], kwargs))
        food = np.stack([np.asarray(grouped_genomes, np.float32), np.asarray(grouped_genomes, np.float32) + 1000])
        return food, np.ones_like(food)


def _train_ctx(selection: str):
    args = SimpleNamespace(
        seed=3, seeds=2, pop=8, agents_per_world=4, survival_weight=0.5, steps=10, selection=selection
    )
    return SimpleNamespace(args=args, evaluator=_PlacementProbe(), brain=None, groups=2)


def test_default_train_step_keeps_index_placement_and_raw_fitness():
    ctx = _train_ctx("generation")
    genomes = np.arange(8, dtype=np.float32) * 10
    fitness, row = foraging.train_step(ctx, 5, genomes)
    placed, seeds, kwargs = ctx.evaluator.calls[0]
    np.testing.assert_array_equal(placed, genomes.reshape(2, 4))
    assert seeds == [13, 14] and kwargs == {}
    np.testing.assert_allclose(fitness, genomes + 500 + 0.5)
    assert row["fitness_best"] == pytest.approx(570.5)
    assert row["train_steps_frac"] == 1.0 and row["train_compile_s"] == 0.0 and row["train_s"] >= 0.0


def test_memory_train_step_places_at_random_and_returns_rank_scores_in_population_order():
    ctx = _train_ctx("memory")
    genomes = np.arange(8, dtype=np.float32) * 10
    fitness, row = foraging.train_step(ctx, 5, genomes)
    placed, seeds, kwargs = ctx.evaluator.calls[0]
    order = population_order(3, 5, 8)
    np.testing.assert_array_equal(placed, genomes[order].reshape(2, 4))
    assert not np.array_equal(order, np.arange(8))
    np.testing.assert_array_equal(kwargs["slot_orders"], [slot_order(3, 5, 13, 4), slot_order(3, 5, 14, 4)])
    np.testing.assert_allclose(fitness, np.arange(8) / 7)
    default_row = foraging.train_step(_train_ctx("generation"), 5, genomes)[1]
    timing_keys = ("train_s", "train_compile_s", "train_steps_frac")
    assert {k: v for k, v in row.items() if k not in timing_keys} == pytest.approx(
        {k: v for k, v in default_row.items() if k not in timing_keys}
    )


class _FoodByWorld(_NoStats):
    """An evaluator whose food depends only on the world seeds, so a test can tell validation from holdout."""

    def __init__(self, holdout_food: float):
        self.holdout_food = holdout_food
        self.seeds_seen = []
        self.pair_calls = 0
        self.single_calls = 0

    def episode(self, brain, grouped_genomes, seed_keys, slot_orders=None):
        del brain, grouped_genomes, slot_orders
        seeds = [seed for seed, _key in seed_keys]
        self.seeds_seen.append(seeds)
        self.single_calls += 1
        food = self.holdout_food if seeds[0] >= foraging.HOLDOUT_SEED_BASE else 7.0
        return np.full((len(seeds), 1, 1), food, np.float32), np.ones((len(seeds), 1, 1), np.float32)

    def episode_pair_mean(self, brain, grouped_a, grouped_b, seed_keys):
        del brain, grouped_a, grouped_b
        seeds = [seed for seed, _key in seed_keys]
        self.seeds_seen.append(seeds)
        self.pair_calls += 1
        if seeds[0] >= foraging.HOLDOUT_SEED_BASE:
            return self.holdout_food, self.holdout_food / 2
        return 7.0, 3.0


def _eval_ctx(
    monkeypatch,
    holdout_seeds: int,
    holdout_food: float = 0.0,
    *,
    run_knockout: bool = False,
    holdout_every_eval: bool = False,
):
    ko_calls = []
    monkeypatch.setattr(foraging, "single_grouped", lambda genome, agents, groups: genome)
    monkeypatch.setattr(foraging, "learning_off", lambda genome: (ko_calls.append(genome), genome)[1])
    args = SimpleNamespace(
        seed=3,
        agents_per_world=4,
        run_knockout=run_knockout,
        holdout_every_eval=holdout_every_eval,
        eval_mode="clone",
    )
    return SimpleNamespace(
        args=args,
        brain=None,
        brain_cfg=matter_brain_config(),
        groups=1,
        evaluator=_FoodByWorld(holdout_food),
        eval_pairs=[(foraging.EVAL_SEED_BASE, 0)],
        holdout_pairs=foraging.holdout_pairs(holdout_seeds),
        random_food=1.0,
        ko_calls=ko_calls,
    )


def test_holdout_worlds_are_fixed_and_apart_from_train_and_eval_worlds():
    pairs = foraging.holdout_pairs(3)
    assert [seed for seed, _key in pairs] == [31_000, 31_001, 31_002]
    again = foraging.holdout_pairs(3)
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(pairs, again, strict=True))
    assert foraging.holdout_pairs(0) == []
    assert foraging.HOLDOUT_SEED_BASE > foraging.EVAL_SEED_BASE + 1000 > foraging.TRAIN_SEED_MOD


def test_evaluate_best_defaults_skip_knockout_and_defer_holdout(monkeypatch):
    ctx = _eval_ctx(monkeypatch, holdout_seeds=2, holdout_food=99.0)
    outcome = foraging.evaluate_best(ctx, 4, {}, None)
    assert ctx.evaluator.seeds_seen == [[foraging.EVAL_SEED_BASE]]
    assert ctx.ko_calls == [] and ctx.evaluator.pair_calls == 0 and ctx.evaluator.single_calls == 1
    assert outcome.row_updates == {"eval_food_plastic": 7.0}
    assert outcome.payload == (7.0, None) and outcome.key == (7.0,)
    assert outcome.checkpoint_meta["controls_measured"] == ["plastic"]
    assert "eval_food_knockout" not in outcome.checkpoint_meta
    assert set(outcome.timings) == {"validation_s", "validation_compile_s", "validation_steps_frac"}


def test_evaluate_best_with_knockout_without_holdout_keeps_both_arms(monkeypatch):
    ctx = _eval_ctx(monkeypatch, holdout_seeds=0, run_knockout=True)
    outcome = foraging.evaluate_best(ctx, 4, {}, None)
    assert ctx.evaluator.seeds_seen == [[foraging.EVAL_SEED_BASE]]
    assert len(ctx.ko_calls) == 1 and ctx.evaluator.pair_calls == 1
    assert outcome.row_updates == {"eval_food_plastic": 7.0, "eval_food_knockout": 3.0}
    assert outcome.payload == (7.0, 3.0) and outcome.key == (7.0,)
    assert outcome.checkpoint_meta["controls_measured"] == ["plastic", "learning_off"]
    assert set(outcome.timings) == {"validation_s", "validation_compile_s", "validation_steps_frac"}


@pytest.mark.parametrize("holdout_food", [0.0, 500.0])
def test_holdout_score_is_reported_and_never_decides_the_checkpoint(monkeypatch, holdout_food):
    """ADR 0026 rule 4: the checkpoint key comes from validation alone when per-eval holdout is enabled."""
    ctx = _eval_ctx(monkeypatch, holdout_seeds=2, holdout_food=holdout_food, run_knockout=True, holdout_every_eval=True)
    outcome = foraging.evaluate_best(ctx, 4, {}, None)
    assert ctx.evaluator.seeds_seen == [[foraging.EVAL_SEED_BASE], [31_000, 31_001]]
    assert outcome.key == foraging.checkpoint_key(7.0)
    assert outcome.row_updates["holdout_food_plastic"] == holdout_food
    assert outcome.row_updates["holdout_food_knockout"] == holdout_food / 2
    assert outcome.checkpoint_meta["holdout_food_plastic"] == holdout_food
    assert outcome.payload == (7.0, 3.0, holdout_food, holdout_food / 2)
    assert {"validation_s", "holdout_s", "holdout_compile_s", "holdout_steps_frac"} <= set(outcome.timings)


def test_build_summary_reports_unverified_pass_when_knockout_skipped():
    args = Namespace(seed=3, pop=8, agents_per_world=4, gens=2, steps=20)
    ctx = SimpleNamespace(
        args=args,
        random_food=1.0,
        random_name="local-random",
        blind_food=0.0,
        reactive_food=1.2,
        holdout_pairs=[(31_000, 0)] * 2,
        baseline_timings={},
    )
    result = StageResult(
        best_payload=(4.0, None),
        last_payload=(2.0, None),
        best_gen=0,
        last_best_single=None,
        holdout_outcome={"holdout_food_plastic": 3.5, "holdout_s": 1.2},
    )
    summary, line = foraging.build_summary(ctx, result, started=0.0)
    assert summary["stage1_pass"] is None
    assert summary["controls_measured"] == ["plastic"]
    assert summary["eval_food_knockout"] is None and summary["knockout_ratio"] is None
    assert summary["holdout_schedule"] == "end"
    assert summary["best_holdout_food_plastic"] == 3.5
    assert summary["best_holdout_food_knockout"] is None
    assert "final_holdout_food_plastic" not in summary
    assert "stage1_pass=unverified" in line and "eval_knockout=" not in line and "holdout_plastic=3.500" in line


def test_build_summary_reports_the_holdout_of_the_best_and_final_checkpoints():
    args = Namespace(seed=3, pop=8, agents_per_world=4, gens=2, steps=20)
    ctx = SimpleNamespace(
        args=args,
        random_food=1.0,
        random_name="local-random",
        blind_food=0.0,
        reactive_food=1.2,
        holdout_pairs=[(31_000, 0)] * 2,
        baseline_timings={},
    )
    result = StageResult(
        best_payload=(4.0, 1.0, 3.0, 0.5), last_payload=(2.0, 2.0, 2.5, 1.5), best_gen=0, last_best_single=None
    )
    summary, line = foraging.build_summary(ctx, result, started=0.0)
    assert summary["stage1_pass"] is True and summary["eval_food_plastic"] == 4.0
    assert (summary["best_holdout_food_plastic"], summary["best_holdout_food_knockout"]) == (3.0, 0.5)
    assert (summary["final_holdout_food_plastic"], summary["final_holdout_food_knockout"]) == (2.5, 1.5)
    assert summary["holdout_seeds"] == 2
    assert line.endswith("holdout_plastic=3.000 holdout_knockout=0.500")


class _SavedCheckpoints:
    """A result writer that records the generation and the genome of each saved checkpoint."""

    def __init__(self):
        self.saved = []

    def reserve(self):
        pass

    def append_row(self, row):
        pass

    def save_checkpoint(self, genome, config, metadata):
        self.saved.append((metadata["gen"], float(genome["tag"])))

    def save_final(self, *args):
        pass

    def write_summary(self, summary, config):
        pass


class _FoodByGenome(_NoStats):
    """Validation food is the tag of the genome; holdout food comes from `holdout`, a function of the tag."""

    def __init__(self, holdout):
        self._holdout = holdout
        self.holdout_calls = 0

    def episode(self, brain, grouped_genomes, seed_keys, slot_orders=None):
        del brain, slot_orders
        tag = float(grouped_genomes["tag"])
        is_holdout = seed_keys[0][0] >= foraging.HOLDOUT_SEED_BASE
        if is_holdout:
            self.holdout_calls += 1
        food = self._holdout(tag) if is_holdout else tag
        return np.full((len(seed_keys), 1, 1), food, np.float32), np.ones((len(seed_keys), 1, 1), np.float32)

    def episode_pair_mean(self, brain, plastic, knockout, seed_keys):
        del brain, knockout
        tag = float(plastic["tag"])
        is_holdout = seed_keys[0][0] >= foraging.HOLDOUT_SEED_BASE
        if is_holdout:
            self.holdout_calls += 1
        food = self._holdout(tag) if is_holdout else tag
        return food, food / 2


def _saved_checkpoints(monkeypatch, holdout, *, holdout_seeds: int = 2, holdout_every_eval: bool = False):
    """Run the stage loop with the real Stage 1 `evaluate_best` and `finalize`; return `(saved, result, evaluator)`."""
    ctx = _eval_ctx(monkeypatch, holdout_seeds=holdout_seeds, holdout_every_eval=holdout_every_eval)
    ctx.evaluator = _FoodByGenome(holdout)
    scores = [[0.1, 0.9, 0.2, 0.3], [0.9, 0.1, 0.2, 0.3], [0.1, 0.2, 0.9, 0.3], [0.9, 0.2, 0.3, 0.1]]
    writer = _SavedCheckpoints()
    result = run_stage_loop(
        args=RunOptions(
            seed=0,
            gens=len(scores),
            eval_every=1,
            elites=1,
            mut_std=0.0,
            holdout_seeds=holdout_seeds,
            holdout_every_eval=holdout_every_eval,
        ),
        brain_cfg=matter_brain_config(),
        mutate_fn=lambda key, genome, std: {**genome, "tag": genome["tag"] + 10.0},
        genomes={"tag": np.arange(4, dtype=np.float32), "node_mask": np.ones((4, 2)), "conn_mask": np.ones((4, 2, 3))},
        writer=writer,
        started=0.0,
        train_step=lambda gen, genomes: (np.asarray(scores[gen], np.float32), {}),
        evaluate_best=lambda gen, best, genomes: foraging.evaluate_best(ctx, gen, best, genomes),
        format_row=lambda row: "",
        h_max=1,
        n_out=1,
    )
    during_loop = ctx.evaluator.holdout_calls
    finalized = foraging.finalize(ctx, result, writer)
    return writer.saved, finalized, during_loop, ctx.evaluator.holdout_calls


def test_holdout_runs_once_after_selection_on_earlier_winner_and_zero_when_disabled(monkeypatch):
    """#276: zero holdout calls during selection, zero when disabled, and one call on the earlier winner."""
    saved, result, during_loop, total_calls = _saved_checkpoints(
        monkeypatch, holdout=lambda tag: 100.0 + tag, holdout_seeds=2, holdout_every_eval=False
    )
    assert during_loop == 0 and total_calls == 1
    assert result.best_gen == 2  # winner predates the final generation (gen 3)
    winner_tag = float(result.best_single["tag"])
    assert result.holdout_outcome["holdout_food_plastic"] == pytest.approx(100.0 + winner_tag)
    assert [gen for gen, _tag in saved[:2]] == [0, 2]
    _saved0, result0, during0, total0 = _saved_checkpoints(
        monkeypatch, holdout=lambda tag: 100.0 + tag, holdout_seeds=0, holdout_every_eval=False
    )
    assert during0 == 0 and total0 == 0 and result0.holdout_outcome is None


def test_holdout_cannot_change_the_saved_checkpoints_of_a_run(monkeypatch):
    """ADR 0026 rule 4 in the loop: the same checkpoints are saved whatever the holdout worlds report."""
    saved = _saved_checkpoints(monkeypatch, holdout=lambda tag: 0.0, holdout_every_eval=True)[0]
    assert [gen for gen, _tag in saved] == [0, 2]  # validation food rises at these generations only
    assert (
        _saved_checkpoints(monkeypatch, holdout=lambda tag: 1000.0 - 100.0 * tag, holdout_every_eval=True)[0] == saved
    )
    assert _saved_checkpoints(monkeypatch, holdout=lambda tag: 100.0 * tag, holdout_every_eval=True)[0] == saved


def test_streamed_pairs_keep_seeds_whole_and_weight_short_tail(evaluator, monkeypatch):
    runner, launches, _ = evaluator
    brain = object()
    seeds = [(10 * i, i) for i in range(1, 6)]
    plastic = np.array([[2, 4], [3, 7]], dtype=np.float32)
    knockout = np.zeros_like(plastic)
    builds = []

    def states(pairs, selected_brain, groups, slot_orders=None):
        assert selected_brain is brain and groups == 2
        builds.append(list(pairs))
        return np.array([key**2 + group for _, key in pairs for group in range(groups)])

    monkeypatch.setattr(runner, "_seed_worlds", states)
    expected = tuple(foraging._eval_mean_food(runner, brain, g, seeds) for g in (plastic, knockout))
    builds.clear()
    launches.clear()
    monkeypatch.setattr(foraging, "MAX_WORLDS", 8)
    assert runner.episode_pair_mean(brain, plastic, knockout, seeds) == expected
    assert builds == [seeds[:2], seeds[2:4], seeds[4:]]
    assert launches == [8, 8, 4]


def test_gpu_prefetch_reuses_only_matching_terrain_across_validation(evaluator, monkeypatch):
    """The next generation uses fresh keys and slot order, even when training seeds wrap around."""
    runner, launches, _ = evaluator
    args = SimpleNamespace(
        seed=9998, seeds=2, gens=2, pop=4, agents_per_world=2, survival_weight=0.5, steps=5, selection="memory"
    )
    ctx = SimpleNamespace(args=args, evaluator=runner, groups=2, brain=object())
    genomes = np.arange(4, dtype=np.float32)
    built, seen = [], []

    def terrain(seeds):
        built.append(seeds)
        return np.array(seeds), [np.array([[0, 0, 0], [1, 1, 1]]) for _ in seeds]

    def states(cfg, chem, brain, cells, spawns, keys, groups):
        seen.append((cells.tolist(), spawns[:, :, 0].tolist(), keys.tolist()))
        return np.repeat(cells, groups)

    monkeypatch.setattr(foraging.jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(foraging, "train_keys", lambda seed, gen, count: [gen, gen + 1])
    monkeypatch.setattr(foraging, "build_batched_states", states)
    monkeypatch.setattr(runner, "_terrain", terrain)
    foraging.train_step(ctx, 0, genomes)
    assert sorted(built) == [(0, 1), (9998, 9999)]
    runner.episode(ctx.brain, genomes.reshape(2, 2), [(10000, 42)])
    foraging.train_step(ctx, 1, genomes)
    assert built[-1] == (10000,) and len(built) == 3
    assert launches == [4, 2, 4]
    assert seen[-1] == ([0, 1], [slot_order(args.seed, 1, s, 2).tolist() for s in (0, 1)], [1, 2])


def test_prefetched_terrain_error_reaches_the_requesting_batch(evaluator, monkeypatch):
    runner, _, _ = evaluator

    def broken(seeds):
        raise ValueError("failed to build terrain")

    monkeypatch.setattr(runner, "_terrain", broken)
    with runner._prefetch((10, 20)):
        pass
    with pytest.raises(ValueError, match="failed to build terrain"):
        runner._seed_worlds(SEED_PAIRS, object(), 1)


def test_gpu_prefetch_stays_one_batch_ahead_through_short_tail(evaluator, monkeypatch):
    runner, launches, _ = evaluator
    monkeypatch.setattr(foraging, "MAX_WORLDS", 4)
    monkeypatch.setattr(foraging.jax, "default_backend", lambda: "gpu")
    terrain = runner._terrain
    built = []

    def record(seeds):
        built.append(seeds)
        return terrain(seeds)

    monkeypatch.setattr(runner, "_terrain", record)
    pairs = [(10 * i, i) for i in range(1, 6)]
    genomes = np.array([[1, 2], [3, 4]], dtype=np.float32)
    food, _ = runner.episode(object(), genomes, pairs)
    assert launches == [4, 4, 2]
    assert built == [(10, 20), (30, 40), (50,)]
    np.testing.assert_array_equal(food, [genomes + seed + 1 for seed, _ in pairs])
