"""Check that stage rollouts follow growth and evaluate an earlier winner at its saved size."""

from types import SimpleNamespace

import numpy as np
import pytest

from evolutionary_neural_networks.scenarios.evaluation import comm, foraging, lifetime
from evolutionary_neural_networks.scenarios.runner.stage_runner import RunOptions, StageResult
from evolutionary_neural_networks.tensors import tree_map


def _options(**changes):
    return RunOptions(
        seed=1,
        gens=2,
        eval_every=1,
        pop=2,
        elites=1,
        mut_std=0.0,
        auto_grow=True,
        growth_patience=1,
        holdout_seeds=1,
        skip_baselines=True,
        **changes,
    )


def _grow_after_winner(ctx):
    earlier = ctx.capacity.prepare(ctx.genomes)
    best = tree_map(lambda x: x[1], earlier)
    ctx.capacity.observe(dict(hidden_near_cap_frac=1.0, synapses_mean=16))
    expanded = ctx.capacity.prepare(earlier)
    last = tree_map(lambda x: x[0], expanded)
    assert ctx.brain.config == ctx.brain_cfg == ctx.capacity.config
    assert ctx.h_max == ctx.brain_cfg.hidden_max > best["node_mask"].shape[-1] - ctx.brain_cfg.n_outputs
    return StageResult({}, {}, 0, last, best_single=best, best_genomes=earlier, best_idx=1, best_meta={"gen": 0})


@pytest.mark.parametrize("mode", ["clone", "shared"])
def test_holdout_rescores_and_resaves_the_earlier_population_at_its_original_size(monkeypatch, mode):
    ctx = foraging.setup(_options(eval_mode=mode), None)
    original = ctx.brain_cfg
    result = _grow_after_winner(ctx)
    final = ctx.brain
    saved = []

    def episode(brain, genomes, pairs, **_kwargs):
        assert brain.config == original
        assert genomes["node_mask"].shape[-1] == brain.m
        assert genomes["layer_gate"].shape[-1] + int("input_w" in genomes) == original.residual_layers
        shape = (len(pairs), *genomes["node_mask"].shape[:2])
        return np.full(shape, 3.0), np.ones(shape)

    runner = ctx.shared_evaluator if mode == "shared" else ctx.evaluator
    monkeypatch.setattr(runner, "episode", episode)
    writer = SimpleNamespace(save_checkpoint=lambda *values: saved.append(values))
    foraging.finalize(ctx, result, writer)
    ((genome, config, metadata),) = saved
    assert genome is result.best_single and config == original
    assert metadata["holdout_food_plastic"] == 3.0
    assert ctx.brain is final and ctx.brain_cfg == final.config


@pytest.mark.parametrize("mode", ["coev", "listener"])
def test_scout_follows_the_listener_only_when_they_share_a_genome(monkeypatch, mode):
    monkeypatch.setattr(comm, "CommEvaluator", lambda *args, **kw: None)
    ctx = comm.setup(_options(mode=mode), None)
    original, scout = ctx.brain_cfg, ctx.scout_brain
    result = _grow_after_winner(ctx)
    final = ctx.brain
    assert ctx.scout_brain is (final if mode == "coev" else scout)

    def interrupt(ctx, genome, schedules, **_kwargs):
        assert ctx.brain.config == original
        assert ctx.scout_brain is (ctx.brain if mode == "coev" else scout)
        raise RuntimeError("evaluation interrupted")

    monkeypatch.setattr(comm, "_eval_single", interrupt)
    with pytest.raises(RuntimeError, match="evaluation interrupted"):
        comm.build_summary(ctx, result, 0.0)
    assert ctx.brain is final and ctx.brain_cfg == final.config
    assert ctx.scout_brain is (final if mode == "coev" else scout)


def test_fixed_brains_skip_growth_but_still_reject_sparse_synapses():
    ctx = lifetime.setup(_options(architecture="gru"))
    assert getattr(ctx, "capacity", None) is None
    with pytest.raises(ValueError, match="sparse|synapses"):
        lifetime.setup(_options(architecture="gru", sparse_synapses=True))
