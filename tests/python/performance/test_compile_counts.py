"""Catch recompilation of viewer steps and equal-shape Stage 1 launches (issue 278)."""

import runpy
import tomllib
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import jax
import pytest

from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.brains.registry import make_brain
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.scenarios.evaluation import foraging as foraging_eval
from evolutionary_neural_networks.scenarios.runner.stage_runner import RunOptions
from evolutionary_neural_networks.scenarios.stage_common import random_population
from evolutionary_neural_networks.viewer.matter_sim import MatterSimConfig, MatterSimulation

HERE = Path(__file__).resolve().parent
BUDGET = tomllib.loads((HERE / "budgets.toml").read_text())
pytestmark = pytest.mark.xdist_group("world")


def test_gate_matches_stage1(monkeypatch):
    experiments = HERE.parents[2] / "experiments"
    monkeypatch.syspath_prepend(str(experiments / "gates"))  # as when Python runs the script
    parse_stage = runpy.run_path(str(experiments / "evolve/stage1.py"))["parse_args"]
    stage = parse_stage([])
    assert stage.physics_ticks == 1
    assert parse_stage(["--physics-ticks", "4"]).physics_ticks == 4
    gate = runpy.run_path(str(experiments / "gates/gate5_speed.py"))["parse_args"]([])
    for name in ("pop", "agents_per_world", "elites", "seeds", "steps", "physics_ticks", "grid"):
        assert getattr(stage, name) == getattr(gate, name), name


def test_scheduled_ticks_count_conditions_and_final_holdout():
    ticks = runpy.run_path(str(HERE / "check_stage1.py"))["scheduled_ticks"]
    parse = runpy.run_path(str(HERE.parents[2] / "experiments/evolve/stage1.py"))["parse_args"]
    args = parse(["--selection", "memory", "--gens", "4", "--eval-every", "2"])
    unit = args.pop // args.agents_per_world * args.steps * args.physics_ticks
    train = unit * args.seeds
    validation = unit * args.eval_seeds
    holdout = unit * args.holdout_seeds
    # Validation runs at generations 0, 2 and 3.
    assert ticks(args) == (train, validation, holdout, 4 * train + 3 * validation + holdout)
    args.holdout_every_eval = True
    assert ticks(args)[-1] == 4 * train + 3 * (validation + holdout)
    args.run_knockout = True
    assert ticks(args)[-1] == 4 * train + 6 * (validation + holdout)


@contextmanager
def _backend_compiles():
    events = []

    def record(name, duration, **kwargs):
        if name == "/jax/core/compile/backend_compile_duration":
            events.append(duration)

    jax.monitoring.register_event_duration_secs_listener(record)
    try:
        yield events
    finally:
        jax.monitoring.unregister_event_duration_listener(record)


@pytest.mark.parametrize(
    "settings",
    [{}, {"architecture": "gru"}, {"synapse_levels": 7, "synapse_slots": 32}],
    ids=["growing", "gru", "list"],
)
def test_fresh_brains_with_equal_config_reuse_the_population_initializer(settings):
    config = replace(matter_brain_config(hidden_max=2), **settings)
    jax.block_until_ready(random_population(make_brain(config), 2, 7))
    with _backend_compiles() as events:
        jax.block_until_ready(random_population(make_brain(config), 2, 8))
    assert not events


def test_viewer_reuses_step():
    sim = MatterSimulation(MatterSimConfig(size_x=8, size_y=8, size_z=8, num_agents=2, physics_ticks=1))
    sim.step_once()
    step = sim._step_fn
    assert hasattr(step, "_cache_size"), "The viewer must keep its jitted step between frames (issue 278)"
    with _backend_compiles() as events:
        sim.step_once()
        sim.step_once()
    assert sim._step_fn is step
    assert step._cache_size() == BUDGET["compilations_per_shape"]
    assert not events


def test_training_and_checkpoint_share_rollout(monkeypatch):
    monkeypatch.setattr(foraging_eval, "_baselines", lambda *args: (0.0, "stub", 0.0, 0.0))
    args = RunOptions(
        seed=0,
        gens=2,
        eval_every=2,
        elites=1,
        mut_std=0.05,
        grid=(8, 8, 8),
        pop=4,
        agents_per_world=2,
        steps=8,
        physics_ticks=1,
        seeds=2,
        eval_seeds=2,
    )
    ctx = foraging_eval.setup(args, compile_catalog())
    foraging_eval.train_step(ctx, 0, ctx.genomes)
    compiled = ctx.evaluator._rollout._compiled.copy()
    assert len(compiled) == BUDGET["compilations_per_shape"]
    foraging_eval.train_step(ctx, 1, ctx.genomes)
    assert ctx.evaluator._rollout._compiled == compiled
    best = jax.tree.map(lambda x: x[0], ctx.genomes)
    foraging_eval.evaluate_best(ctx, 1, best, ctx.genomes)
    assert ctx.evaluator._rollout._compiled == compiled
