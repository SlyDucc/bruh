"""Check that both generation benchmarks evaluate and mutate the requested brain."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.io import ARCHITECTURES, matter_brain_config
from evolutionary_neural_networks.brains.registry import make_brain
from evolutionary_neural_networks.scenarios.stage_common import random_population
from sim.cells import Config

EXPERIMENTS = Path(__file__).resolve().parents[3] / "experiments"
NATIVE = ["--scope", "generation", "--out", "generation.json"]
pytestmark = pytest.mark.xdist_group("world")


@pytest.fixture
def benchmarks(monkeypatch):
    monkeypatch.syspath_prepend(str(EXPERIMENTS / "gates"))
    native = runpy.run_path(str(EXPERIMENTS / "benchmarks/sim_physics.py"))
    gate = runpy.run_path(str(EXPERIMENTS / "gates/gate5_speed.py"))
    return native, gate


def test_generation_defaults_to_growing(benchmarks):
    native, gate = benchmarks
    assert native["parse_args"](NATIVE).architecture == gate["parse_args"]([]).architecture == "growing"
    with pytest.raises(SystemExit):
        native["parse_args"](["--scope", "physics", "--architecture", "gru", "--out", "physics.json"])


def test_gate_keeps_a_report_for_each_architecture(benchmarks):
    _, gate = benchmarks
    parse = gate["parse_args"]
    assert parse([]).out.name == "matter_gate5.json"
    assert parse(["--architecture", "gru"]).out.name == "matter_gate5_gru.json"
    assert parse(["--architecture", "gru", "--out", "test.json"]).out == Path("test.json")
    args = parse(["--architecture", "gru", "--no-write"])
    assert gate["emit_report"](args, {})["architecture"] == "gru"


def test_generation_rates_use_the_median_latency(benchmarks, monkeypatch):
    native, _ = benchmarks
    args = native["parse_args"]([*NATIVE, "--reps", "5", "--steps", "2"])
    measure = native["measure"]
    times = iter([0, 1, 1, 3, 3, 7, 7, 15, 15, 35])
    monkeypatch.setitem(measure.__globals__, "time", SimpleNamespace(monotonic_ns=lambda: next(times) * 1_000_000))
    report = {"order": [], "native": {"samples_ms": [], "allocations": []}}
    value = jnp.ones(1)
    measure(args, report, ["native"], {"native": lambda x: x}, (value,), {"native": value})
    assert report["native"]["samples_ms"] == [1, 2, 4, 8, 20]
    assert report["native"]["generations_per_sec"] == 250
    assert report["native"]["world_steps_per_sec"] == args.worlds * args.steps * 250


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_both_generations_return_the_selected_genome_layout(benchmarks, architecture, chem, monkeypatch):
    native, gate = benchmarks
    options = ["--architecture", architecture, "--grid", "8", "8", "8", "--steps", "1", "--seeds", "2", "--elites", "1"]
    replay = native["parse_args"]([*NATIVE, *options, "--worlds", "2", "--agents", "2"])
    speed = gate["parse_args"]([*options, "--pop", "2", "--agents-per-world", "2"])

    def fixed_rollout(state, genes, chem, brain, config, steps, rate_start_tick):
        assert brain.config.architecture == architecture
        return state, {"reward_delta": jnp.zeros((steps, config.max_agents))}

    spots = np.array([[1, 1, 1], [2, 1, 2]], dtype=np.int32)
    for setup in (native["generation"], gate["_setup_run"]):
        monkeypatch.setitem(setup.__globals__, "build_demo_cells", lambda grid, chem, seed: (None, spots))
        monkeypatch.setitem(setup.__globals__, "run_steps", fixed_rollout)
    monkeypatch.setitem(gate["_setup_run"].__globals__, "compile_catalog", lambda: chem)

    def replay_generation():
        inputs, build = native["generation"](replay, chem, Config(*replay.grid))
        return build()(*inputs)

    def gate_generation():
        ctx = gate["_setup_run"](speed)
        batch = gate["world_genomes"](ctx.genomes, ctx.groups, speed.seeds, speed.agents_per_world)
        fitness = ctx.reduce_fitness(ctx.eval_gen(ctx.states, batch))
        return ctx.evolve_gen(ctx.genomes, fitness, jax.random.PRNGKey(12345))

    brain = make_brain(matter_brain_config(architecture=architecture))
    expected = jax.eval_shape(lambda: random_population(brain, 2, 0))
    scores, ticks, children = jax.eval_shape(replay_generation)
    assert scores.shape == ticks.shape == (2,)
    assert children == jax.eval_shape(gate_generation) == expected
