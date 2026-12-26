"""Check the selected brain, generation timing boundaries and reported rates."""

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


class _Clock:
    now = 0

    def perf_counter(self):
        return self.now

    def spend(self, seconds):
        self.now += seconds

    def deferred(self, value, seconds):
        ready_at = self.now + seconds
        return SimpleNamespace(value=value, block_until_ready=lambda: self.spend(max(0, ready_at - self.now)))


class _Kernel:
    def __init__(self, clock, run, compile_s):
        self.clock = clock
        self.run = run
        self.compile_s = compile_s

    def lower(self, *args):
        return self

    def compile(self):
        self.clock.spend(self.compile_s)
        self.compile_s = 0
        return self

    def memory_analysis(self):
        return SimpleNamespace(temp_size_in_bytes=64)

    def __call__(self, *args):
        self.compile()
        return self.run(*args)


@pytest.fixture
def gate_clock(benchmarks, monkeypatch):
    _, gate = benchmarks
    clock = _Clock()
    split = jax.random.split

    def split_key(key):
        clock.spend(2)
        return split(key)

    monkeypatch.setattr(jax.random, "split", split_key)
    monkeypatch.setitem(gate["_time_generation"].__globals__, "time", clock)
    monkeypatch.setitem(gate["compare_generations"].__globals__, "time", clock)
    return clock


def test_gate_counts_grouping_seed_reduction_and_final_wait(benchmarks, gate_clock, monkeypatch):
    _, gate = benchmarks
    args = gate["parse_args"](["--smoke", "--no-write"])
    keys = []

    def group(genomes, *args):
        gate_clock.spend(3)
        return genomes.value

    def evaluate(states, batch):
        return gate_clock.deferred(batch, 7)

    def reduce(scores):
        gate_clock.spend(11)
        return scores.value

    def evolve(genomes, fitness, key):
        keys.append(np.asarray(key))
        assert fitness == genomes.value
        return gate_clock.deferred(genomes.value + 1, 13)

    run = gate["_time_generation"]
    monkeypatch.setitem(run.__globals__, "world_genomes", group)
    ctx = SimpleNamespace(
        states=0,
        genomes=gate_clock.deferred(0, 0),
        groups=4,
        eval_gen=_Kernel(gate_clock, evaluate, 100),
        reduce_fitness=reduce,
        evolve_gen=_Kernel(gate_clock, evolve, 200),
    )
    assert run(ctx, args) == (100, 200, [12], [24], {"eval": 64, "evolve": 64})
    master, warm = jax.random.split(jax.random.PRNGKey(12345))
    _, measured = jax.random.split(master)
    np.testing.assert_array_equal(keys, [warm, measured])


def test_gate_reports_rates_for_the_whole_generation(benchmarks):
    _, gate = benchmarks
    args = gate["parse_args"](["--no-write", "--gens", "3"])
    args.peak_bytes = None
    report = gate["_write_report"](args, 64, 10, 20, [0.75, 1.5, 5.0], [0.25, 0.5, 1.0], None, movement="cpp")
    assert report["generation_s"] == [1.0, 2.0, 6.0]
    assert report["mean_gen_s"] == 3.0
    assert report["median_gen_s"] == 2.0
    assert report["iqr_gen_s"] == 2.5
    assert report["generations_per_sec"] == 0.5
    assert report["world_steps_per_sec"] == 64 * args.steps * 0.5
    assert report["projected_minutes"] == 3.0 * args.target_gens / 60


@pytest.mark.parametrize("bad_time", [0.0, -1.0, np.inf, np.nan])
def test_gate_rejects_invalid_generation_times(benchmarks, bad_time):
    _, gate = benchmarks
    args = gate["parse_args"](["--no-write", "--gens", "3"])
    with pytest.raises(ValueError, match="finite and positive"):
        gate["generation_stats"](args, 64, [1.0, 1.0, bad_time])


@pytest.fixture
def paired_gate(benchmarks, gate_clock, monkeypatch):
    _, gate = benchmarks
    args = gate["parse_args"](["--compare-move", "4", "--no-write", "--gens", "2"])
    compare = gate["compare_generations"]
    order = []

    def group(genomes, *args):
        gate_clock.spend(3)
        return genomes

    def evaluate(seconds):
        def run(states, batch):
            order.append(seconds)
            gate_clock.spend(seconds)
            return batch

        return _Kernel(gate_clock, run, 100)

    def reduce(scores):
        gate_clock.spend(11)
        return scores

    def evolve(genomes, fitness, key):
        gate_clock.spend(13)
        return genomes + 1

    monkeypatch.setitem(compare.__globals__, "world_genomes", group)
    ctx = SimpleNamespace(
        config=gate["WorldConfig"](Config(*args.grid)),
        states=0,
        genomes=np.zeros(1),
        worlds=64,
        groups=16,
        evaluator=lambda cfg: evaluate(7),
        eval_gen=evaluate(5),
        reduce_fitness=reduce,
        evolve_gen=evolve,
    )
    return compare, ctx, args, order


def test_comparison_counts_shared_preparation_and_evolution_once_per_path(paired_gate):
    compare, ctx, args, order = paired_gate
    report = compare(ctx, args)
    assert order == [7, 5, 5, 7, 7, 5]
    assert report["full"]["generation_s"] == [34, 34]
    assert report["sparse"]["generation_s"] == [36, 36]
    assert report["full"]["world_steps_per_sec"] == 64 * args.steps / 34
    assert report["speedup"] == 34 / 36


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_comparison_stops_before_evolving_on_matching_nonfinite_scores(paired_gate, value):
    compare, ctx, args, _ = paired_gate
    ctx.genomes.fill(value)
    ctx.evolve_gen = lambda *args: pytest.fail("attempted to evolve invalid scores")
    with pytest.raises(ValueError, match="nonfinite fitness"):
        compare(ctx, args)
