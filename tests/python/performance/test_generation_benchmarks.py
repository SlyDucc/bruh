"""Check the selected brain, generation timing boundaries and reported rates."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.io import ARCHITECTURES, matter_brain_config
from evolutionary_neural_networks.brains.registry import make_brain
from evolutionary_neural_networks.scenarios.stage_common import random_population
from evolutionary_neural_networks.scenarios.world import WorldConfig
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.tensors import tree_map
from evolutionary_neural_networks.viewer import matter_sim

EXPERIMENTS = Path(__file__).resolve().parents[3] / "experiments"
NATIVE = ["--scope", "generation", "--out", "generation.json"]
pytestmark = pytest.mark.xdist_group("world")


@pytest.fixture
def benchmarks():
    native = runpy.run_path(str(EXPERIMENTS / "benchmarks/sim_physics.py"))
    gate = runpy.run_path(str(EXPERIMENTS / "gates/gate5_speed.py"))
    return native, gate


@pytest.mark.parametrize("agents", [1, 4])
def test_benchmarks_use_the_same_spread_starts(benchmarks, agents, chem):
    native, gate = benchmarks
    step = runpy.run_path(str(EXPERIMENTS.parent / "scripts/bench_step_speed.py"))
    grid = Config(8, 8, 8)
    cfg = WorldConfig(grid=grid, max_agents=agents, physics_ticks=1)
    brain = make_brain(matter_brain_config())
    args = SimpleNamespace(agents=agents, worlds=1, architecture="growing", fluid=False, ticks=1, seeds=1)
    _, spots = matter_sim.build_demo_cells(grid, chem, 1000)
    expected = spots[[len(spots) // 2]] if agents == 1 else matter_sim.spread_spawns(spots, agents)
    (generation, _, _), _ = native["generation"](args, chem, grid)
    stepping, _ = step["_build_bench_worlds"](args, cfg, chem, brain)
    speed = gate["_initial_states"](cfg, chem, brain, args.worlds, agents)
    for states in (generation, stepping, speed):
        np.testing.assert_array_equal(states.bodies.pos[0].cpu(), expected)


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
    report = {"native": {"samples_ms": [], "allocations": []}}
    value = torch.ones(1)
    measure(args, report, lambda x: x, (value,), value)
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
        return state, {"reward_delta": torch.zeros((len(state.key), steps, config.max_agents))}

    spots = np.array([[1, 1, 1], [2, 1, 2]], dtype=np.int32)
    monkeypatch.setattr(matter_sim, "build_demo_cells", lambda grid, chem, seed: (None, spots))
    for setup in (native["generation"], gate["_setup_run"]):
        monkeypatch.setitem(setup.__globals__, "run_steps", fixed_rollout)
    monkeypatch.setitem(gate["_setup_run"].__globals__, "compile_catalog", lambda: chem)

    def replay_generation():
        inputs, execute = native["generation"](replay, chem, Config(*replay.grid))
        return execute(*inputs)

    def gate_generation():
        ctx = gate["_setup_run"](speed)
        batch = gate["world_genomes"](ctx.genomes, ctx.groups, speed.seeds, speed.agents_per_world)
        fitness = ctx.reduce_fitness(ctx.eval_gen(ctx.states, batch))
        return ctx.evolve_gen(ctx.genomes, fitness, rng.key(12345))

    brain = make_brain(matter_brain_config(architecture=architecture))
    expected = random_population(brain, 2, 0)
    scores, ticks, children = replay_generation()
    assert scores.shape == ticks.shape == (2,)

    def layout(genomes):
        return tree_map(lambda x: (x.shape, x.dtype), genomes)

    assert layout(children) == layout(gate_generation()) == layout(expected)


class _Clock:
    now = 0
    ready = 0

    def perf_counter(self):
        return self.now

    def spend(self, seconds):
        self.now += seconds

    def enqueue(self, seconds):
        self.ready = self.now + seconds

    def synchronize(self, device):
        self.now = max(self.now, self.ready)


def test_gate_counts_grouping_seed_reduction_and_final_wait(benchmarks, monkeypatch):
    _, gate = benchmarks
    args = gate["parse_args"](["--smoke", "--no-write"])
    clock = _Clock()
    keys = []
    split = rng.split

    def split_key(key):
        clock.spend(2)
        return split(key)

    def group(genomes, *args):
        clock.spend(3)
        return genomes

    def evaluate(states, batch):
        clock.enqueue(7)
        return batch

    def reduce(scores):
        clock.spend(11)
        return scores

    def evolve(genomes, fitness, key):
        keys.append(key)
        assert fitness == genomes == len(keys) - 1
        clock.enqueue(13)
        return genomes + 1

    run = gate["_time_generation"]
    monkeypatch.setattr(rng, "split", split_key)
    monkeypatch.setitem(run.__globals__, "time", clock)
    monkeypatch.setitem(run.__globals__, "synchronize", clock.synchronize)
    monkeypatch.setitem(run.__globals__, "world_genomes", group)
    ctx = SimpleNamespace(states=0, genomes=0, groups=4, eval_gen=evaluate, reduce_fitness=reduce, evolve_gen=evolve)
    assert run(ctx, args) == ([12], [24])
    master, warm = split(rng.key(12345))
    _, measured = split(master)
    assert torch.equal(torch.stack(keys), torch.stack([warm, measured]))


def test_gate_reports_rates_for_the_whole_generation(benchmarks):
    _, gate = benchmarks
    args = gate["parse_args"](["--no-write", "--gens", "3"])
    report = gate["_write_report"](args, 64, [0.75, 1.5, 5.0], [0.25, 0.5, 1.0])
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


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_gate_rejects_nonfinite_scores_before_evolving(benchmarks, value):
    _, gate = benchmarks
    args = gate["parse_args"](["--smoke", "--no-write"])
    ctx = gate["_setup_run"](args)
    scores = torch.zeros((ctx.worlds, args.agents_per_world))
    scores[-1, -1] = value
    with pytest.raises(ValueError, match="nonfinite fitness"):
        ctx.reduce_fitness(scores)
