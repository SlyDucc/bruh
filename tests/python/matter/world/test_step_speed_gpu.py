"""Enforce the support, four-tick physics and full Gate 5 rollout latency limits on CUDA."""

import statistics
import time

import pytest
import torch
from _schedule_helpers import _assert_same_tree

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.scenarios.stage_common import grouped, random_population
from evolutionary_neural_networks.scenarios.world import WorldConfig, init_world, run_steps, step_world
from evolutionary_neural_networks.scenarios.world.rollout import Rollout, rollout_actions, run_batches
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.sim_adapter.native import cuda_available
from evolutionary_neural_networks.sim_adapter.step import DEFAULT_PASS_RATES, run_ticks
from evolutionary_neural_networks.tensors import tree_leaves, tree_map, tree_stack
from evolutionary_neural_networks.viewer.matter_sim import build_demo_start

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def gate5():
    """Start the same 64 worlds and 1,024 brains for all timing samples."""
    if not cuda_available():
        pytest.skip("Gate 5 latency checks require a GPU and a CUDA build of Sim")
    worlds, agents = 64, 16
    cfg = WorldConfig(grid=Config(32, 16, 32), max_agents=agents, physics_ticks=4)
    with torch.device("cuda"):
        chem = compile_catalog()
        brain = GrowingBrain(matter_brain_config())
        states = []
        for seed in range(1000, 1000 + worlds):
            cells, spawn = build_demo_start(cfg.grid, chem, seed, agents)
            states.append(init_world(cfg, chem, brain, rng.key(seed), spawn_pos=spawn, cells=cells))
        genomes = grouped(random_population(brain, worlds * agents, 0), worlds, agents)
        yield tree_stack(states), genomes, chem, brain, cfg


def _measure(functions, count):
    """Warm up and alternate execution order so each path sees comparable GPU load."""
    samples = {name: [] for name in functions}
    outputs = {name: function() for name, function in functions.items()}
    torch.cuda.synchronize()
    for rep in range(5):
        for name in reversed(functions) if rep % 2 else functions:
            start = time.perf_counter()
            outputs[name] = functions[name]()
            torch.cuda.synchronize()
            samples[name].append((time.perf_counter() - start) * 1000 / count)
    medians = {name: statistics.median(times) for name, times in samples.items()}
    for name, times in samples.items():
        print(f"{name} median {medians[name]:.4f} ms, n={len(times)}, range {min(times):.4f} to {max(times):.4f}")
    return medians, outputs


def _capture_loop(run):
    """Time the entire dependent loop on the device and compare every field to an eager run."""
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        expected = run()
    torch.cuda.current_stream().wait_stream(stream)
    start = time.perf_counter()
    with torch.cuda.graph(graph, stream=stream):
        result = run()
    graph.replay()
    torch.cuda.synchronize()
    print(f"capture and first replay {time.perf_counter() - start:.3f} s")
    for actual, reference in zip(tree_leaves(result), tree_leaves(expected), strict=True):
        assert torch.equal(actual, reference)

    def replay():
        graph.replay()
        return result

    return replay


@pytest.mark.parametrize(("scope", "limit_ms"), [("support", 0.10), ("physics", 5.0)])
def test_gpu_inloop_support_and_physics_bars(gate5, scope, limit_ms) -> None:
    states, _, chem, _, cfg = gate5
    worlds = len(states.key)
    count = 50
    key = rng.key(0)

    def run():
        cells = states.cells
        for index in range(count):
            keys = rng.split(rng.fold_in(key, index), worlds)
            if scope == "support":
                cells = run_ticks(cells, chem, keys, index % 8, 1, passes=("support",))
            else:
                ticks = cfg.physics_ticks
                cells = run_ticks(cells, chem, keys, index * ticks, ticks, rates=DEFAULT_PASS_RATES, rate_tick=0)
        return cells

    medians, outputs = _measure({scope: _capture_loop(run)}, count)
    assert outputs[scope].material.is_cuda
    assert medians[scope] <= limit_ms, f"{scope} at {worlds} worlds exceeded {limit_ms} ms"


def test_gpu_gate5_run_steps_at_least_25pct_faster(gate5) -> None:
    """Compare a full rollout with repeated batched steps driven by a device clock."""
    states, genomes, chem, brain, cfg = gate5
    steps = 100

    def rollout():
        return run_steps(states, genomes, chem, brain, cfg, steps, rate_start_tick=0)

    def reference():
        state, rows = states, []
        for _ in range(steps):
            state, metrics = step_world(state, genomes, chem, brain, cfg, rate_tick=state.tick)
            rows.append(metrics)
        return state, tree_stack(rows, dim=1)

    medians, outputs = _measure({"reference": reference, "rollout": rollout}, steps)
    final, metrics = outputs["rollout"]
    assert final.cells.material.is_cuda
    assert (final.step == states.step + steps).all()
    assert torch.equal(final.cells.material, outputs["reference"][0].cells.material)
    assert torch.equal(metrics["alive"], outputs["reference"][1]["alive"])
    assert torch.equal(final.bodies.pos, outputs["reference"][0].bodies.pos)
    torch.testing.assert_close(metrics, outputs["reference"][1], rtol=0, atol=0)
    torch.testing.assert_close(final.brain_carry, outputs["reference"][0].brain_carry, rtol=0, atol=0)
    assert medians["rollout"] <= 0.75 * medians["reference"], (
        f"Gate 5 requires a 25% reduction in ms/step, got {medians}"
    )


def test_gpu_rollout_matches_every_step_on_a_nondefault_stream(gate5) -> None:
    """Check the complete carry and history through a partial block with independent per-world clocks."""
    states, genomes, chem, brain, cfg = gate5
    alive = states.bodies.alive.clone()
    alive[0, 0] = False
    states = states.replace(bodies=states.bodies.replace(alive=alive))
    steps = 67
    start = torch.arange(len(states.tick), dtype=torch.int32, device=states.tick.device) + 37
    inputs = states, genomes, start
    original = tree_map(torch.clone, inputs)

    reference_genomes = tree_map(torch.Tensor.contiguous, genomes)
    state, rows = states, []
    for index in range(steps):
        state, metrics = step_world(
            state,
            reference_genomes,
            chem,
            brain,
            cfg,
            rate_tick=start + index * cfg.physics_ticks,
            policy=rollout_actions,
        )
        rows.append(metrics)
    expected = state, tree_stack(rows, dim=states.tick.ndim)

    caller = torch.cuda.Stream()
    caller.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(caller):
        actual = run_steps(states, genomes, chem, brain, cfg, steps, rate_start_tick=start)
        _assert_same_tree(actual, expected, "compiled step replay")
        _assert_same_tree(inputs, original, "caller-owned inputs")


def test_gpu_repeated_rollouts_reuse_device_memory(gate5) -> None:
    """Repeated runs of one workload must not reserve a fresh graph pool every time."""
    states, genomes, chem, brain, cfg = gate5
    reserved = []
    for _ in range(6):
        run_steps(states, genomes, chem, brain, cfg, 64)
        torch.cuda.synchronize()
        reserved.append(torch.cuda.memory_reserved())
    assert not all(a < b for a, b in zip(reserved, reserved[1:], strict=False)), reserved


def test_concurrent_replays_keep_independent_clocks_and_caller_buffers(gate5) -> None:
    """Different clocks must preserve the state of each sibling, including the last partial block."""
    states, genomes, chem, brain, cfg = gate5
    device = states.tick.device
    start = torch.arange(len(states.tick), dtype=torch.int32, device=device)
    inputs = states, genomes, start
    original = tree_map(torch.clone, inputs)
    jobs = [Rollout(states, genomes, chem, brain, cfg, 65, start), Rollout(states, genomes, chem, brain, cfg, 68, 19)]
    reference = [
        run_steps(states, genomes, chem, brain, cfg, j.n_steps, rate_start_tick=j.rate_start_tick) for j in jobs
    ]
    caller = torch.cuda.Stream()
    caller.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(caller):
        first = run_batches(jobs)
        second = run_batches(list(reversed(jobs)))
        _assert_same_tree(first, reference, "first paired rollout")
        _assert_same_tree(second, list(reversed(reference)), "reused streams")
        _assert_same_tree(inputs, original, "caller-owned inputs")
