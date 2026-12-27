"""Check Stage 1 workload, PyTorch tensor costs and peak holdout memory against issue 278 budgets."""

import math
import runpy
import statistics
import time
import tomllib
from pathlib import Path

import numpy as np
import torch
from torch.overrides import TorchFunctionMode
from torch.profiler import ProfilerActivity, profile

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import N_ACTIONS, matter_brain_config
from evolutionary_neural_networks.scenarios.evaluation.foraging import ForagingEvaluator, holdout_pairs
from evolutionary_neural_networks.scenarios.runner.chunked_rollout import chunk_length
from evolutionary_neural_networks.scenarios.stage_common import random_population, world_config
from evolutionary_neural_networks.scenarios.world import WorldConfig, act_step, init_world, run_steps, step_world
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.sim_adapter.step import DEFAULT_PASS_RATES, run_tick
from evolutionary_neural_networks.tensors import tree_leaves, tree_stack

HERE = Path(__file__).resolve().parent
BUDGET = tomllib.loads((HERE / "budgets.toml").read_text())


def check(section, **metrics):
    """Print every measurement, so a failed limit leaves the other checks visible."""
    tolerance = BUDGET[section].get("tolerance", BUDGET["tolerance"])
    passed = True
    for name, value in metrics.items():
        baseline = BUDGET[section][name]
        limit = baseline * (1 + tolerance)
        ok = 0 <= value <= limit
        result = "ok" if ok else "FAILED"
        print(f"{section}.{name} = {value} (baseline {baseline}, limit {limit:g}) {result}", flush=True)
        passed &= ok
    return passed


def stage1_world():
    args = stage1_args()
    return args, world_config(args), compile_catalog(), GrowingBrain(matter_brain_config())


def inputs(cfg, chem, brain):
    return init_world(cfg, chem, brain, rng.key(0)), random_population(brain, cfg.max_agents, 0)


def allocation_sizes(trace):
    """Read individual allocation and release events to include temporaries freed inside an operator."""
    sizes = [event.nbytes() for event in trace.profiler.kineto_results.events() if event.name() == "[memory]"]
    if not sizes:
        raise RuntimeError("No PyTorch memory events recorded")
    return sizes


def cost(function, *args, **kwargs):
    """Native Sim work is opaque to PyTorch. Count tensor allocations and profiler-supported operations."""
    expected = tree_leaves(function(*args, **kwargs))
    samples = []
    for _ in range(5):
        start = time.perf_counter()
        result = function(*args, **kwargs)
        samples.append((time.perf_counter() - start) * 1000)
        for actual, reference in zip(tree_leaves(result), expected, strict=True):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    print(
        f"{function.__name__} median {statistics.median(samples):.4f} ms, "
        f"n={len(samples)}, range {min(samples):.4f} to {max(samples):.4f}"
    )
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True, with_flops=True) as trace:
        function(*args, **kwargs)
    allocated = sum(value for value in allocation_sizes(trace) if value > 0)
    flops = sum(event.flops or 0 for event in trace.events())
    return {"bytes": allocated, "flops": flops}


class GridOutputs(TorchFunctionMode):
    """Count new full-grid buffers once, even if Sim receives multiple views of a field."""

    def __init__(self, cells):
        self.shape = cells.material.shape
        self.seen = {t.untyped_storage() for t in tree_leaves(cells) if isinstance(t, torch.Tensor)}
        self.byte_count = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        for field in tree_leaves(result):
            if isinstance(field, torch.Tensor) and field.shape == self.shape:
                storage = field.untyped_storage()
                if storage not in self.seen:
                    self.seen.add(storage)
                    self.byte_count += field.nbytes
        return result


def actions(cfg, chem, state):
    print(f"Action grid {cfg.grid.shape}, {cfg.max_agents} agents")
    logits = torch.zeros((cfg.max_agents, N_ACTIONS))
    args = state.cells, state.bodies, logits, chem, cfg.body, state.key
    with GridOutputs(state.cells) as grids:
        act_step(*args)
    per_body = grids.byte_count / (state.cells.material.numel() * cfg.max_agents)
    return cost(act_step, *args), per_body


def scaling(chem, brain):
    sizes = {}
    small, large = 32, 128
    few, many = 2, 16
    height = 16
    passed = True
    for side in (small, large):
        for agents in (few, many):
            cfg = WorldConfig(grid=Config(side, height, side), max_agents=agents)
            state = init_world(cfg, chem, brain, rng.key(0))
            totals, grid_outputs = actions(cfg, chem, state)
            sizes[side, agents] = totals["bytes"]
            passed &= check("scaling", grid_output_bytes_per_cell_per_body=grid_outputs)
        extra = (sizes[side, many] - sizes[side, few]) / (many - few)
        passed &= check("scaling", bytes_per_extra_body=extra)
    extra_cells = (large**2 - small**2) * height
    for agents in (few, many):
        extra = (sizes[large, agents] - sizes[small, agents]) / extra_cells
        passed &= check("scaling", bytes_per_extra_cell=extra)
    return passed


class HoldoutProbe(ForagingEvaluator):
    """Record actual allocation and rollout shapes using scalar placeholders for world payloads."""

    def __init__(self, chem, cfg, steps):
        super().__init__(chem, cfg, steps)
        self.builds = []
        self.launches = []
        self._rollout.food_alive = self.food_alive

    def _seed_worlds(self, seed_keys, brain, groups, slot_orders=None):
        count = len(seed_keys) * groups
        self.builds.append(count)
        return torch.zeros((count,))

    def food_alive(self, brain, states, genomes):
        self.launches.append(len(states))
        return np.zeros(genomes.shape), np.zeros(genomes.shape)


def holdout(chem, brain, cfg, args, state, genomes):
    probe = HoldoutProbe(chem, cfg, args.steps)
    groups = args.pop // cfg.max_agents
    dummy = torch.zeros((groups, cfg.max_agents))
    seeds = holdout_pairs(32)
    single = HoldoutProbe(chem, cfg, args.steps)
    single.episode(brain, dummy, seeds)
    probe.episode_pair_mean(brain, dummy, dummy, seeds)
    expected = len(seeds) * groups
    if sum(single.launches) != expected or sum(probe.launches) != 2 * expected:
        raise ValueError("Holdout probe lost worlds")
    worlds = max(*single.launches, *probe.launches)
    passed = check(
        "holdout",
        single_worlds_per_build=max(single.builds),
        worlds_per_launch=worlds,
        worlds_per_build=max(probe.builds),
    )
    states, grouped = tree_stack([(state, genomes)] * worlds)
    steps = chunk_length(args.steps)
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as trace:
        final, metrics = run_steps(states, grouped, chem, brain, cfg, steps, rate_start_tick=0)
    if metrics["alive"].shape != (worlds, steps, cfg.max_agents) or not (final.step == steps).all():
        raise RuntimeError("Incomplete holdout chunk")
    live = np.cumsum(allocation_sizes(trace))
    peak = int(live.max())
    inputs_size = sum(t.nbytes for t in tree_leaves((states, grouped)))
    passed &= check("holdout", temporary_bytes=peak - int(live[-1]), launch_bytes=inputs_size + peak)
    return passed


def scheduled_ticks(args):
    """Count the default clone schedule before early exits and checkpoint reuse."""
    groups = args.pop // args.agents_per_world
    ticks = groups * args.steps * args.physics_ticks
    evaluations = len(set(range(0, args.gens, args.eval_every)) | {args.gens - 1})
    training = ticks * args.seeds
    condition_ticks = ticks * (2 if args.run_knockout else 1)
    validation = condition_ticks * args.eval_seeds
    holdout = condition_ticks * args.holdout_seeds * (evaluations if args.holdout_every_eval else 1)
    total = args.gens * training + evaluations * validation + holdout
    return training, validation, holdout, total


def stage1_args(argv=()):
    return runpy.run_path(str(HERE.parents[2] / "experiments/evolve/stage1.py"))["parse_args"](list(argv))


def workload():
    args = stage1_args()
    training, validation, holdout, total = scheduled_ticks(args)
    _, _, memory_holdout, memory_total = scheduled_ticks(stage1_args(["--selection", "memory"]))
    groups = args.pop // args.agents_per_world
    print(f"grid cells={math.prod(args.grid)}, agents={args.pop}, steps={args.steps}, groups={groups}")
    return check(
        "work",
        training_world_ticks=training,
        validation_world_ticks=validation,
        holdout_world_ticks=holdout,
        memory_holdout_world_ticks=memory_holdout,
        run_world_ticks=total,
        memory_run_world_ticks=memory_total,
    )


def main():
    if torch.get_default_device().type != "cpu":
        raise SystemExit("Run the Stage 1 tensor cost check on CPU")
    passed = workload()
    args, cfg, chem, brain = stage1_world()
    state, genomes = inputs(cfg, chem, brain)
    print("PyTorch allocation bytes and reported FLOPs exclude Sim internals.")
    totals, grid_outputs = actions(cfg, chem, state)
    passed &= check("actions", **totals)
    passed &= check("scaling", grid_output_bytes_per_cell_per_body=grid_outputs)
    passed &= scaling(chem, brain)
    passed &= check("tick", **cost(run_tick, state.cells, chem, state.key, 0, rates=DEFAULT_PASS_RATES))
    passed &= check("step", **cost(step_world, state, genomes, chem, brain, cfg))
    passed &= holdout(chem, brain, cfg, args, state, genomes)
    if not passed:
        raise SystemExit("Stage 1 exceeded a performance budget (issue 278)")


if __name__ == "__main__":
    main()
