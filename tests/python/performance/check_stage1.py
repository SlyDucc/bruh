"""Measure optimized CPU executables and Stage 1 work independently of pytest's fast XLA settings."""

import math
import runpy
import tomllib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from matter_physics import native

from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import N_ACTIONS, matter_brain_config
from evolutionary_neural_networks.matter.agents.actions import apply_actions
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES, run_tick
from evolutionary_neural_networks.matter.world import WorldConfig, init_world, step_world
from evolutionary_neural_networks.scenarios.evaluation.foraging import ForagingEvaluator
from evolutionary_neural_networks.scenarios.stage_common import random_population

HERE = Path(__file__).resolve().parent
BUDGET = tomllib.loads((HERE / "budgets.toml").read_text())


def inputs(cfg, chem, brain):
    positions = jnp.ones((cfg.max_agents, 3), jnp.int32)
    state = jax.eval_shape(lambda k: init_world(cfg, chem, brain, k, positions), jax.random.PRNGKey(0))
    genomes = jax.eval_shape(lambda: random_population(brain, cfg.max_agents, 0))
    return state, genomes


def require_cpu():
    if jax.config.jax_platforms != "cpu":
        raise SystemExit("Run with JAX_PLATFORMS=cpu")


@native.reference()
def cost(fn, *args):
    """Measure the JAX graph against its budget. XLA reports -1 FLOPs for a native tick."""
    executable = jax.jit(fn).lower(*args).compile()
    report = executable.cost_analysis()
    return int(report["bytes accessed"]), int(report["flops"])


def check(section, **metrics):
    tolerance = BUDGET[section].get("tolerance", BUDGET["tolerance"])
    for name, value in metrics.items():
        baseline = BUDGET[section][name]
        limit = baseline * (1 + tolerance)
        print(f"{section}.{name} = {value} (baseline {baseline}, limit {limit:g})", flush=True)
        if not 0 <= value <= limit:
            raise ValueError(f"{section}.{name} = {value} exceeds the budget of {limit:g}")


def actions(cfg, chem, state):
    logits = jax.ShapeDtypeStruct((cfg.max_agents, N_ACTIONS), jnp.float32)

    def run(cells, bodies, scores, key):
        return apply_actions(cells, bodies, scores, chem, cfg.body, key)

    args = state.cells, state.bodies, logits, state.key
    # XLA counts a loop body once. Chained scatters from before #246 can even lower its byte estimate.
    graph = jax.make_jaxpr(run)(*args)
    loops = [eq for eq in graph.jaxpr.eqns if eq.primitive.name == "scan" and eq.params["length"] == cfg.max_agents]
    if len(loops) != 1:
        raise ValueError("Recheck the action scaling probe against the new body loop")
    shape = state.cells.material.shape
    grid_bytes = sum(
        var.aval.dtype.itemsize
        for eq in loops[0].params["jaxpr"].jaxpr.eqns
        for var in eq.outvars
        if var.aval.shape == shape
    )
    check("scaling", grid_output_bytes_per_cell_per_body=grid_bytes)
    return cost(run, *args)


def scaling(chem, brain):
    sizes = {}
    small, large = 32, 128
    few, many = 2, 16
    height = 16
    for side in (small, large):
        for agents in (few, many):
            cfg = WorldConfig(grid=Config(side, height, side), max_agents=agents)
            state, _ = inputs(cfg, chem, brain)
            sizes[side, agents], _ = actions(cfg, chem, state)
        check("scaling", bytes_per_extra_body=(sizes[side, many] - sizes[side, few]) / (many - few))
    extra_cells = (large**2 - small**2) * height
    for agents in (few, many):
        check("scaling", bytes_per_extra_cell=(sizes[large, agents] - sizes[small, agents]) / extra_cells)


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
        return jnp.zeros((count,))

    def food_alive(self, brain, states, genomes):
        self.launches.append(len(states))
        return np.zeros(genomes.shape), np.zeros(genomes.shape)


def holdout(chem, brain, cfg, args, state, genomes):
    probe = HoldoutProbe(chem, cfg, args.steps)
    groups = args.pop // cfg.max_agents
    dummy = jnp.zeros((groups, cfg.max_agents))
    seeds = list(range(32))
    single = HoldoutProbe(chem, cfg, args.steps)
    single.episode(brain, dummy, seeds)
    check("holdout", single_worlds_per_build=max(single.builds))
    probe.episode_pair_mean(brain, dummy, dummy, seeds)
    expected = len(seeds) * groups
    if sum(single.launches) != expected or sum(probe.launches) != 2 * expected:
        raise ValueError("Holdout probe lost worlds")
    worlds = max(*single.launches, *probe.launches)
    check("holdout", worlds_per_launch=worlds, worlds_per_build=max(probe.builds))
    batch = jax.tree.map(lambda x: jax.ShapeDtypeStruct((worlds, *x.shape), x.dtype), (state, genomes))
    rollout = probe._rollout
    executable = rollout._executable(brain, rollout._chunk, 0, *batch)
    memory = executable.memory_analysis()
    payload = memory.argument_size_in_bytes + memory.output_size_in_bytes - memory.alias_size_in_bytes
    check("holdout", temporary_bytes=memory.temp_size_in_bytes, launch_bytes=payload + memory.temp_size_in_bytes)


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


def stage1_world():
    """Return the default Stage 1 options with their world configuration, chemistry and brain."""
    args = stage1_args()
    cfg = WorldConfig(
        grid=Config(*args.grid),
        max_agents=args.agents_per_world,
        physics_ticks=args.physics_ticks,
        fluid_flow=args.fluid_flow,
    )
    return args, cfg, compile_catalog(), GrowingBrain(matter_brain_config())


def workload():
    args = stage1_args()
    training, validation, holdout, total = scheduled_ticks(args)
    _, _, memory_holdout, memory_total = scheduled_ticks(stage1_args(["--selection", "memory"]))
    groups = args.pop // args.agents_per_world
    print(f"grid cells={math.prod(args.grid)}, agents={args.pop}, steps={args.steps}, groups={groups}")
    check(
        "work",
        training_world_ticks=training,
        validation_world_ticks=validation,
        holdout_world_ticks=holdout,
        memory_holdout_world_ticks=memory_holdout,
        run_world_ticks=total,
        memory_run_world_ticks=memory_total,
    )


def main():
    require_cpu()
    workload()
    args, cfg, chem, brain = stage1_world()
    state, genomes = inputs(cfg, chem, brain)
    accessed, flops = actions(cfg, chem, state)
    check("actions", bytes=accessed, flops=flops)
    scaling(chem, brain)
    accessed, flops = cost(lambda c, k: run_tick(c, chem, k, 0, rates=DEFAULT_PASS_RATES), state.cells, state.key)
    check("tick", bytes=accessed, flops=flops)
    accessed, flops = cost(lambda s, g: step_world(s, g, chem, brain, cfg), state, genomes)
    check("step", bytes=accessed, flops=flops)
    holdout(chem, brain, cfg, args, state, genomes)


if __name__ == "__main__":
    main()
