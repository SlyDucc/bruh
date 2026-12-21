"""Time each part of one world step at one grid size and agent count, for the proposed ADR 0025.

Each part runs as one jitted call over the batch of worlds, after a
warmup call, and the script prints the median of `--reps` calls. The
parts are the eight physics passes, senses, brains, action
resolution, and burial with body effects. `passes_one_step` adds the
timed passes, each multiplied by its runs in one step under the
default rates. The move pass needs `--move`, because one move call
on a CPU takes seconds at 32 x 16 x 32 and hides the other parts.
"""

import argparse
import json
import statistics
import time

import jax
import jax.numpy as jnp

from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import BrainObs, matter_brain_config
from evolutionary_neural_networks.matter.agents import BodyConfig, apply_body_effects, resolve_burial
from evolutionary_neural_networks.matter.agents.actions import apply_actions, n_actions_for
from evolutionary_neural_networks.matter.agents.senses import sense_all
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES, DEFAULT_PASSES
from evolutionary_neural_networks.matter.world import WorldConfig, init_world
from evolutionary_neural_networks.scenarios.environments.ecosystem import build_ecosystem_cells
from evolutionary_neural_networks.scenarios.evaluation.foraging import spawn_pos
from evolutionary_neural_networks.scenarios.stage_common import random_population


def parse_args(argv=None):
    """Parse the grid, batch, and timing arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parallel-actions", action="store_true", help="resolve independent actions in rounds")
    parser.add_argument("--grid", nargs=3, type=int, default=[32, 16, 32], metavar=("X", "Y", "Z"))
    parser.add_argument("--worlds", type=int, default=4, help="batched worlds")
    parser.add_argument("--agents", type=int, default=16, help="agents in each world")
    parser.add_argument("--reps", type=int, default=7, help="timed calls for each part; the median is reported")
    parser.add_argument("--move", action="store_true", help="also time the move pass")
    return parser.parse_args(argv)


def _median_ms(fn, args, reps: int) -> float:
    """Return the median time of `fn(*args)` in milliseconds, after one warmup call."""
    jax.block_until_ready(fn(*args))
    samples = []
    for _ in range(reps):
        start = time.perf_counter()
        jax.block_until_ready(fn(*args))
        samples.append(time.perf_counter() - start)
    return round(statistics.median(samples) * 1000.0, 3)


def _setup(args):
    """Build the chemistry, brain, config, stacked ecosystem worlds, and genomes."""
    chem = compile_catalog()
    brain = GrowingBrain(matter_brain_config())
    config = WorldConfig(
        grid=Config(*args.grid), max_agents=args.agents, body=BodyConfig(parallel_actions=args.parallel_actions)
    )
    states = []
    for world in range(args.worlds):
        cells = build_ecosystem_cells(config.grid, chem, 1000 + world)
        spawns = spawn_pos(cells, chem, args.agents)
        states.append(init_world(config, chem, brain, jax.random.PRNGKey(world), spawn_pos=spawns, cells=cells))
    states = jax.tree.map(lambda *leaves: jnp.stack(leaves), *states)
    genomes = random_population(brain, args.worlds * args.agents, 0)
    genomes = jax.tree.map(lambda x: x.reshape(args.worlds, args.agents, *x.shape[1:]), genomes)
    return chem, brain, config, states, genomes


def _agent_parts(chem, brain, config, states, genomes):
    """Return `(name, jitted function, arguments)` for senses, brains, actions, and body effects."""
    count = int(config.max_agents)
    sense = jax.jit(jax.vmap(lambda s: sense_all(s.cells, s.bodies, chem, config.body)))
    spatial, scalar, aim = sense(states)

    def think(state, genome, spatial_w, scalar_w, aim_w):
        born = jnp.zeros_like(state.bodies.alive)
        obs = BrainObs(spatial_w, scalar_w, aim_w, reward_delta=state.last_reward_delta, born=born)
        return jax.vmap(brain.apply)(genome, state.brain_carry, obs)

    def act(state):
        logits = jax.random.normal(state.key, (count, n_actions_for(config.body)))
        return apply_actions(state.cells, state.bodies, logits, chem, config.body, state.key)

    def settle(state):
        bodies, crush = resolve_burial(state.bodies, state.cells, chem, config.body)
        cost = jnp.zeros((count,), jnp.float32)
        return apply_body_effects(bodies, state.cells, chem, config.body, bodies.energy, bodies.health, cost, crush)

    return (
        ("sense", sense, (states,)),
        ("brain", jax.jit(jax.vmap(think)), (states, genomes, spatial, scalar, aim)),
        ("apply_actions", jax.jit(jax.vmap(act)), (states,)),
        ("burial_and_body_effects", jax.jit(jax.vmap(settle)), (states,)),
    )


def main(argv=None) -> dict:
    """Time every part and print one JSON report."""
    args = parse_args(argv)
    chem, brain, config, states, genomes = _setup(args)
    key = jax.random.PRNGKey(3)
    report = {
        "device": jax.devices()[0].device_kind,
        "parallel_actions": args.parallel_actions,
        "grid": args.grid,
        "worlds": args.worlds,
        "agents": args.agents,
        "reps": args.reps,
        "unit": "median ms for one call over all worlds",
    }
    one_step = 0.0
    for pass_fn, rate in list(zip(DEFAULT_PASSES, DEFAULT_PASS_RATES, strict=True))[0 if args.move else 1 :]:
        run = jax.jit(jax.vmap(lambda cells, fn=pass_fn: fn(cells, chem, key, jnp.int32(1))))
        report[pass_fn.__name__] = _median_ms(run, (states.cells,), args.reps)
        one_step += report[pass_fn.__name__] * config.physics_ticks / rate
    report["passes_one_step"] = round(one_step, 3)
    for name, fn, fn_args in _agent_parts(chem, brain, config, states, genomes):
        report[name] = _median_ms(fn, fn_args, args.reps)
    print(json.dumps(report))
    return report


if __name__ == "__main__":
    main()
