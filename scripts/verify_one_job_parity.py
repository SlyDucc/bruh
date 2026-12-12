"""Captures and checks bit-identical 400-step world and ES behaviour for one-job refactors."""

from __future__ import annotations

import argparse
import sys

import numpy as np


def _flatten(prefix, pytree, out):
    import jax

    leaves = jax.tree.leaves(pytree)
    for i, leaf in enumerate(leaves):
        arr = np.asarray(leaf)
        out[f"{prefix}{i}"] = arr


def _run_world_es() -> dict:
    import jax

    from evolutionary_neural_networks.bench.arena import Arena
    from evolutionary_neural_networks.world.config import food_world_config
    from evolutionary_neural_networks.world.setup import build_world

    out: dict[str, np.ndarray] = {}
    config = food_world_config(num_agents=16, map_size=16, seed=0)
    world = build_world(config, food=True, shares={"mlp": 0.5, "greedy": 0.5})
    ws = world.initialize(jax.random.PRNGKey(0))
    _flatten("world_init_", ws, out)

    def step_body(state, _):
        state, _m = world.step(state, None)
        return state, None

    ws, _ = jax.lax.scan(step_body, ws, None, 400)
    _flatten("world400_", ws, out)
    out["world400_t"] = np.asarray(ws.t)
    arena = Arena(food_world_config(num_agents=16, map_size=16), ("mlp",), steps=400)
    template = arena.template(jax.random.PRNGKey(0))
    genomes = [arena.genome(name, template) for name in ("mlp", "greedy", "forager", "random")]
    res = arena.run(genomes, seeds=[0, 1], batch=8)
    out["arena_food"] = np.asarray(res.food)
    out["arena_steps_alive"] = np.asarray(res.steps_alive)
    out["arena_final_energy"] = np.asarray(res.final_energy)
    fast = _run_fast_direct(arena, genomes[1], jax.random.PRNGKey(12345))
    out.update(fast)
    out.update(_run_reference_apply(world, ws))
    out.update(_run_rich_world(build_world))
    out.update(_run_es_generations(config))
    return out


def _run_fast_direct(arena, genome, key):
    import jax
    import jax.numpy as jnp

    ws = arena.world.initialize(key)
    a = ws.agent_states
    n = a.alive.shape[0]
    k = arena.num_alive
    alive = jnp.arange(n) == 0
    active = jax.tree.map(lambda x: jnp.broadcast_to(x, (k, *jnp.shape(x))), arena._prepare(genome))
    a = a.replace(alive=alive, energy=jnp.where(alive, arena.config["INITIAL_ENERGY"], 0.0), genome_params=None)
    ws = ws.replace(agent_states=a, t=jnp.int32(ws.t))

    def body(state, _):
        state, eat_k = arena._step_fast(state, active)
        s = state.agent_states
        return state, (eat_k[0], s.alive[0], jnp.where(s.alive[0], s.energy[0], 0.0))

    final_ws, (food, alive_t, energy_t) = jax.lax.scan(body, ws, None, 400)
    out = {
        "fast_food_sum": np.asarray(jax.device_get(food.sum())),
        "fast_alive_sum": np.asarray(jax.device_get(alive_t.sum())),
        "fast_energy_last": np.asarray(jax.device_get(energy_t[-1])),
        "fast_food_half0": np.asarray(jax.device_get(food[:200].sum())),
        "fast_food_half1": np.asarray(jax.device_get(food[200:].sum())),
    }
    _flatten("fast_final_", final_ws, out)
    return out


def _run_reference_apply(world, ws):
    import jax
    import jax.numpy as jnp

    from evolutionary_neural_networks.brains.reference import ForagerBrain, GreedyBrain, RandomBrain

    config = world.agent.config
    agent0 = jax.tree.map(lambda x: x[0], ws.agent_states)
    obs, _infos = world.agent.collect_obs(agent0, 0, ws)
    out: dict[str, np.ndarray] = {}
    for name, brain in (
        ("forager", ForagerBrain(config)),
        ("greedy", GreedyBrain(config)),
        ("random", RandomBrain(config)),
    ):
        carry = brain.initialize_carry(jax.random.PRNGKey(7), (int(config["HSIZE"]),))
        params = brain.init(jax.random.PRNGKey(7), carry, obs)
        total = None
        action = None
        for _ in range(400):
            action, carry = brain.apply(params, carry, obs)
            vals = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), action)
            total = vals if total is None else jax.tree.map(lambda a, b: a + b, total, vals)
        _flatten(f"ref_{name}_sum_", total, out)
        _flatten(f"ref_{name}_last_", action, out)
        _flatten(f"ref_{name}_carry_", carry, out)
    return out


def _run_es_generations(config):
    import jax

    from evolutionary_neural_networks.es.search import ArenaSearch

    search = ArenaSearch(config, "hebbian", steps=40, batch=16)
    rng = jax.random.PRNGKey(2024)
    rng, rng_init = jax.random.split(rng)
    params = search.fresh(rng_init, 8)
    out: dict[str, np.ndarray] = {}
    _flatten("es_init_", params, out)
    for gen in range(3):
        rng, rng_gen = jax.random.split(rng)
        seeds = [1_000_000 + gen * 2, 1_000_001 + gen * 2]
        result = search.step(rng_gen, params, seeds, 2, 0.01)
        out[f"es_gen{gen}_fitness"] = np.asarray(result.fitness)
        out[f"es_gen{gen}_order"] = np.asarray(result.order)
        _flatten(f"es_gen{gen}_params_", result.params, out)
        params = result.params
    scores = search.food(params, [100_000, 100_001])
    out["es_final_food"] = np.asarray(scores)
    return out


def _capture(path) -> None:
    arrays = _run_world_es()
    np.savez(path, **arrays)
    print(f"captured {len(arrays)} arrays to {path}")


def _check(path) -> int:
    ref = np.load(path)
    got = _run_world_es()
    missing = sorted(set(ref.files) - set(got))
    extra = sorted(set(got) - set(ref.files))
    if missing or extra:
        print(f"key mismatch missing={missing} extra={extra}", file=sys.stderr)
        return 1
    bad = []
    for key in sorted(ref.files):
        if not np.array_equal(np.asarray(ref[key]), np.asarray(got[key])):
            bad.append(key)
    if bad:
        print(f"mismatched arrays ({len(bad)}): {bad[:20]}", file=sys.stderr)
        return 1
    print(f"bit-identical over {len(ref.files)} arrays")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("capture", "check"), required=True)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--ref", default=None)
    args = parser.parse_args(argv)
    if args.suite != "world_es":
        parser.error(f"unknown suite {args.suite!r} (available: world_es)")
    if args.mode == "capture":
        if not args.out:
            parser.error("--out is required for capture")
        _capture(args.out)
        return 0
    if not args.ref:
        parser.error("--ref is required for check")
    return _check(args.ref)


def _rich_config():
    from evolutionary_neural_networks.world.config import food_world_config

    food = {
        "WATER_BODIES": 1,
        "FOOD_CUES": True,
        "FOOD_CUE_RANDOM": True,
        "MOTOR_FLIP": True,
        "ALLOW_CARRY": True,
        "VISION_RANGE": 2,
        "HEAR_RANGE": 3.0,
        "GROW_SOCIAL": True,
        "PREDATORS": 2,
        "BOT_STEP_RATIO": 1,
        "NUM_BOTS": 2,
    }
    return food_world_config(food=food, num_agents=16, map_size=16, seed=3)


def _run_rich_world(build_world):
    import jax
    import jax.numpy as jnp

    from evolutionary_neural_networks.bench.arena import Arena
    from evolutionary_neural_networks.brains.reference import ForagerBrain

    out: dict[str, np.ndarray] = {}
    world = build_world(_rich_config(), food=True, shares={"forager": 0.5, "hunter": 0.5})
    ws = world.initialize(jax.random.PRNGKey(3))

    def step_body(state, _):
        state, _m = world.step(state, None)
        return state, None

    ws, _ = jax.lax.scan(step_body, ws, None, 400)
    _flatten("rich400_", ws, out)
    config = world.agent.config
    agent0 = jax.tree.map(lambda x: x[0], ws.agent_states)
    obs, _infos = world.agent.collect_obs(agent0, 0, ws)
    brain = ForagerBrain(config)
    carry = brain.initialize_carry(jax.random.PRNGKey(11), (int(config["HSIZE"]),))
    params = brain.init(jax.random.PRNGKey(11), carry, obs)
    total = None
    action = None
    for _ in range(400):
        action, carry = brain.apply(params, carry, obs)
        vals = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), action)
        total = vals if total is None else jax.tree.map(lambda a, b: a + b, total, vals)
    _flatten("rich_forager_sum_", total, out)
    _flatten("rich_forager_carry_", carry, out)
    for bench in ("cue-v1", "flip-v1", "water-v1"):
        arena = Arena(_rich_config(), ("mlp",), steps=400, benchmark=bench)
        template = arena.template(jax.random.PRNGKey(0))
        genomes = [arena.genome(name, template) for name in ("greedy", "forager")]
        res = arena.run(genomes, seeds=[0], batch=2)
        out[f"rich_{bench}_food"] = np.asarray(res.food)
        out[f"rich_{bench}_alive"] = np.asarray(res.steps_alive)
    return out


if __name__ == "__main__":
    sys.exit(main())
