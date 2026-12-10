"""Reference test for the hunt and nut arenas (ADR 0010): does the world reward cooperation before evolution?

    XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 .venv/bin/python experiments/hunt_reference.py [--seeds 32] [--steps 400]

Runs the scripted `hunter` on hunt-v1, hunt-v1-ctrl, nut-v1, and nut-v1-ctrl and prints, per arena, the food
eaten per agent, the food eaten by the whole group, and the bot kills per episode (mean over seeds).
Groups should get kills and clearly more food than the solo control, and the solo control should get 0 kills.
"""

from __future__ import annotations

import argparse

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.bench.arena import SEED_OFFSET, Arena
from evolutionary_neural_networks.world.config import food_world_config

ARENAS = ("hunt-v1", "hunt-v1-ctrl", "nut-v1", "nut-v1-ctrl")


def run_arena(benchmark: str, seeds: list[int], steps: int) -> dict:
    arena = Arena(food_world_config(num_agents=16, map_size=32), ("hunter",), steps=steps, benchmark=benchmark)
    k = arena.num_alive
    genome = arena.genome("hunter", arena.template(jax.random.PRNGKey(0)))
    group = jax.vmap(arena._prepare)(jax.tree.map(lambda x: jnp.broadcast_to(x, (k, *jnp.shape(x))), genome))

    def one(key):
        ws = arena.world.initialize(key)
        a = ws.agent_states
        alive = jnp.arange(a.alive.shape[0]) < k
        a = a.replace(alive=alive, energy=jnp.where(alive, arena.config["INITIAL_ENERGY"], 0.0), genome_params=None)
        ws = ws.replace(agent_states=a, t=jnp.int32(ws.t))

        def body(ws, _):
            timer = ws.bot_states.memory[:, 0]
            ws, eat_k = arena._step_fast(ws, group)
            killed = (timer <= 1e-6) & (ws.bot_states.memory[:, 0] >= 0.99)  # the respawn timer starts on a kill
            return ws, (eat_k, killed.sum())

        _, (food, kills) = jax.lax.scan(body, ws, None, steps)
        return food.sum(axis=0), kills.sum()

    keys = jnp.stack([jax.random.PRNGKey(SEED_OFFSET + s) for s in seeds])
    food, kills = jax.device_get(jax.jit(jax.vmap(one))(keys))
    return {"food": np.asarray(food), "kills": np.asarray(kills)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=32)
    parser.add_argument("--steps", type=int, default=400)
    args = parser.parse_args()
    seeds = list(range(args.seeds))
    head = f"{'arena':14} {'food/agent':>11} {'group food':>11} {'kills':>7} {'episodes with a kill':>21}"
    print(f"{head} {'food with kill':>15} {'food without':>13}")
    for name in ARENAS:
        res = run_arena(name, seeds, args.steps)
        per_agent = res["food"].mean()
        group = res["food"].sum(axis=1).mean()
        kills = res["kills"]
        by_episode = res["food"].sum(axis=1)
        with_kill = by_episode[kills > 0].mean() if (kills > 0).any() else float("nan")
        without = by_episode[kills == 0].mean() if (kills == 0).any() else float("nan")
        episodes = f"{int((kills > 0).sum())}/{len(seeds)}"
        row = f"{name:14} {per_agent:11.1f} {group:11.1f} {kills.mean():7.2f} {episodes:>21}"
        print(f"{row} {with_kill:15.1f} {without:13.1f}")


if __name__ == "__main__":
    main()
