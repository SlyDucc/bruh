"""Reference gate for the hunt and nut arenas (ADR 0011): does the world reward cooperation before evolution?

    XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 .venv/bin/python experiments/hunt_reference.py [--seeds 32] [--steps 400]
        [--pairs hunt-v2:hunt-v2-ctrl,nut-v2:nut-v2-ctrl,nut-v2-pair:nut-v2-ctrl,nut-v2-pair-chip:nut-v2-chip-ctrl]

For each group arena and its solo control, runs the scripted `hunter` (coordinated: hits a bot only with an ally in
view) and the scripted `forager` (uncoordinated: never hunts). Prints food per agent, group food, and bot kills per
episode and chip food dropped per episode (mean over seeds; 0.0 for arenas without chips), then the 3 gate
checks:

1. solo kills == 0 and solo chip food == 0.0 (the hunter alone on the control);
2. hunter group food >= 1.5 x forager group food on the group arena;
3. hunter food per agent in the group > the best solo food per agent (hunter or forager on the control).
"""

from __future__ import annotations

import argparse

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.bench.arena import SEED_OFFSET, Arena
from evolutionary_neural_networks.world.config import food_world_config

DEFAULT_PAIRS = "hunt-v2:hunt-v2-ctrl,nut-v2:nut-v2-ctrl,nut-v2-pair:nut-v2-ctrl"


def run_arena(benchmark: str, brain: str, seeds: list[int], steps: int) -> dict:
    arena = Arena(food_world_config(num_agents=16, map_size=32), (brain,), steps=steps, benchmark=benchmark)
    k = arena.num_alive
    carcass = float(arena.config.get("PRED_CARCASS_FOOD", 0.0))
    genome = arena.genome(brain, arena.template(jax.random.PRNGKey(0)))
    group = jax.vmap(arena._prepare)(jax.tree.map(lambda x: jnp.broadcast_to(x, (k, *jnp.shape(x))), genome))

    def one(key):
        ws = arena.world.initialize(key)
        a = ws.agent_states
        alive = jnp.arange(a.alive.shape[0]) < k
        a = a.replace(alive=alive, energy=jnp.where(alive, arena.config["INITIAL_ENERGY"], 0.0), genome_params=None)
        ws = ws.replace(agent_states=a, t=jnp.int32(ws.t))

        def body(ws, _):
            mem0 = ws.bot_states.memory
            ws, eat_k = arena._step_fast(ws, group)
            mem1 = ws.bot_states.memory
            killed = (mem0[:, 0] <= 1e-6) & (mem1[:, 0] >= 0.99)  # the respawn timer starts on a kill
            chips = jnp.maximum(mem1[:, 5] - mem0[:, 5], 0.0).sum() * carcass  # slot 5: chips paid / carcass
            return ws, (eat_k, killed.sum(), chips)

        _, (food, kills, chips) = jax.lax.scan(body, ws, None, steps)
        return food.sum(axis=0), kills.sum(), chips.sum()

    keys = jnp.stack([jax.random.PRNGKey(SEED_OFFSET + s) for s in seeds])
    food, kills, chips = jax.device_get(jax.jit(jax.vmap(one))(keys))
    food, kills, chips = np.asarray(food), np.asarray(kills), np.asarray(chips)
    return {
        "per_agent": float(food.mean()),
        "group": float(food.sum(axis=1).mean()),
        "kills": float(kills.mean()),
        "chips": float(chips.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=32)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--pairs", default=DEFAULT_PAIRS, help="group:control pairs, comma separated")
    args = parser.parse_args()
    seeds = list(range(args.seeds))
    print(f"{'arena':16} {'brain':8} {'food/agent':>11} {'group food':>11} {'kills':>7} {'chip food':>10}")
    cache: dict[tuple[str, str], dict] = {}

    def get(name: str, brain: str) -> dict:
        if (name, brain) not in cache:
            r = cache[(name, brain)] = run_arena(name, brain, seeds, args.steps)
            print(
                f"{name:16} {brain:8} {r['per_agent']:11.1f} {r['group']:11.1f} {r['kills']:7.2f} {r['chips']:10.1f}",
                flush=True,
            )
        return cache[(name, brain)]

    verdicts = []
    for pair in args.pairs.split(","):
        group_name, ctrl_name = pair.split(":")
        hunter, forager = get(group_name, "hunter"), get(group_name, "forager")
        solo_h, solo_f = get(ctrl_name, "hunter"), get(ctrl_name, "forager")
        ratio = hunter["group"] / max(forager["group"], 1e-9)
        best_solo = max(solo_h["per_agent"], solo_f["per_agent"])
        checks = (solo_h["kills"] == 0.0 and solo_h["chips"] == 0.0, ratio >= 1.5, hunter["per_agent"] > best_solo)
        verdicts.append(
            f"{group_name:16} solo kills {solo_h['kills']:.2f} chips {solo_h['chips']:.1f} | "
            f"hunter/forager group {ratio:.2f}x | "
            f"group {hunter['per_agent']:.1f}/agent vs best solo {best_solo:.1f} | "
            f"{'PASS' if all(checks) else 'FAIL'} {['ok' if c else 'no' for c in checks]}"
        )
    print(
        "\ngate (solo kills 0 and chips 0, hunter >= 1.5x forager group food, group per agent > best solo per agent):"
    )
    print("\n".join(verdicts))


if __name__ == "__main__":
    main()
