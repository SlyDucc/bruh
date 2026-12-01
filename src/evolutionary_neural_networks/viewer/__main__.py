"""Run a JaxLife world and serve the viewer: python -m evolutionary_neural_networks.viewer --port 8080."""

from __future__ import annotations

import argparse
import sys
import time

from evolutionary_neural_networks.world.config import DEFAULTS

JAXLIFE_OPTIONS = ("seed", "num_agents", "num_bots", "map_size", "cell_size", "hsize", "brain", "terrain_init")
DEFAULT_FOOD_BRAINS = "lstm=0.5,mlp=0.5"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1", help="interface to bind (default: localhost only)")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--steps-per-tick", type=int, default=4, help="world steps per compiled chunk and snapshot")
    p.add_argument("--max-tps", type=float, default=30.0, help="snapshot rate cap; 0 means no cap")
    p.add_argument(
        "--world",
        choices=("food", "jaxlife"),
        default="food",
        help="food: random static food, only move/eat/reproduce (default); jaxlife: the original world",
    )
    p.add_argument(
        "--brains",
        default=None,
        help=f"brain types and their share of new random agents, e.g. {DEFAULT_FOOD_BRAINS} "
        f"(default for --world food: {DEFAULT_FOOD_BRAINS}; for --world jaxlife: JaxLife's --brain only)",
    )
    p.add_argument(
        "--log-dir",
        default=None,
        help="where to write config.json, metrics.jsonl and saved snapshots (default: runs/viewer-<time>)",
    )
    p.add_argument("--no-log", action="store_true", help="do not write logs (the Save button then fails)")
    p.add_argument(
        "--load", default=None, help="start from a saved snapshot (.pkl); its config replaces the world options"
    )
    p.add_argument("--food-initial", type=int, default=256, help="cells with food at the start")
    p.add_argument("--food-spawn", type=int, default=4, help="new food items per step")
    p.add_argument("--food-amount", type=float, default=32.0, help="energy in one food item")
    for name in JAXLIFE_OPTIONS:
        default = DEFAULTS[name]
        p.add_argument("--" + name.replace("_", "-"), type=type(default), default=default)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        import world.world  # noqa: F401 - JaxLife
    except ImportError:
        print("JaxLife is not importable. Run scripts/link_jaxlife.sh first.", file=sys.stderr)
        return 1

    import jax

    from evolutionary_neural_networks.viewer.server import ViewerServer
    from evolutionary_neural_networks.viewer.sim import Simulation
    from evolutionary_neural_networks.world.config import food_world_config, jaxlife_config
    from evolutionary_neural_networks.world.setup import build_world, parse_shares

    overrides = {k: getattr(args, k) for k in JAXLIFE_OPTIONS}
    food = args.world == "food"
    brains = args.brains or (DEFAULT_FOOD_BRAINS if food else None)
    try:
        shares = parse_shares(brains) if brains else None
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    loaded = None
    if args.load:
        from evolutionary_neural_networks import snapshot

        loaded = snapshot.load(args.load)
        config = loaded["config"]
        food = "FOOD_AMOUNT" in config
        genome = loaded["world_state"].agent_states.genome_params
        mixed = isinstance(genome, dict) and "type" in genome
        # A mixed population needs the same brain types in the same order; the shares only matter for
        # agents made from scratch. Older snapshots have no shares, so they get equal shares.
        shares = (loaded.get("shares") or dict.fromkeys(loaded["brain_types"], 1.0)) if mixed else None
        if mixed and args.brains:
            asked = parse_shares(args.brains)
            if list(asked) != list(loaded["brain_types"]):
                print(f"--brains must name {loaded['brain_types']} in that order for this snapshot", file=sys.stderr)
                return 2
            shares = asked
    elif food:
        overrides.pop("num_bots")
        food_settings = {
            "FOOD_INITIAL_CELLS": args.food_initial,
            "FOOD_SPAWN_PER_STEP": args.food_spawn,
            "FOOD_AMOUNT": args.food_amount,
        }
        config = food_world_config(food=food_settings, **overrides)
    else:
        config = jaxlife_config(**overrides)
    world = build_world(config, food=food, shares=shares)
    log_dir = None if args.no_log else (args.log_dir or f"runs/viewer-{time.strftime('%Y%m%d-%H%M%S')}")
    if hasattr(world.agent.network, "names"):
        brain_types = tuple(world.agent.network.names)
    else:
        brain_types = (str(config["BRAIN"]),)
    sim = Simulation(
        config,
        steps_per_tick=args.steps_per_tick,
        max_tps=args.max_tps,
        world=world,
        brain_types=brain_types,
        log_dir=log_dir,
        initial_state=loaded["world_state"] if loaded else None,
        shares=shares if hasattr(world.agent.network, "names") else None,
    )
    server = ViewerServer((args.host, args.port), sim)
    print(f"JAX devices: {jax.devices()}")
    print(f"World: {'food' if food else 'jaxlife'}, brain types: {', '.join(brain_types)}")
    print(f"Logging to {log_dir}" if log_dir else "Not logging (--no-log)")
    print(f"Viewer on http://{args.host}:{args.port}  (first chunk compiles; the page shows the status)")
    sim.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        sim.stop(timeout=5)
    return 0


if __name__ == "__main__":
    sys.exit(main())
