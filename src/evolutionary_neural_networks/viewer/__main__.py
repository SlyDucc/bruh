"""Run a JaxLife world and serve the viewer: python -m evolutionary_neural_networks.viewer --port 8080.

With --arena GENOMES.npz, show one benchmark arena episode of evolved genomes instead (bench/replay.py).
"""

from __future__ import annotations

import argparse
import sys
import time

from evolutionary_neural_networks.world.cli import add_world_args, world_from_args


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1", help="interface to bind (default: localhost only)")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--steps-per-tick", type=int, default=4, help="world steps per compiled chunk and snapshot")
    p.add_argument("--max-tps", type=float, default=30.0, help="snapshot rate cap; 0 means no cap")
    p.add_argument(
        "--log-dir",
        default=None,
        help="where to write config.json, metrics.jsonl and saved snapshots (default: runs/viewer-<time>)",
    )
    p.add_argument("--no-log", action="store_true", help="do not write logs (the Save button then fails)")
    p.add_argument("--start-paused", action="store_true", help="show the first state and wait for Resume")
    p.add_argument(
        "--arena",
        default=None,
        help="genome file of an evolution search (genomes.npz): show its benchmark arena, not the world options",
    )
    p.add_argument("--arena-rank", type=int, default=0, help="--arena: the genome to show (0 = best)")
    p.add_argument("--arena-seed", type=int, default=0, help="--arena: the benchmark seed of the episode")
    p.add_argument("--arena-benchmark", default=None, help="--arena: the arena (default: the benchmark of the file)")
    add_world_args(p)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        import world.world  # noqa: F401 - JaxLife
    except ImportError:
        print("JaxLife is not importable. Run scripts/link_jaxlife.sh first.", file=sys.stderr)
        return 1

    import jax

    from evolutionary_neural_networks.viewer.sim import Simulation

    if args.arena:
        return _serve_arena(args)
    try:
        setup = world_from_args(args)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    log_dir = None if args.no_log else (args.log_dir or f"runs/viewer-{time.strftime('%Y%m%d-%H%M%S')}")
    sim = Simulation(
        setup.config,
        steps_per_tick=args.steps_per_tick,
        max_tps=args.max_tps,
        world=setup.world,
        brain_types=setup.brain_types,
        log_dir=log_dir,
        initial_state=setup.initial_state,
        shares=setup.shares,
    )
    print(f"JAX devices: {jax.devices()}")
    print(f"World: {'food' if setup.food else 'jaxlife'}, brain types: {', '.join(setup.brain_types)}")
    print(f"Logging to {log_dir}" if log_dir else "Not logging (--no-log)")
    return _serve(args, sim)


def _serve_arena(args) -> int:
    from evolutionary_neural_networks.bench.replay import arena_replay
    from evolutionary_neural_networks.viewer.sim import MAX_SEED, Simulation

    if not 0 <= args.arena_seed <= MAX_SEED:
        print(f"--arena-seed must be from 0 to {MAX_SEED}", file=sys.stderr)
        return 2
    try:
        replay = arena_replay(args.arena, rank=args.arena_rank, benchmark=args.arena_benchmark)
    except (ValueError, OSError) as e:
        print(e, file=sys.stderr)
        return 2
    log_dir = None if args.no_log else (args.log_dir or f"runs/viewer-{time.strftime('%Y%m%d-%H%M%S')}")
    sim = Simulation(
        {**replay.config, "INIT_RNG": args.arena_seed},
        steps_per_tick=args.steps_per_tick,
        max_tps=args.max_tps,
        world=replay.world,
        brain_types=replay.brain_types,
        log_dir=log_dir,
        make_state=replay.make_state,
        pause_at=replay.steps,
    )
    print(
        f"Arena {replay.benchmark}, seed {args.arena_seed}: genomes {replay.ranks_of(args.arena_seed)} of {args.arena} "
        f"({replay.group_mode}); "
        f"the episode is {replay.steps} steps (the viewer pauses there). Reset with a seed for another episode."
    )
    return _serve(args, sim)


def _serve(args, sim) -> int:
    from evolutionary_neural_networks.viewer.server import ViewerServer

    server = ViewerServer((args.host, args.port), sim)
    print(f"Viewer on http://{args.host}:{args.port}  (first chunk compiles; the page shows the status)")
    if args.start_paused:
        sim.control({"action": "pause"})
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
