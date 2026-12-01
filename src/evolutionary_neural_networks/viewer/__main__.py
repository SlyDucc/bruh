"""Run a JaxLife world and serve the viewer: python -m evolutionary_neural_networks.viewer --port 8080."""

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

    from evolutionary_neural_networks.viewer.server import ViewerServer
    from evolutionary_neural_networks.viewer.sim import Simulation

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
    server = ViewerServer((args.host, args.port), sim)
    print(f"JAX devices: {jax.devices()}")
    print(f"World: {'food' if setup.food else 'jaxlife'}, brain types: {', '.join(setup.brain_types)}")
    print(f"Logging to {log_dir}" if log_dir else "Not logging (--no-log)")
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
