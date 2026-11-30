"""Run a JaxLife world and serve the viewer: python -m evolutionary_neural_networks.viewer --port 8080."""

from __future__ import annotations

import argparse
import sys

from evolutionary_neural_networks.viewer.sim import DEFAULTS


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1", help="interface to bind (default: localhost only)")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--steps-per-tick", type=int, default=4, help="world steps per compiled chunk and snapshot")
    p.add_argument("--max-tps", type=float, default=30.0, help="snapshot rate cap; 0 means no cap")
    for name in ("seed", "num_agents", "num_bots", "map_size", "cell_size", "hsize", "brain", "terrain_init"):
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
    from evolutionary_neural_networks.viewer.sim import Simulation, jaxlife_config

    overrides = {
        k: getattr(args, k)
        for k in ("seed", "num_agents", "num_bots", "map_size", "cell_size", "hsize", "brain", "terrain_init")
    }
    sim = Simulation(jaxlife_config(**overrides), steps_per_tick=args.steps_per_tick, max_tps=args.max_tps)
    server = ViewerServer((args.host, args.port), sim)
    print(f"JAX devices: {jax.devices()}")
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
