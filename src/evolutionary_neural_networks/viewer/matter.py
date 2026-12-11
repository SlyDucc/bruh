"""Serve a material world in the viewer: python -m evolutionary_neural_networks.viewer.matter --port 8080.

CPU-only by default: `main` sets `JAX_PLATFORMS=cpu` before importing JAX
or the simulation, unless `--gpu` is passed. Nothing starts on import.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the matter viewer command line."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1", help="interface to bind (default: localhost only)")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--size", nargs=3, type=int, default=[32, 16, 32], metavar=("X", "Y", "Z"))
    p.add_argument("--agents", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps-per-tick", type=int, default=1)
    p.add_argument("--max-tps", type=float, default=10.0)
    p.add_argument("--start-paused", action="store_true", help="show the first state and wait for Resume")
    p.add_argument("--genome", type=pathlib.Path, default=None, help="replay one saved genome in every agent")
    p.add_argument("--gpu", action="store_true", help="allow JAX to use a GPU (owner opt-in)")
    p.add_argument("--sandbox", action="store_true", help="serve the 3D physics sandbox (starts paused)")
    p.add_argument(
        "--grid", nargs=3, type=int, default=None, metavar=("X", "Y", "Z"), help="grid size (overrides --size)"
    )
    p.add_argument("--preset", default=None, help="sandbox preset name (default with --sandbox: empty)")
    p.add_argument(
        "--scene", type=pathlib.Path, default=None, help="load a sandbox scene .npz file (implies --sandbox)"
    )
    args = p.parse_args(argv)
    if args.scene is not None:
        args.sandbox = True
    if args.sandbox and args.preset is None and args.scene is None:
        args.preset = "empty"
    if args.grid is not None:
        args.size = list(args.grid)
    return args


def main(argv: list[str] | None = None) -> int:
    """Build the simulation and serve it until Ctrl-C."""
    args = parse_args(argv)
    if not args.gpu:
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
    from evolutionary_neural_networks.viewer.server import ViewerServer

    try:
        if args.sandbox:
            from evolutionary_neural_networks.viewer.sandbox_sim import SandboxSimConfig, SandboxSimulation

            sim = SandboxSimulation(
                SandboxSimConfig(
                    size_x=args.size[0],
                    size_y=args.size[1],
                    size_z=args.size[2],
                    num_agents=args.agents,
                    seed=args.seed,
                    steps_per_tick=args.steps_per_tick,
                    max_tps=args.max_tps,
                    genome_path=args.genome,
                    preset=args.preset,
                )
            )
            if args.scene is not None:
                sim.import_scene_bytes(pathlib.Path(args.scene).read_bytes())
        else:
            from evolutionary_neural_networks.viewer.matter_sim import MatterSimConfig, MatterSimulation

            config = MatterSimConfig(
                size_x=args.size[0],
                size_y=args.size[1],
                size_z=args.size[2],
                num_agents=args.agents,
                seed=args.seed,
                steps_per_tick=args.steps_per_tick,
                max_tps=args.max_tps,
                genome_path=args.genome,
            )
            sim = MatterSimulation(config)
    except (OSError, ValueError, AssertionError) as e:
        print(e, file=sys.stderr)
        return 2
    server = ViewerServer((args.host, args.port), sim, page="matter_viewer.html")
    print(f"Viewer on http://{args.host}:{args.port}  (first step compiles; the page shows the status)")
    if args.start_paused or args.sandbox:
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
