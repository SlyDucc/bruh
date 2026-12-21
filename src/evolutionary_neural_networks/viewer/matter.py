"""Serve a material world in the viewer: python -m evolutionary_neural_networks.viewer.matter --port 8080.

`main` picks the device via `viewer.device` (CPU by default, a free GPU for
`--sandbox`, `--gpu`/`--cpu` to force) before importing JAX or the simulation.
Nothing starts on import.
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
    p.add_argument("--max-tps", type=float, default=30.0)
    p.add_argument("--start-paused", action="store_true", help="show the first state and wait for Resume")
    p.add_argument("--genome", type=pathlib.Path, default=None, help="replay one saved genome in every agent")
    p.add_argument(
        "--training",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="manage local evolution runs and replay checkpoints (default: on for localhost)",
    )
    p.add_argument("--gpu", action="store_true", help="allow JAX to use a GPU (opt-in)")
    p.add_argument("--cpu", action="store_true", help="force JAX onto the CPU")
    p.add_argument(
        "--physics-ticks",
        type=int,
        default=None,
        help="physics ticks per step, 1..16 (default: the value saved with --genome, else 4)",
    )
    p.add_argument("--no-warmup", action="store_true", help="skip background sandbox warmup")
    p.add_argument(
        "--fluid-flow", action=argparse.BooleanOptionalAction, help="override the saved sandbox solver (face or block)"
    )
    p.add_argument("--sandbox", action="store_true", help="serve the 3D physics sandbox (starts paused)")
    p.add_argument(
        "--grid", nargs=3, type=int, default=None, metavar=("X", "Y", "Z"), help="grid size (overrides --size)"
    )
    p.add_argument("--preset", default=None, help="sandbox preset name (default with --sandbox: empty)")
    p.add_argument(
        "--scene", type=pathlib.Path, default=None, help="load a sandbox scene .npz file (implies --sandbox)"
    )
    args = p.parse_args(argv)
    if args.scene is not None or args.fluid_flow is not None:
        args.sandbox = True
    if args.sandbox and args.preset is None and args.scene is None:
        args.preset = "empty"
    if args.grid is not None:
        args.size = list(args.grid)
    local = args.host in ("localhost", "127.0.0.1")
    if args.training is None:
        args.training = local
    elif args.training:
        if not local:
            p.error("--training requires a local matter viewer")
        args.start_paused = True
    if args.gpu and args.cpu:
        p.error("--gpu and --cpu are mutually exclusive")
    if args.physics_ticks is not None and not 1 <= args.physics_ticks <= 16:
        p.error("--physics-ticks must be between 1 and 16")
    return args


def _apply_device(args: argparse.Namespace) -> bool:
    """Select the JAX device for `args` and apply its env updates. False means `main` should exit 2."""
    from evolutionary_neural_networks.viewer.device import configure_jax_cache, select_viewer_device

    try:
        device, reason, env_updates = select_viewer_device(
            sandbox=args.sandbox, gpu=args.gpu, cpu=args.cpu, env=os.environ
        )
    except ValueError as e:
        print(e, file=sys.stderr)
        return False
    os.environ.update(env_updates)
    configure_jax_cache(os.environ)
    print(f"Device: {device} ({reason})")
    return True


def _build_sandbox_sim(args: argparse.Namespace):
    """Build the sandbox simulation for `args`, importing any `--scene` before the caller starts it."""
    from evolutionary_neural_networks.viewer.sandbox.sim import SandboxSimConfig, SandboxSimulation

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
            physics_ticks=args.physics_ticks,
            fluid_flow=args.fluid_flow,
            warmup=not args.no_warmup,
        )
    )
    if args.scene is not None:
        sim.import_scene_bytes(pathlib.Path(args.scene).read_bytes())
    return sim


def _build_matter_sim(args: argparse.Namespace):
    """Build the plain matter simulation for `args`."""
    from evolutionary_neural_networks.viewer.matter_sim import MatterSimConfig, MatterSimulation

    config = MatterSimConfig(
        size_x=args.size[0],
        size_y=args.size[1],
        size_z=args.size[2],
        num_agents=args.agents,
        physics_ticks=args.physics_ticks,
        seed=args.seed,
        steps_per_tick=args.steps_per_tick,
        max_tps=args.max_tps,
        genome_path=args.genome,
    )
    return MatterSimulation(config)


def _build_sim(args: argparse.Namespace):
    """Build the simulation selected by `args`, or None after printing the build error."""
    try:
        sim = _build_sandbox_sim(args) if args.sandbox else _build_matter_sim(args)
    except (OSError, ValueError, AssertionError) as e:
        print(e, file=sys.stderr)
        return None
    if args.training:
        from evolutionary_neural_networks.viewer.training import TrainingViewer

        return TrainingViewer(sim)
    return sim


def _serve(args: argparse.Namespace, sim) -> int:
    """Serve `sim` until Ctrl-C, starting paused when `--start-paused` or `--sandbox` asks for it."""
    from evolutionary_neural_networks.viewer.server import ViewerServer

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


def main(argv: list[str] | None = None) -> int:
    """Build the simulation and serve it until Ctrl-C."""
    args = parse_args(argv)
    if not _apply_device(args):
        return 2
    sim = _build_sim(args)
    if sim is None:
        return 2
    return _serve(args, sim)


if __name__ == "__main__":
    sys.exit(main())
