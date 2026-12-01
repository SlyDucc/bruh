"""Run evolution without the viewer.

    python -m evolutionary_neural_networks.train --steps 100000 --log-dir runs/evo-1
    python -m evolutionary_neural_networks.train --steps 50000 --load runs/evo-1/snapshots/step00100000.pkl \\
        --log-dir runs/evo-1

Logs metrics, saves a snapshot every --snapshot-every steps, and scores each snapshot on food-v1, so
runs/<run>/bench.jsonl shows whether the population gets better. Ctrl+C stops the run and saves a snapshot.
"""

from __future__ import annotations

import argparse
import sys
import time

from evolutionary_neural_networks.world.cli import add_world_args, world_from_args


def build_parser() -> argparse.ArgumentParser:
    """The trainer's options (the dashboard builds its form from them)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", type=int, default=100_000, help="world steps to run (after the loaded snapshot's step)")
    p.add_argument("--log-dir", default=None, help="run directory (default: runs/train-<time>)")
    p.add_argument("--chunk", type=int, default=256, help="world steps per compiled call and metrics row")
    p.add_argument("--snapshot-every", type=int, default=10_000, help="save and score every this many world steps")
    p.add_argument("--bench-seeds", type=int, default=8, help="food-v1 seeds per snapshot; 0 turns scoring off")
    p.add_argument("--bench-agents", type=int, default=8, help="agents scored for each brain type")
    p.add_argument("--bench-steps", type=int, default=400, help="steps per food-v1 arena")
    p.add_argument("--bench-batch", type=int, default=64, help="arenas run in parallel")
    add_world_args(p)
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        import world.world  # noqa: F401 - JaxLife
    except ImportError:
        print("JaxLife is not importable. Run scripts/link_jaxlife.sh first.", file=sys.stderr)
        return 1

    import jax

    from evolutionary_neural_networks.train.loop import TrainOptions, train

    try:
        setup = world_from_args(args)
        opts = TrainOptions(
            steps=args.steps,
            chunk=args.chunk,
            snapshot_every=args.snapshot_every,
            bench_seeds=args.bench_seeds,
            bench_agents=args.bench_agents,
            bench_steps=args.bench_steps,
            bench_batch=args.bench_batch,
        )
        opts.check()
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    log_dir = args.log_dir or f"runs/train-{time.strftime('%Y%m%d-%H%M%S')}"
    print(f"JAX devices: {jax.devices()}")
    print(f"World: {'food' if setup.food else 'jaxlife'}, brain types: {', '.join(setup.brain_types)}")
    train(setup, log_dir, opts, out=lambda msg: print(msg, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
