"""Compare foraging policies and optional communication controls on the same two-agent holdout worlds."""

import argparse
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from evolutionary_neural_networks.scenarios.evaluation.foraging import holdout_pairs
from evolutionary_neural_networks.scenarios.foraging import checkpoint, paired, partners
from evolutionary_neural_networks.scenarios.foraging.benchmark import Ecosystem, add_world_options, evaluate, world_args
from evolutionary_neural_networks.scenarios.foraging.evolve import settings
from evolutionary_neural_networks.scenarios.foraging.mismatched import Mismatched, donor_pairs
from evolutionary_neural_networks.scenarios.foraging.replies import ReplyCheck
from evolutionary_neural_networks.scenarios.runner import stage1_defaults
from evolutionary_neural_networks.scenarios.runner.run_manifest import capture_run_environment, complete_run_manifest
from evolutionary_neural_networks.scenarios.stages import STAGES


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="summary.json gives live minus control with paired 95% intervals. Rates are per 1,000 live steps.",
    )
    parser.add_argument("--start", type=Path, required=True, help="Checkpoint directory to evaluate as live")
    parser.add_argument("--partner", type=Path, help="Compatible checkpoint for slot 1 alongside --start in slot 0")
    parser.add_argument("--baseline", type=Path, help="Optional second checkpoint directory, evaluated unchanged")
    parser.add_argument(
        "--policies-only",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Run only the live policy and any --baseline, keeping each policy's communication intact",
    )
    parser.add_argument("--mismatched", action="store_true", help="Also listen to unrelated pairs at the same step")
    parser.add_argument("--replies", action="store_true", help="Check both directions by blocking one returned call")
    parser.add_argument("--out", type=Path, required=True, help="New directory for scores and live replays")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--holdout-worlds", type=int, default=256)
    parser.add_argument("--holdout-offset", type=int, default=0, help="Skip this many worlds in each fixed sequence")
    parser.add_argument("--steps", type=int, default=stage1_defaults.STEPS)
    parser.add_argument("--interval", type=int, default=STAGES["stage2"].defaults["food_interval"])
    parser.add_argument("--explore", type=float, default=0.08)
    add_world_options(parser, mixed=False)
    parser.add_argument("--extra-food-density", type=float, default=0.05, help="Set to zero for standard worlds only")
    parser.add_argument("--draws", type=int, default=4000, help="Number of bootstrap resamples of whole worlds")
    parser.add_argument("--bootstrap-seed", type=int, default=89231)
    args = world_args(parser, argv)
    if getattr(args, "policies_only", False) and (args.mismatched or args.replies):
        parser.error("--policies-only cannot be combined with --mismatched or --replies")
    if any(path is not None and not path.is_dir() for path in (args.start, args.partner, args.baseline)):
        parser.error("Checkpoints must be directories")
    if args.holdout_worlds < 2 or args.draws < 1 or args.bootstrap_seed < 0:
        parser.error("Use at least two worlds, a positive draw count and a nonnegative bootstrap seed")
    if args.holdout_offset < 0:
        parser.error("--holdout-offset must be nonnegative")
    if not 0 < args.interval < args.steps:
        parser.error("The food interval must be positive and shorter than the episode")
    if not 0 <= args.explore <= 1:
        parser.error("Exploration must be in [0, 1]")
    if not math.isfinite(args.extra_food_density) or args.extra_food_density < 0:
        parser.error("Extra food density must be finite and nonnegative")
    return args


options = parse_args


def policies(args):
    def load(path):
        if args.partner is not None:
            partners.check_checkpoint(path)
        return checkpoint.initialize(0, path)

    live = load(args.start)
    if args.partner is not None:
        live = partners.pair(live, load(args.partner))
    agents = {"live": live}
    if not getattr(args, "policies_only", False):
        agents.update(_controls(args, live))
    if args.baseline is not None:
        agents["baseline"] = load(args.baseline)
    return agents


def _controls(args, live):
    agents = {}
    if live.voice is not None:
        for mode in ("deaf", "mute", "reverse", "invert"):
            agents[mode] = replace(live, voice=replace(live.voice, mode=mode))
        if args.mismatched:
            agents["mismatched"] = live
        if args.replies:
            agents["miss_reply"] = live
    elif args.replies:
        raise ValueError("--replies requires --start to have voice weights")
    elif args.mismatched:
        raise ValueError("--mismatched requires --start to have voice weights")
    elif args.baseline is None:
        raise ValueError("Provide --baseline when --start has no voice weights")
    return agents


def pairing(args):
    """Build the ordered world pairs and the index used to check saved comparisons."""
    pairs = holdout_pairs(args.holdout_worlds, offset=args.holdout_offset)
    donors = donor_pairs(len(pairs), offset=args.holdout_offset) if args.mismatched else []
    arrays: dict[str, Any] = {}
    for prefix, group in (("", pairs), ("donor_", donors)):
        if group:
            seeds, keys = zip(*group, strict=True)
            arrays[prefix + "seeds"] = np.asarray(seeds)
            arrays[prefix + "keys"] = torch.stack(keys).cpu().numpy()
    return pairs, donors, arrays


def world_pairs(args):
    pairs, donors, arrays = pairing(args)
    np.savez(args.out / "pairing.npz", **arrays)
    return pairs, donors


def policy_hashes(args):
    paths = {"start": args.start, "partner": args.partner, "baseline": args.baseline}
    return {role: checkpoint.fingerprints(path) for role, path in paths.items() if path is not None}


def compare(args, agents, name, env, pairs, draws, donors):
    scores, samples, hashes = {}, {}, {}
    seeds = [seed for seed, _ in pairs]
    replies = ReplyCheck() if args.replies else None
    for mode, agent in agents.items():
        directory = args.out / name / mode
        scene = env
        if mode == "mismatched":
            scene = Mismatched(env.steps, env.interval, env.density, donors, **env.layout)
        elif replies and mode == "miss_reply":
            scene = replies.control(env)
        observe = replies.observer(mode) if replies else None
        record = mode == "live" or getattr(args, "policies_only", False)
        scores[mode] = evaluate(agent, scene, pairs, args.explore, directory, recording=record, observe=observe)
        hashes[mode] = hashlib.sha256((directory / "scores.npz").read_bytes()).hexdigest()
        with np.load(directory / "scores.npz") as data:
            samples[mode] = paired.estimates(data, env, seeds, draws)
        for metric in ("both_fed", "shorter_life", "both_finished"):
            scores[mode][metric] = float(samples[mode][metric][0])
        print(name, mode, scores[mode], flush=True)
    live = samples.pop("live")
    changes = {mode: paired.difference(live, values) for mode, values in samples.items()}
    result = dict(**env.layout, density=env.density, scores=scores, live_minus=changes)
    result["scores_sha256"] = hashes
    if replies:
        result["replies"] = replies.save(args.out / name / "replies.json", seeds)
    return result


@torch.no_grad()
def main(argv=None):
    args = parse_args(argv)
    with torch.device(args.device):
        hashes = policy_hashes(args)
        agents = policies(args)
        if policy_hashes(args) != hashes:
            raise ValueError("Checkpoint changed while loading the comparison")
        manifest = complete_run_manifest(capture_run_environment(argv), args, agents["live"].brain.config)
        manifest["policy_sha256"] = hashes
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        pairs, donors = world_pairs(args)
        rng = np.random.default_rng(args.bootstrap_seed)
        draws = rng.integers(len(pairs), size=(args.draws, len(pairs)))
        summary = {}
        for name, density in settings(args):
            env = Ecosystem.from_options(args, args.steps, args.interval, density)
            summary[name] = compare(args, agents, name, env, pairs, draws, donors)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
