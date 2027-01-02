"""Extend lives and weather away initial cover as fresh cohorts survive successive winters."""

import math
from dataclasses import replace


def defaults(args):
    if args.max_active is None:
        args.max_active = 0.2 if args.survival else 0.0
    if args.harvest_every is None:
        args.harvest_every = 16 if args.survival else 0
    if args.crops is None:
        args.native_food |= args.survival
        args.crops = (20.0, 80.0)
    if args.survival:
        args.continual = args.place_memory = args.handling_memory = True
        if args.low is None:
            args.low = -25.0
        if args.max_shiver is None:
            args.max_shiver = 0.25
        if args.outcrop_cover is None:
            args.outcrop_cover = 0.8
        if args.max_years is None:
            args.max_years = max(16, args.years)
        if args.advance_at is None:
            args.advance_at = 0.4


def check(args):
    if not args.survival:
        if any(option is not None for option in (args.outcrop_cover, args.max_years, args.advance_at)):
            raise ValueError("Outcrop cover and progressive years require --survival")
        return
    if args.max_years < args.years or not 0 < args.advance_at <= 1:
        raise ValueError("Use at least the initial years and a survival fraction in (0, 1]")
    if args.score_from:
        raise ValueError("Seasonal survival scores whole lives from birth")


def lifespan(track):
    """Count the fraction of scheduled steps each body lived through, including all dead time in the denominator."""
    return track[..., 11].mean(axis=(-2, -1), dtype=float) * 100


def advance(trial, stats, args, archive, stream):
    """Change only future maps and retire comparisons that depend on the old horizon."""
    if not trial.survival or trial.years >= args.max_years or stats["survival"] < args.advance_at:
        return trial
    years = min(2 * trial.years, args.max_years)
    remaining = math.log2(args.max_years / years) / math.log2(args.max_years / args.years)
    archive.entries.clear()
    if stream.contest is not None:
        stream.contest.pending = None
    return replace(trial, years=years, outcrop_cover=remaining * args.outcrop_cover)
