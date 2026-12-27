"""Build Stage 1 summary dicts, pass verdicts, and terminal lines from checkpoint results."""

from __future__ import annotations

import time

import numpy as np

_COMPETITION_META_KEYS = (
    "eval_alive_frac",
    "eval_alive_steps",
    "eval_alive_std",
    "eval_alive_p50",
    "eval_alive_p90",
    "eval_competitive_rank",
    "eval_pop_food_mean",
    "eval_pop_food_best",
    "eval_pop_alive_frac",
    "holdout_alive_frac",
)

__all__ = ["build_summary", "judge_pass"]


def judge_pass(best_food: float, best_knockout: float | None, random_food: float, blind_food: float) -> bool | None:
    """Stage 1 pass bar (ADR 0034), judged on the best checkpoint; returns None when learning-off was skipped."""
    if best_knockout is None:
        return None
    return bool(best_food >= 3.0 * random_food and best_food > max(0.0, blind_food, best_knockout))


def _holdout_fields(result, holdout_pairs_list) -> tuple[dict, str]:
    """Return summary holdout fields and print suffix from deferred or per-eval holdout results."""
    saved_holdout = list(result.best_payload[2:])
    last_holdout = list(result.last_payload[2:])
    if result.holdout_outcome is not None:
        ho = result.holdout_outcome
        fields = {
            "holdout_schedule": "end",
            "holdout_seeds": len(holdout_pairs_list),
            "best_holdout_food_plastic": ho["holdout_food_plastic"],
            "best_holdout_food_knockout": ho.get("holdout_food_knockout"),
            **{k: v for k, v in ho.items() if k not in {"holdout_food_plastic", "holdout_food_knockout"}},
        }
        suffix = f" holdout_plastic={ho['holdout_food_plastic']:.3f}"
        if ho.get("holdout_food_knockout") is not None:
            suffix += f" holdout_knockout={ho['holdout_food_knockout']:.3f}"
        return fields, suffix
    if saved_holdout:
        fields = {
            "holdout_schedule": "every_eval",
            "holdout_seeds": len(holdout_pairs_list),
            "best_holdout_food_plastic": saved_holdout[0],
            "best_holdout_food_knockout": saved_holdout[1],
            "final_holdout_food_plastic": last_holdout[0],
            "final_holdout_food_knockout": last_holdout[1],
        }
        suffix = f" holdout_plastic={saved_holdout[0]:.3f}"
        if saved_holdout[1] is not None:
            suffix += f" holdout_knockout={saved_holdout[1]:.3f}"
        return fields, suffix
    return {}, ""


def build_summary(ctx, result, started: float):
    """Return the Stage 1 summary dict and its final print line."""
    args = ctx.args
    if result.last_payload is None or result.best_payload is None:  # unreachable: final gen always evaluates
        raise RuntimeError("no evaluation ran")
    saved_eval_plastic, saved_eval_knockout = result.best_payload[:2]
    last_eval_plastic, last_eval_knockout = result.last_payload[:2]
    if ctx.random_food is None:  # --skip-baselines runs neither the random nor the blind control
        ratio = None
        stage1_pass = None
    else:
        ratio = saved_eval_plastic / ctx.random_food if ctx.random_food > 0 else float("inf")
        stage1_pass = judge_pass(saved_eval_plastic, saved_eval_knockout, ctx.random_food, ctx.blind_food)
    ko_ratio = (
        saved_eval_knockout / saved_eval_plastic if saved_eval_knockout is not None and saved_eval_plastic > 0 else None
    )
    summary = {
        "stage1_pass": stage1_pass,
        "judged_checkpoint": "best",
        "controls_measured": ["plastic", "learning_off"] if saved_eval_knockout is not None else ["plastic"],
        "eval_mode": args.eval_mode,
        "best_gen": int(result.best_gen),
        "eval_food_plastic": saved_eval_plastic,
        "eval_food_knockout": saved_eval_knockout,
        "best_eval_food_plastic": saved_eval_plastic,
        "best_eval_food_knockout": saved_eval_knockout,
        "final_eval_food_plastic": last_eval_plastic,
        "final_eval_food_knockout": last_eval_knockout,
        "random_food": ctx.random_food,
        "random_baseline": ctx.random_name,
        "blind_food": ctx.blind_food,
        "reactive_food": ctx.reactive_food,
        "ratio_vs_random": (ratio if np.isfinite(ratio) else "inf") if ratio is not None else None,
        "knockout_ratio": ko_ratio,
        "seed": args.seed,
        "pop": args.pop,
        "agents_per_world": args.agents_per_world,
        "gens": args.gens,
        "steps": args.steps,
        "init_genome": str(args.init_genome) if args.init_genome else None,
        "elapsed_s": round(time.perf_counter() - started, 1),
        **ctx.baseline_timings,
    }
    if result.best_meta:
        summary.update({k: result.best_meta[k] for k in _COMPETITION_META_KEYS if k in result.best_meta})
    pass_text = "unverified" if stage1_pass is None else str(stage1_pass)
    ko_part = "" if saved_eval_knockout is None else f" eval_knockout={saved_eval_knockout:.3f}"
    random_text, blind_text = (
        "skipped" if food is None else f"{food:.3f}" for food in (ctx.random_food, ctx.blind_food)
    )
    line = (
        f"stage1_pass={pass_text} eval_plastic={saved_eval_plastic:.3f}{ko_part} "
        f"random={random_text} blind={blind_text} ratio_vs_random={summary['ratio_vs_random']}"
    )
    holdout_fields, holdout_suffix = _holdout_fields(result, getattr(ctx, "holdout_pairs", ()))
    summary.update(holdout_fields)
    for key in ("eval_alive_frac", "holdout_alive_frac"):
        if key in summary:
            line += f" {key}={summary[key]:.4f}"
    return summary, line + holdout_suffix
