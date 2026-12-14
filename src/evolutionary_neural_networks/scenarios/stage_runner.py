"""Shared runner for the ADR 0013 stage evolution experiment scripts.

The six ``experiments/evolve/*.py`` scripts differ only in their
evaluator, train/eval schedules, checkpoint key, and summary fields.
This module owns the pieces they all share: the common CLI flags, the
fresh/warm/mixed population init, and the generation loop with
best-checkpoint retention, history rows, and the summary JSON writer.
Each script plugs in its own train and eval callbacks; seeds, RNG draw
order, and checkpoint rules stay exactly as each script had them.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.genome_io import load_genome, save_genome
from evolutionary_neural_networks.brains.io import N_ACTIONS
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.scenarios.evolve import evolve_population
from evolutionary_neural_networks.scenarios.run_manifest import capture_run_environment, complete_run_manifest
from evolutionary_neural_networks.scenarios.stage_common import (
    capacity_metrics,
    init_population_from_genome,
    random_population,
)

__all__ = [
    "CheckpointOutcome",
    "StageResult",
    "StageSpec",
    "add_common_stage_args",
    "arm_summary_fields",
    "compile_stage_catalog",
    "initial_population",
    "load_init_genome",
    "make_evolve_step",
    "resolve_out_dir",
    "run_stage",
    "run_stage_loop",
    "write_summary",
]


@dataclass(frozen=True)
class CheckpointOutcome:
    """One held-out evaluation of the generation's best genome.

    `row_updates` merge into the history row, `key` competes for the
    saved best checkpoint (strictly greater wins), `payload` is kept as
    the best/last eval state for the script's summary, and
    `checkpoint_meta` is stored beside `best_genome.npz` on a new best.
    """

    row_updates: dict
    key: tuple
    payload: object
    checkpoint_meta: dict


@dataclass(frozen=True)
class StageResult:
    """Outcome of a stage loop: best-checkpoint and last-eval payloads."""

    best_payload: object
    last_payload: object
    best_gen: int | None
    last_best_single: object


@dataclass(frozen=True)
class StageSpec:
    """Immutable stage definition consumed by `run_stage` (ADR 0017)."""

    parse_args: Callable[[list[str] | None], argparse.Namespace]
    setup: Callable[[argparse.Namespace], Any]
    train_step: Callable[[Any, int, Any], tuple[np.ndarray, dict]]
    evaluate_best: Callable[[Any, int, Any, Any], CheckpointOutcome]
    format_row: _FormatRow
    build_summary: Callable[[Any, StageResult, float], tuple[dict, str]]
    n_out: int = N_ACTIONS


class _TrainStep(Protocol):
    """Map one generation's genomes to `(fitness, history row metrics)`."""

    def __call__(self, gen: int, genomes) -> tuple[np.ndarray, dict]: ...


class _EvaluateBest(Protocol):
    """Score the generation's best genome on held-out eval seeds."""

    def __call__(self, gen: int, best_single, genomes) -> CheckpointOutcome: ...


class _FormatRow(Protocol):
    """Render one history row as the script's per-generation print line."""

    def __call__(self, row: dict) -> str: ...


def add_common_stage_args(
    parser: argparse.ArgumentParser,
    *,
    pop: int = 64,
    agents_per_world: int | None = 1,
    elites: int = 8,
    mut_std: float = 0.05,
    seeds: int = 4,
    eval_seeds: int = 8,
    eval_every: int = 10,
    steps: int = 400,
    steps_help: str | None = None,
    physics_ticks: int = 4,
    survival_weight: float | None = 0.005,
    survival_position: str = "pre_physics",
    grid: list[int] | None = None,
    gens: int = 200,
    seed: int = 0,
    init_genome: bool = True,
    out_dir: Path | None = Path("runs/stage"),
    smoke_help: str = "tiny CPU check in under 60 seconds",
    before_pop: tuple = (),
    before_eval_seeds: tuple = (),
    after_steps: tuple = (),
    after_physics: tuple = (),
) -> argparse.ArgumentParser:
    """Add the stage scripts' shared flags to `parser` in help order.

    Each script passes its differing defaults explicitly and shares the
    rest, so every CLI default stays byte-identical. The `before_*`/`after_*` hooks add a script's
    own flags (for example `--mode` or `--inventory-size`) at the exact
    position that script has always shown them in `--help`.
    """
    grid_default = [16, 10, 16] if grid is None else grid
    for add in before_pop:
        add(parser)
    parser.add_argument("--pop", type=int, default=pop)
    if agents_per_world is not None:
        parser.add_argument("--agents-per-world", type=int, default=agents_per_world)
    parser.add_argument("--elites", type=int, default=elites)
    parser.add_argument("--mut-std", type=float, default=mut_std)
    parser.add_argument("--seeds", type=int, default=seeds)
    for add in before_eval_seeds:
        add(parser)
    parser.add_argument("--eval-seeds", type=int, default=eval_seeds)
    parser.add_argument("--eval-every", type=int, default=eval_every)
    parser.add_argument("--steps", type=int, default=steps, help=steps_help)
    for add in after_steps:
        add(parser)
    if survival_weight is not None and survival_position == "pre_physics":
        parser.add_argument("--survival-weight", type=float, default=survival_weight)
    parser.add_argument("--physics-ticks", type=int, default=physics_ticks)
    for add in after_physics:
        add(parser)
    _add_tail_args(
        parser, grid_default, gens, seed, survival_weight, survival_position, init_genome, out_dir, smoke_help
    )
    return parser


def _add_tail_args(
    parser, grid_default, gens, seed, survival_weight, survival_position, init_genome, out_dir, smoke_help
):
    """Add the trailing stage flags (grid through smoke) to `parser`."""
    parser.add_argument("--grid", nargs=3, type=int, default=grid_default, metavar=("X", "Y", "Z"))
    parser.add_argument("--gens", type=int, default=gens)
    parser.add_argument("--seed", type=int, default=seed)
    if survival_weight is not None and survival_position == "after_seed":
        parser.add_argument("--survival-weight", type=float, default=survival_weight)
    if init_genome:
        parser.add_argument("--init-genome", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=out_dir)
    parser.add_argument("--no-write", action="store_true")
    parser.add_argument("--smoke", action="store_true", help=smoke_help)


def arm_summary_fields(prefix: str, ev: dict, no_place: dict, ko: dict, flag_fields) -> dict:
    """Return one checkpoint arm's fields under `prefix_`.

    `flag_fields` pairs each suffix with its evaluator key, in order,
    between the food/alive fields and the no-place/knockout ones. An
    empty `prefix` yields plain `eval_*` keys for history rows.
    """
    lead = f"{prefix}_" if prefix else ""
    fields = {f"{lead}eval_food_plastic": ev["food"], f"{lead}eval_alive_plastic": ev["alive_steps"]}
    for suffix, key in flag_fields:
        fields[f"{lead}eval_{suffix}"] = ev[key]
    fields.update(
        {
            f"{lead}eval_food_no_place": no_place["food"],
            f"{lead}eval_alive_no_place": no_place["alive_steps"],
            f"{lead}eval_no_place_verified_frac": no_place["building_verified"],
            f"{lead}eval_food_knockout": ko["food"],
            f"{lead}eval_knockout_verified_frac": ko["building_verified"],
        }
    )
    return fields


def load_init_genome(path: Path | None, brain_cfg: dict) -> tuple[dict | None, dict]:
    """Load an optional `--init-genome` and merge its saved brain config."""
    if path is None:
        return None, brain_cfg
    genome, loaded_cfg, _meta = load_genome(path)
    return genome, {**brain_cfg, **(loaded_cfg or {})}


def initial_population(brain, init_genome, pop: int, seed: int, mutate_fn, mut_std: float, mix_fresh_frac: float = 0.0):
    """Build the starting population: fresh, warm-started, or a warm/fresh mix.

    A warm start keeps the loaded genome in slot 0 with mutated children
    (key `seed + 777`); mixed runs append `int(pop * mix_fresh_frac)`
    fresh genomes drawn from `seed + 4242` after the warm block.
    """
    pop = int(pop)
    if init_genome is None:
        return random_population(brain, pop, seed)
    n_fresh = int(pop * float(mix_fresh_frac))
    warm = None
    if n_fresh < pop:
        warm = init_population_from_genome(
            init_genome, pop - n_fresh, jax.random.PRNGKey(seed + 777), mutate_fn, mut_std
        )
    if not n_fresh:
        return warm
    fresh = random_population(brain, n_fresh, seed + 4242)
    if warm is None:
        return fresh
    return jax.tree.map(lambda w, f: jnp.concatenate([w, f], axis=0), warm, fresh)


def make_evolve_step(elites: int, mut_std: float, mutate_fn):
    """Return the jitted one-generation evolve step every stage script uses."""

    @jax.jit
    def evolve_step(genomes_, fitness_, key_):
        return evolve_population(genomes_, fitness_, key_, elites, mut_std, mutate_fn=mutate_fn)

    return evolve_step


def resolve_out_dir(args: argparse.Namespace) -> Path | None:
    """Return the created output directory, or `None` under `--no-write`."""
    if args.no_write:
        return None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _reserve_history(out_dir: Path) -> Path:
    """Claim a fresh run before any checkpoint can replace existing results."""
    history = out_dir / "history.jsonl"
    for path in (history, out_dir / "best_genome.npz", out_dir / "summary.json"):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Run file already exists: {path}. Choose a different --out-dir.")
    # Two concurrent runs can both pass the checks. Only one can create history.
    history.touch(exist_ok=False)
    return history


def write_summary(out_dir: Path | None, summary: dict) -> None:
    """Write `summary.json` into `out_dir` unless writing is disabled."""
    if out_dir is not None:
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def dead_outputs(genome, n_out: int) -> int:
    """Count output neurons that are masked off (`node_mask[-n_out:] <= 0.5`) in one genome."""
    return int(np.sum(np.asarray(genome["node_mask"])[-n_out:] <= 0.5))


def _save_checkpoint(out_dir: Path | None, best_single, brain_cfg: dict, meta: dict, n_out: int) -> None:
    dead = dead_outputs(best_single, n_out)
    if dead:
        raise RuntimeError(f"best checkpoint has {dead} of {n_out} output neurons masked off; refusing to save it")
    if out_dir is not None:
        save_genome(out_dir / "best_genome.npz", best_single, brain_cfg, meta)


def run_stage_loop(
    *,
    args: argparse.Namespace,
    brain_cfg: dict,
    mutate_fn,
    genomes,
    out_dir: Path | None,
    started: float,
    train_step: _TrainStep,
    evaluate_best: _EvaluateBest,
    format_row: _FormatRow,
    h_max: int,
    n_out: int = N_ACTIONS,
) -> StageResult:
    """Run the generation loop with best-checkpoint retention.

    Each generation calls `train_step(gen, genomes)` for fitness and row
    metrics, appends one history row (with capacity metrics), prints
    `format_row(row)`, and evolves the population (key
    `seed + 555_000 + gen`). On eval generations `evaluate_best` scores
    the generation's best genome; a strictly greater checkpoint key
    replaces the saved best, exactly as the stage scripts always have.
    """
    evolve_step = make_evolve_step(args.elites, args.mut_std, mutate_fn)
    history_path = _reserve_history(out_dir) if out_dir is not None else None
    best_key = None
    best_gen = None
    best_payload = None
    last_payload = None
    last_best_single = None
    for gen in range(args.gens):
        fitness, train_row = train_step(gen, genomes)
        row = {"gen": gen, "elapsed_s": round(time.perf_counter() - started, 1), **train_row}
        row.update(capacity_metrics(genomes, h_max, n_out=n_out))
        if gen % args.eval_every == 0 or gen == args.gens - 1:
            best_idx = int(np.argmax(fitness))
            best_single = jax.tree.map(lambda x, i=best_idx: x[i], genomes)
            last_best_single = best_single
            outcome = evaluate_best(gen, best_single, genomes)
            row.update(outcome.row_updates)
            row["dead_outputs"] = dead_outputs(best_single, n_out)
            last_payload = outcome.payload
            if best_key is None or outcome.key > best_key:
                best_key = outcome.key
                best_gen = gen
                best_payload = outcome.payload
                _save_checkpoint(out_dir, best_single, brain_cfg, outcome.checkpoint_meta, n_out)
        print(format_row(row), flush=True)
        if history_path is not None:
            with history_path.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
        if gen < args.gens - 1:
            genomes = evolve_step(
                genomes, jnp.asarray(fitness, jnp.float32), jax.random.PRNGKey(args.seed + 555_000 + gen)
            )
    return StageResult(
        best_payload=best_payload, last_payload=last_payload, best_gen=best_gen, last_best_single=last_best_single
    )


def compile_stage_catalog() -> Chemistry:
    """Compile the canonical shipped matter catalog for stage evolution runs."""
    return compile_catalog()


def run_stage(spec: StageSpec, argv: list[str] | None = None) -> int:
    """Parse arguments, run one stage's evolution loop, and write its manifest summary."""
    args = spec.parse_args(argv)
    started = time.perf_counter()
    environment = capture_run_environment(argv)
    ctx = spec.setup(args)
    result = run_stage_loop(
        args=args,
        brain_cfg=ctx.brain_cfg,
        mutate_fn=ctx.mutate,
        genomes=ctx.genomes,
        out_dir=ctx.out_dir,
        started=started,
        train_step=lambda gen, g: spec.train_step(ctx, gen, g),
        evaluate_best=lambda gen, best, g: spec.evaluate_best(ctx, gen, best, g),
        format_row=spec.format_row,
        h_max=ctx.h_max,
        n_out=spec.n_out,
    )
    summary, line = spec.build_summary(ctx, result, started)
    print(line, flush=True)
    summary["manifest"] = complete_run_manifest(environment, args, ctx.brain_cfg)
    write_summary(ctx.out_dir, summary)
    return 0
