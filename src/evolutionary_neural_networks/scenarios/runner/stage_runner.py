"""Run the common evolution lifecycle and keep each strict checkpoint improvement."""

from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol

import numpy as np
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.growing.config import config_for_genome
from evolutionary_neural_networks.brains.io import N_ACTIONS, BrainConfig
from evolutionary_neural_networks.brains.registry import make_brain, make_mutator
from evolutionary_neural_networks.scenarios.evolution.capacity import Capacity, checked_list_metrics
from evolutionary_neural_networks.scenarios.evolution.layer_cost import layer_cost, layer_counts
from evolutionary_neural_networks.scenarios.evolution.layer_trial import trial_score
from evolutionary_neural_networks.scenarios.evolution.population import (
    Evolution,
    Population,
    load_population,
    population_state,
)
from evolutionary_neural_networks.scenarios.evolution.selection import (
    DEFAULT_LCB_WEIGHT,
    DEFAULT_SELECTION,
    SELECTION_MODES,
    MemorySelection,
    make_selection,
)
from evolutionary_neural_networks.scenarios.stage_common import (
    capacity_metrics,
    init_population_from_genome,
    random_population,
)
from evolutionary_neural_networks.tensors import tree_map

__all__ = [
    "CheckpointOutcome",
    "StageResult",
    "StageSpec",
    "RunOptions",
    "ResultWriter",
    "checkpoint_brain",
    "initial_population",
    "stage_context",
    "run_stage",
    "run_stage_loop",
]


@dataclass(frozen=True)
class CheckpointOutcome:
    """One held-out evaluation of the generation's best genome.

    `row_updates` merge into the history row, `key` competes for the
    saved best checkpoint (strictly greater wins), `payload` is kept as
    the best/last eval state for the script's summary, and
    `checkpoint_meta` is stored beside `best_genome.npz` on a new best.
    `timings` merge into the row only on the generation that ran this
    evaluation, so a reused outcome does not repeat its run times.
    """

    row_updates: dict
    key: tuple
    payload: object
    checkpoint_meta: dict
    timings: dict = field(default_factory=dict)


@dataclass(frozen=True)
class StageResult:
    """Outcome of a stage loop: best-checkpoint and last-eval payloads."""

    best_payload: object
    last_payload: object
    best_gen: int | None
    last_best_single: object
    best_single: dict | None = None
    best_genomes: object = None
    best_idx: int | None = None
    best_meta: dict | None = None
    holdout_outcome: dict | None = None


@dataclass(frozen=True, kw_only=True)
class RunOptions:
    """Validated CLI values shared by the stage evaluators."""

    seed: int
    smoke: bool = False
    gens: int
    eval_every: int
    elites: int
    mut_std: float
    pop: int = 1
    agents_per_world: int = 1
    seeds: int = 1
    eval_seeds: int = 1
    steps: int = 1
    physics_ticks: int = 1
    fluid_flow: bool = False
    vision_rays: bool = False
    vision_range: int = 24
    retina_channels: int = 2
    evolve_retina: bool = False
    retina_init_channels: int = 2
    salience_far_heads: int = 0
    salience_near_heads: int = 0
    salience_far_rays: bool = True
    init_conns: int | None = None
    eat_cost: float | None = None
    initial_energy: float | None = None
    environment: str = "ecosystem"
    extra_food_density: float = 0.0
    plant_energy: float | None = None
    region_side: int = 16
    region_biomes: str = ""
    spawn: str = "spread"
    selection: str = DEFAULT_SELECTION
    lcb_weight: float = DEFAULT_LCB_WEIGHT
    holdout_seeds: int = 0
    # Finalist selection scores the best `finalists` genomes again on `finalist_seeds` new worlds. 0 turns it off.
    finalists: int = 0
    finalist_seeds: int = 0
    paired_gate: bool = False
    champ_se_gate: float = 2.5
    min_swap_worlds: int = 96
    checkpoint_metric: str = "food"
    run_knockout: bool = False
    holdout_every_eval: bool = False
    eval_mode: str = "clone"
    eval_groups: int | None = None
    skip_baselines: bool = False
    eval_grid: tuple[int, int, int] | None = None
    grid: tuple[int, int, int] = (16, 10, 16)
    survival_weight: float = 0.0
    food_weight: float = 1.0
    neuron_cost: float = 0.0
    mut_add_conn: float | None = None
    mut_del_conn: float | None = None
    mut_add_neuron: float | None = None
    mut_del_neuron: float | None = None
    init_genome: Path | None = None
    init_population: Path | None = None
    resume_population: Path | None = None
    food_metric: str | None = None
    mix_fresh_frac: float = 0.0
    mode: str = "listener"
    trials: int = 1
    choice_weight: float = 0.0
    val_seeds: int = 1
    pre_weight: float = 0.0
    curriculum: str = "classic"
    auto_grow: bool = True
    growth_patience: int = 10
    layer_window: int = 64
    mut_add_layers: float = 0.02
    mut_del_layers: float = 0.01
    layer_cost: float | None = None
    scale_connections: bool = False
    sparse_synapses: bool = False
    # None keeps the setting of the starting genome or population.
    architecture: str | None = None
    inherit_decay: bool | None = None
    input_rules: bool | None = None
    residual_layers: int | None = None
    direct_readout: bool = False
    camera: bool | None = None
    camera_grid: bool | None = None
    td_value: bool | None = None
    plastic_layers: bool | None = None
    mutation_effect: float = 0.0
    food_interval: int = 100
    color_periods: int = 8
    meal_rest: int = 0
    forage_weight: float = 0.25
    forage_steps: int = 1200
    bricks: int = 0
    inventory_size: int = 1
    ledge_height: int = 2
    breach_width: int = 1

    @cached_property
    def population(self) -> Population | None:
        path = self.init_population or self.resume_population
        return None if path is None else load_population(path, self)


class ResultWriter(Protocol):
    """Announce before setup, reserve once, persist improvements immediately, and summarize at completion."""

    def announce(self) -> None: ...
    def reserve(self) -> None: ...
    def append_row(self, row: dict) -> None: ...
    def save_checkpoint(self, genome: dict, config: BrainConfig, metadata: dict) -> None: ...
    def save_final(self, champion, genomes, config, metadata, state) -> None: ...
    def write_summary(self, summary: dict, config: BrainConfig) -> None: ...


@dataclass(frozen=True)
class StageSpec:
    """The functions of one stage, consumed by `run_stage` (ADR 0017).

    `name` is the id of the stage in `scenarios.stages`. Saved runs record it.
    `selection_modes` lists the modes the stage supports. The `memory` mode needs a
    `train_step` that returns rank scores (ADR 0026), so a stage must opt in to it.
    `evaluate_shared` also receives the candidate's population index before the placement shuffle.
    """

    name: str
    setup: Callable[[RunOptions], Any]
    train_step: Callable[[Any, int, Any], tuple[np.ndarray, dict]]
    evaluate_best: Callable[[Any, int, Any, Any], CheckpointOutcome]
    format_row: _FormatRow
    build_summary: Callable[[Any, StageResult, float], tuple[dict, str]]
    n_out: int = N_ACTIONS
    selection_modes: tuple[str, ...] = (DEFAULT_SELECTION,)
    finalize: Callable[[Any, StageResult, ResultWriter], StageResult] | None = None
    evaluate_shared: Callable[[Any, int, Any, Any, int], CheckpointOutcome] | None = None


class _TrainStep(Protocol):
    """Map one generation's genomes to `(fitness, history row metrics)`."""

    def __call__(self, gen: int, genomes, /) -> tuple[np.ndarray, dict]: ...


class _EvaluateBest(Protocol):
    """Score the generation's best genome on held-out eval seeds."""

    def __call__(self, gen: int, best_single, genomes, /) -> CheckpointOutcome: ...


class _FormatRow(Protocol):
    """Render one history row as the script's per-generation print line."""

    def __call__(self, row: dict) -> str: ...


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
        warm = init_population_from_genome(init_genome, pop - n_fresh, rng.key(seed + 777), mutate_fn, mut_std)
    if not n_fresh:
        return warm
    fresh = random_population(brain, n_fresh, seed + 4242)
    if warm is None:
        return fresh
    return tree_map(lambda w, f: torch.cat((w, f)), warm, fresh)


def stage_context(
    args, brain, brain_cfg, init_genome, mix_fresh_frac: float = 0.0, probe=None, bind_brain=None, **fields
) -> SimpleNamespace:
    """Return the context the stage hooks read: brain, mutator, starting population, and the stage's own `fields`.

    `bind_brain` sets up stage-specific rollouts initially and after each change in brain shape.
    `probe` holds the observations for `--mutation-effect` (see `mutation_probe.py`).
    """
    mutate = make_mutator(
        brain_cfg,
        scale_connections=getattr(args, "scale_connections", False),
        effect=getattr(args, "mutation_effect", 0.0),
        probe=probe,
    )
    population = getattr(args, "population", None)
    if population is None:
        genomes = initial_population(brain, init_genome, args.pop, args.seed, mutate, args.mut_std, mix_fresh_frac)
    else:
        genomes = population.genomes
    ctx = SimpleNamespace(
        args=args,
        brain_cfg=brain_cfg,
        brain=brain,
        mutate=mutate,
        genomes=genomes,
        h_max=brain_cfg.hidden_max,
        **fields,
    )

    def rebuild(updated):
        ctx.brain, ctx.brain_cfg, ctx.h_max = updated, updated.config, updated.h_max
        if bind_brain is not None:
            bind_brain(ctx)

    if getattr(brain_cfg, "architecture", None) == "growing" or getattr(args, "sparse_synapses", False):
        ctx.capacity = Capacity(args, brain_cfg, rebuild)
    if bind_brain is not None:
        bind_brain(ctx)
    return ctx


@contextmanager
def checkpoint_brain(ctx, result: StageResult):
    """Replay the winner at its saved width, depth and sparse capacity, then restore the final rollouts."""
    capacity = getattr(ctx, "capacity", None)
    if capacity is None or result.best_single is None:
        yield
        return
    last = ctx.brain
    config = config_for_genome(last.config, result.best_single)
    slots = (result.best_meta or {}).get("float_slots", 0)
    if (config, slots or config.synapse_slots) == (last.config, last.slots):
        yield
        return
    try:
        capacity.rebuild(make_brain(config, float_slots=slots))
        yield
    finally:
        capacity.rebuild(last)


def dead_outputs(genome, n_out: int) -> int:
    """Count output neurons that are masked off (`node_mask[-n_out:] <= 0.5`) in one genome."""
    # Only the growing brain has a mask.
    if "node_mask" not in genome:
        return 0
    return int((genome["node_mask"][-n_out:] <= 0.5).sum())


def _save_checkpoint(writer: ResultWriter, best_single, brain_cfg: BrainConfig, meta: dict, n_out: int) -> None:
    dead = dead_outputs(best_single, n_out)
    if dead:
        raise RuntimeError(f"best checkpoint has {dead} of {n_out} output neurons masked off; refusing to save it")
    writer.save_checkpoint(best_single, brain_cfg, meta)


class _CandidateEvaluation:
    """Reuse a candidate's outcome only on fixed worlds with fixed keys (ADR 0026)."""

    def __init__(
        self, evaluate_best: _EvaluateBest, evaluate_shared: Callable[[int, Any, Any, int], CheckpointOutcome] | None
    ):
        self._evaluate_best = evaluate_best
        self._evaluate_shared = evaluate_shared
        self._identity = None
        self._outcome: CheckpointOutcome | None = None
        self.fresh = False

    def __call__(self, gen: int, best_single, genomes, identity, shared_idx: int | None) -> CheckpointOutcome:
        # Shared placement depends on the generation even when every genome survives.
        if shared_idx is not None:
            self.fresh = True
            if self._evaluate_shared is not None:
                return self._evaluate_shared(gen, best_single, genomes, shared_idx)
            return self._evaluate_best(gen, best_single, genomes)
        outcome = self._outcome if identity is not None and identity == self._identity else None
        self.fresh = outcome is None
        if outcome is None:
            outcome = self._evaluate_best(gen, best_single, genomes)
        self._identity, self._outcome = identity, outcome
        return outcome


class _Checkpoints:
    """Keep the best checkpoint of a run: a strictly greater key replaces the saved genome."""

    def __init__(self, writer: ResultWriter, brain_cfg: BrainConfig, n_out: int):
        self._writer, self.brain_cfg, self._n_out = writer, brain_cfg, n_out
        self._best_key = None
        self.result = StageResult(best_payload=None, last_payload=None, best_gen=None, last_best_single=None)

    def offer(
        self, gen: int, best_single, outcome: CheckpointOutcome, *, genomes=None, best_idx: int | None = None
    ) -> None:
        """Record the evaluation of generation `gen`, and save `best_single` if its key is a new best."""
        result = replace(self.result, last_payload=outcome.payload, last_best_single=best_single)
        if self._best_key is None or outcome.key > self._best_key:
            self._best_key = outcome.key
            _save_checkpoint(self._writer, best_single, self.brain_cfg, outcome.checkpoint_meta, self._n_out)
            result = replace(
                result,
                best_payload=outcome.payload,
                best_gen=gen,
                best_single=tree_map(torch.clone, best_single),
                best_genomes=None if genomes is None else tree_map(torch.clone, genomes),
                best_idx=best_idx,
                best_meta=dict(outcome.checkpoint_meta),
            )
        self.result = result


def _observe_selection(args, selection, genomes, fitness, row):
    """Keep memory ranks raw and record the charge in the units each stage uses to select parents."""
    if isinstance(genomes, dict) and "node_mask" in genomes:
        counts = layer_counts(genomes, args.pop)
        cost = layer_cost(args, genomes, lifetime=args.curriculum in ("ecosystem", "lifetime"))
        row.update(
            layers_min=int(counts.min()),
            layers_mean=float(counts.mean()),
            layers_max=int(counts.max()),
            layer_cost_mean=float(cost.mean()),
        )
        if isinstance(selection, MemorySelection):
            return selection.observe(fitness, cost=cost)
    return selection.observe(fitness)


def _candidate_metrics(genome, n_out):
    """Report the selected genome's own depth, independent of unused storage in its batch."""
    row = {"dead_outputs": dead_outputs(genome, n_out)}
    if "node_mask" in genome:
        row["champion_layers"] = int(genome.get("layer_count", 0))
    return row


def run_stage_loop(
    *,
    args: RunOptions,
    brain_cfg: BrainConfig,
    mutate_fn,
    genomes,
    writer: ResultWriter,
    started: float,
    train_step: _TrainStep,
    evaluate_best: _EvaluateBest,
    format_row: _FormatRow,
    h_max: int,
    n_out: int = N_ACTIONS,
    capacity=None,
    score_trial: Callable | None = None,
    evaluate_shared: Callable[[int, Any, Any, int], CheckpointOutcome] | None = None,
) -> StageResult:
    """Score and evolve each generation, retaining the best and final candidates.

    A resumed segment starts after the saved generation. Selection chooses
    the candidate and unchanged candidates reuse their score on fixed validation worlds.
    """
    selection = make_selection(args.selection, args.elites, lcb_weight=args.lcb_weight)
    evolution = Evolution(args, mutate_fn, selection)
    writer.reserve()
    checkpoints = _Checkpoints(writer, brain_cfg, n_out)
    evaluate_candidate = _CandidateEvaluation(evaluate_best, evaluate_shared)
    start, genomes = evolution.start(genomes)
    for gen in range(start, args.gens):
        generation_start = time.perf_counter()
        trial_row = {}
        if capacity is not None:
            genomes, trial_row = evolution.layers.prepare(gen, genomes, capacity, score_trial)
            if brain_cfg != capacity.config:
                evaluate_candidate = _CandidateEvaluation(evaluate_best, evaluate_shared)
                brain_cfg = checkpoints.brain_cfg = capacity.config
                h_max = brain_cfg.hidden_max
        metrics = None
        if slots := getattr(brain_cfg, "synapse_slots", 0):
            metrics = checked_list_metrics(genomes, h_max, n_out, slots)
        fitness, train_row = train_step(gen, genomes)
        row = {"gen": gen, "elapsed_s": round(time.perf_counter() - started, 1), **train_row, **trial_row}
        row.update(metrics or capacity_metrics(genomes, h_max, n_out=n_out))
        fitness, selection_row = _observe_selection(args, selection, genomes, fitness, row)
        row.update(selection_row)
        if capacity is not None:
            capacity.observe(row)
            evolution.layers.observe(row, fitness, capacity)
        if gen % args.eval_every == 0 or gen == args.gens - 1:
            best_idx, candidate_row, identity = selection.candidate(fitness)
            best_single = tree_map(lambda x, i=best_idx: x[i], genomes)
            shared_idx = best_idx if args.eval_mode == "shared" else None
            outcome = evaluate_candidate(gen, best_single, genomes, identity, shared_idx)
            row.update(candidate_row)
            row.update(outcome.row_updates)
            if evaluate_candidate.fresh:
                row.update(outcome.timings)
            row.update(_candidate_metrics(best_single, n_out))
            checkpoints.offer(gen, best_single, outcome, genomes=genomes, best_idx=best_idx)
        if capacity is not None:
            row["generation_s"] = round(time.perf_counter() - generation_start, 3)
        print(format_row(row), flush=True)
        writer.append_row(row)
        if gen < args.gens - 1:
            genomes = evolution.advance(gen, genomes, fitness)
        else:
            if row["dead_outputs"]:
                raise RuntimeError("final checkpoint has masked output neurons")
            meta = {**outcome.checkpoint_meta, "gen": gen}
            state = population_state(gen, best_idx, fitness, selection)
            if capacity is not None:
                state.update(
                    capacity_streak=capacity.streak,
                    sparse_slots=capacity.slots,
                    depth_progress=evolution.layers.snapshot(),
                )
            writer.save_final(best_single, genomes, brain_cfg, meta, state)
    return checkpoints.result


def run_stage(spec: StageSpec, args: RunOptions, writer: ResultWriter) -> int:
    """Run a configured stage and send the final evaluation to the writer."""
    if args.selection not in spec.selection_modes:
        known = "this stage supports" if args.selection in SELECTION_MODES else "choices:"
        raise ValueError(f"unsupported selection mode {args.selection!r}; {known} {', '.join(spec.selection_modes)}")
    started = time.perf_counter()
    writer.announce()
    ctx = spec.setup(args)
    result = run_stage_loop(
        args=args,
        brain_cfg=ctx.brain_cfg,
        mutate_fn=ctx.mutate,
        genomes=ctx.genomes,
        writer=writer,
        started=started,
        train_step=lambda gen, g: spec.train_step(ctx, gen, g),
        evaluate_best=lambda gen, best, g: spec.evaluate_best(ctx, gen, best, g),
        evaluate_shared=partial(spec.evaluate_shared, ctx) if spec.evaluate_shared is not None else None,
        format_row=spec.format_row,
        h_max=ctx.h_max,
        n_out=spec.n_out,
        capacity=getattr(ctx, "capacity", None),
        score_trial=partial(trial_score, spec.train_step, ctx),
    )
    if spec.finalize is not None:
        result = spec.finalize(ctx, result, writer)
    summary, line = spec.build_summary(ctx, result, started)
    print(line, flush=True)
    writer.write_summary(summary, ctx.brain_cfg)
    return 0
