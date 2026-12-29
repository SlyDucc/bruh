"""Evaluate Stage 1 foraging runs with optional learning-off, end-of-run holdout, and shared-world competition."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from functools import partial

import numpy as np
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.brains.registry import learning_off, make_brain, network_size
from evolutionary_neural_networks.scenarios.environments import (
    SPAWN_LAYOUTS,
    EnvironmentMix,
    cluster_spawns,
    safe_spawn_cells,
    spread_spawns,
)
from evolutionary_neural_networks.scenarios.evaluation.competitive import (
    evaluate_shared_population,
    find_candidate_index,
    shared_world_config,
)
from evolutionary_neural_networks.scenarios.evaluation.foraging_race import (
    apply_mutation_overrides,
    run_stage1_paired,
    run_stage1_race,
    stage1_score_matrix,
    survival_stats,
)
from evolutionary_neural_networks.scenarios.evaluation.foraging_summary import build_summary, judge_pass
from evolutionary_neural_networks.scenarios.evolution.layer_cost import layer_cost
from evolutionary_neural_networks.scenarios.evolution.mutation_probe import record_probe
from evolutionary_neural_networks.scenarios.evolution.paired_race import PairedRace
from evolutionary_neural_networks.scenarios.evolution.placement import population_order, restore_order, slot_order
from evolutionary_neural_networks.scenarios.evolution.population import stage_start
from evolutionary_neural_networks.scenarios.evolution.selection import foraging_rank_inputs, rank_scores
from evolutionary_neural_networks.scenarios.runner.chunked_rollout import ChunkedRollout
from evolutionary_neural_networks.scenarios.runner.stage_runner import (
    CheckpointOutcome,
    RunOptions,
    checkpoint_brain,
    stage_context,
)
from evolutionary_neural_networks.scenarios.scripted import BlindForager, RandomAgent, ReactiveForager
from evolutionary_neural_networks.scenarios.stage_common import (
    build_batched_states,
    eval_keys,
    grouped,
    repeat_seeds,
    run_chunked,
    single_grouped,
    train_keys,
    train_world_seeds,
    train_worlds,
    with_plant_energy,
    world_config,
)
from evolutionary_neural_networks.scenarios.world import WorldConfig
from evolutionary_neural_networks.tensors import as_numpy, tree_leaves, tree_map, tree_stack

EVAL_SEED_BASE = 10_000
TRAIN_SEED_MOD = 10_000
# Holdout worlds start at the worlds of the 2026-12-16 shared holdout report. Train and eval seeds stay below them.
HOLDOUT_SEED_BASE = 31_000
MAX_WORLDS = 64


def _seed_slices(seeds: int, worlds_per_seed: int, capacity: int):
    """Keep each seed's group count intact because it determines the random key split."""
    batch = max(1, capacity // worlds_per_seed)
    for start in range(0, seeds, batch):
        yield slice(start, start + batch)


def checkpoint_key(eval_food_plastic: float) -> tuple[float]:
    """Selection key for the saved best checkpoint; higher wins, ties keep the earlier checkpoint."""
    return (float(eval_food_plastic),)


def spawn_pos(cells, chem, count: int, layout: str = "spread", seed: int = 0) -> np.ndarray:
    """Return `count` safe spawn cells: spread evenly, or clustered around an anchor drawn from `seed`."""
    if layout not in SPAWN_LAYOUTS:
        raise ValueError(f"unknown spawn layout {layout!r}; choices: {', '.join(SPAWN_LAYOUTS)}")
    spots = safe_spawn_cells(cells, chem, count)
    if layout == "cluster":
        return cluster_spawns(spots, count, seed)
    return spread_spawns(spots, count)


def _prefetch_enabled() -> bool:
    return torch.get_default_device().type == "cuda"


class ForagingEvaluator:
    """Runs grouped genomes over seeded worlds of an environment mix and reduces episode metrics.

    `worlds` picks the environment of each world seed, and `spawn` is a layout from `SPAWN_LAYOUTS` (ADR 0024).
    """

    def __init__(
        self, chem, world_cfg: WorldConfig, steps: int, worlds: EnvironmentMix | None = None, spawn: str = "spread"
    ):
        self._chem = chem
        self._cfg = world_cfg
        self._steps = int(steps)
        self._worlds = EnvironmentMix() if worlds is None else worlds
        self._spawn = spawn
        self._rollout = ChunkedRollout(chem, world_cfg, steps)
        self._prepared = None

    def take_stats(self) -> dict:
        """Return the rollout step counts since the last call, then reset them."""
        return self._rollout.take_stats()

    def _terrain(self, seeds):
        """Choose spawn sites on the host before transferring the complete batch to the policy device."""
        host = self._chem.cpu()
        cells_list, spawns = [], []
        for seed in seeds:
            cells = self._worlds.build(self._cfg.grid, host, seed)
            cells_list.append(cells)
            spawns.append(spawn_pos(cells, host, int(self._cfg.max_agents), self._spawn, seed))
        batch = tree_stack(cells_list)
        if host is not self._chem:
            batch = tree_map(lambda tensor: tensor.to(self._chem.state.device), batch)
        return batch, spawns

    @contextmanager
    def _prefetch(self, seeds):
        """Overlap one future seed batch with training and join the worker even on a failed rollout."""
        # Validation can run between generations. Keep the pending training batch in that case.
        if not seeds or self._prepared is not None:
            yield
            return
        device = torch.get_default_device()

        def prepare():
            # PyTorch's default device is thread-local.
            with torch.device(device):
                return self._terrain(seeds)

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(prepare)
            yield
            self._prepared = (seeds, future)

    def _seed_worlds(self, seed_keys, brain, groups: int, slot_orders=None):
        """Apply this generation's spawn order and keys even when terrain came from the previous step."""
        seeds = tuple(int(seed) for seed, _ in seed_keys)
        if self._prepared is not None and seeds == self._prepared[0]:
            _, future = self._prepared
            self._prepared = None
            cells_batch, spawns = future.result()
        else:
            cells_batch, spawns = self._terrain(seeds)
        if slot_orders is not None:
            spawns = [spawn[order] for spawn, order in zip(spawns, slot_orders, strict=True)]
        spawn_batch = torch.as_tensor(np.stack(spawns), dtype=torch.int32)
        keys = torch.stack([key for _, key in seed_keys])
        return build_batched_states(self._cfg, self._chem, brain, cells_batch, spawn_batch, keys, groups)

    def _batch_capacity(self, brain):
        """Keep the feature count near that of the 128-wide, four-agent rollout (issue 278)."""
        width = getattr(getattr(brain, "config", None), "projection_width", 0)
        features = self._cfg.max_agents * width
        baseline = 4 * 128
        return max(1, MAX_WORLDS * baseline // max(baseline, features))

    def world_batches(self, brain, groups, seed_keys):
        """Share Stage 1 terrain, spawn keys and batch sizes with tasks that change the rules during a life."""
        capacity = self._batch_capacity(brain)
        for part in _seed_slices(len(seed_keys), groups, capacity):
            pairs = seed_keys[part]
            yield self._seed_worlds(pairs, brain, groups), [seed for seed, _ in pairs], capacity

    def _food_alive(self, brain, states, genomes):
        """Split even a single oversized seed after its positions and keys are fixed."""

        def rollout(states, genomes):
            return self._rollout.food_alive(brain, states, genomes)

        capacity = self._batch_capacity(brain)
        if tree_leaves(states)[0].shape[0] <= capacity:
            return rollout(states, genomes)
        return run_chunked(rollout, (states, genomes), capacity)

    def episode(
        self, brain, grouped_genomes, seed_keys: list[tuple[int, torch.Tensor]], slot_orders=None, *, next_seeds=()
    ):
        """Return `(food, alive_steps)` arrays of shape `(seeds, groups, agents)`.

        `slot_orders` holds one permutation for each seed: agent slot `k` starts at spawn cell `order[k]`.
        On GPU, prepare the following batch during each rollout, continuing into `next_seeds` when given.
        """
        groups = int(tree_leaves(grouped_genomes)[0].shape[0])
        seeds = len(seed_keys)
        foods, alives = [], []
        for part in _seed_slices(seeds, groups, self._batch_capacity(brain)):
            orders = None if slot_orders is None else slot_orders[part]
            upcoming = ()
            if _prefetch_enabled():
                width = part.stop - part.start
                following = seed_keys[part.stop : part.stop + width]
                upcoming = tuple(seed for seed, _ in following) if following else tuple(next_seeds[:width])
            food, alive = self._episode_batch(brain, grouped_genomes, groups, seed_keys[part], orders, upcoming)
            foods.append(food)
            alives.append(alive)
        shape = (seeds, groups, int(self._cfg.max_agents))
        return np.concatenate(foods).reshape(shape), np.concatenate(alives).reshape(shape)

    def _episode_batch(self, brain, grouped_genomes, groups, seed_keys, slot_orders, upcoming):
        """Return flat per-world (food, alive steps) arrays for one seed batch.

        Only unreplicated terrain and spawn positions can carry over to the next batch.
        """
        states = self._seed_worlds(seed_keys, brain, groups, slot_orders)
        with self._prefetch(upcoming):
            return self._food_alive(brain, states, repeat_seeds(grouped_genomes, len(seed_keys)))

    def episode_pair_mean(self, brain, grouped_a, grouped_b, seed_keys) -> tuple[float, float]:
        """Return mean per-agent food for each genome set, evaluated one seed batch at a time."""
        groups = int(tree_leaves(grouped_a)[0].shape[0])
        plastic, knockout = [], []
        for part in _seed_slices(len(seed_keys), 2 * groups, self._batch_capacity(brain)):
            a, _a_alive, b = self._paired_food_alive(brain, grouped_a, grouped_b, groups, seed_keys[part])
            plastic.append(a)
            knockout.append(b)
        return float(np.concatenate(plastic).mean()), float(np.concatenate(knockout).mean())

    def episode_pair_food_alive(self, brain, grouped_a, grouped_b, seed_keys) -> tuple[float, float, np.ndarray]:
        """Return `(mean_food_a, mean_food_b, alive_a)` evaluated one seed batch at a time."""
        groups = int(tree_leaves(grouped_a)[0].shape[0])
        plastic, knockout, alives = [], [], []
        for part in _seed_slices(len(seed_keys), 2 * groups, self._batch_capacity(brain)):
            a, a_alive, b = self._paired_food_alive(brain, grouped_a, grouped_b, groups, seed_keys[part])
            plastic.append(a)
            knockout.append(b)
            alives.append(a_alive)
        shape = (len(seed_keys), groups, int(self._cfg.max_agents))
        return (
            float(np.concatenate(plastic).mean()),
            float(np.concatenate(knockout).mean()),
            np.concatenate(alives).reshape(shape),
        )

    def _paired_food_alive(self, brain, grouped_a, grouped_b, groups, seed_keys):
        """Return both conditions' food arrays and condition A's alive steps for one seed batch."""
        seeds = len(seed_keys)
        states = self._seed_worlds(seed_keys, brain, groups)
        both_states = tree_map(lambda x: torch.cat((x, x)), states)

        genomes = tree_map(
            lambda a, b: torch.cat((a, b)), repeat_seeds(grouped_a, seeds), repeat_seeds(grouped_b, seeds)
        )
        food, alive = self._food_alive(brain, both_states, genomes)
        half = seeds * groups
        return food[:half], alive[:half], food[half:]


def holdout_pairs(count: int) -> list[tuple[int, torch.Tensor]]:
    """Return the `(world seed, key)` pairs of the first `count` holdout worlds (ADR 0026 rule 4).

    The seeds and the keys do not depend on the run seed, so all runs report on the same worlds.
    Selection must not read a score from these worlds.
    """
    keys = list(rng.split(rng.key(HOLDOUT_SEED_BASE), int(count)))
    return list(zip([HOLDOUT_SEED_BASE + i for i in range(int(count))], keys, strict=True))


def _eval_mean_food(evaluator: ForagingEvaluator, brain, grouped_genomes, seed_keys) -> float:
    food, _alive = evaluator.episode(brain, grouped_genomes, seed_keys)
    return float(food.mean())


def _timed(evaluator: ForagingEvaluator, phase: str, run):
    """Return `run()` and the phase timings: wall time and the fraction of steps run.

    The fraction is below 1 when rollouts stopped early because every body of a batch was dead.
    """
    evaluator.take_stats()
    started = time.perf_counter()
    result = run()
    stats = evaluator.take_stats()
    planned = stats["steps_planned"]
    return result, {
        f"{phase}_s": round(time.perf_counter() - started, 2),
        f"{phase}_steps_frac": round(stats["steps_run"] / planned, 4) if planned else 1.0,
    }


def _baselines(evaluator: ForagingEvaluator, agents_per_world: int, groups: int, eval_pairs):
    """Run the random, blind and reactive controls before starting evolution.

    The blind control uses `groups` copies of each world, like the evolved genome: one copy is too noisy for a pass bar.
    """
    random_grouped = torch.zeros((1, agents_per_world), dtype=torch.float32)
    random_food = _eval_mean_food(evaluator, RandomAgent(), random_grouped, eval_pairs)
    blind_grouped = torch.zeros((groups, agents_per_world), dtype=torch.float32)
    blind_food = _eval_mean_food(evaluator, BlindForager(), blind_grouped, eval_pairs)
    cfg = getattr(evaluator, "_cfg", None)
    reactive = ReactiveForager(vision_rays=bool(getattr(getattr(cfg, "body", None), "vision_rays", False)))
    params = single_grouped(reactive.default_params(), agents_per_world, 1)
    reactive_food = _eval_mean_food(evaluator, reactive, params, eval_pairs)
    return random_food, "scenarios.scripted.RandomAgent", blind_food, reactive_food


def setup(args: RunOptions, chem):
    """Build the Stage 1 brain, evaluator, baselines, and starting population."""
    chem = with_plant_energy(chem, args.plant_energy)
    default_brain_cfg = matter_brain_config(
        retina_out_channels=args.retina_channels,
        retina_evolve=args.evolve_retina,
        retina_init_channels=args.retina_init_channels,
        salience_far_heads=args.salience_far_heads,
        salience_near_heads=args.salience_near_heads,
        salience_far_rays=args.salience_far_rays,
        init_conns=args.init_conns if args.init_conns is not None else 16,
    )
    init_genome, brain_cfg = stage_start(args, default_brain_cfg)
    brain_cfg = apply_mutation_overrides(brain_cfg, args)
    brain = make_brain(brain_cfg)
    world_cfg = world_config(args)
    worlds = EnvironmentMix.from_options(
        args.environment, args.region_side, args.region_biomes, extra_food_density=args.extra_food_density
    )
    evaluator = ForagingEvaluator(chem, world_cfg, args.steps, worlds, args.spawn)
    controls, shared_evaluator = evaluator, None
    if args.eval_mode == "shared":
        shared_cfg = shared_world_config(world_cfg, args.pop, args.eval_grid)
        shared_evaluator = ForagingEvaluator(chem, shared_cfg, args.steps, worlds, args.spawn)
        if not args.skip_baselines and shared_cfg.grid != world_cfg.grid:
            # ADR 0034 keeps normal group sizes for controls even on the shared evaluation grid.
            control_cfg = replace(world_cfg, grid=shared_cfg.grid)
            controls = ForagingEvaluator(chem, control_cfg, args.steps, worlds, args.spawn)
    groups = args.pop // args.agents_per_world
    keys = eval_keys(args.seed, args.eval_seeds)
    eval_pairs = list(zip([EVAL_SEED_BASE + i for i in range(args.eval_seeds)], keys, strict=True))
    baselines, baseline_timings = (None, "skipped", None, None), {}
    if not args.skip_baselines:
        copies = groups if shared_evaluator is not None else args.eval_groups or groups
        baselines, baseline_timings = _timed(
            controls, "baseline", lambda: _baselines(controls, args.agents_per_world, copies, eval_pairs)
        )
    random_food, random_name, blind_food, reactive_food = baselines
    return stage_context(
        args,
        brain,
        brain_cfg,
        init_genome,
        probe=record_probe(chem, world_cfg.body) if args.mutation_effect else None,
        evaluator=evaluator,
        shared_evaluator=shared_evaluator,
        groups=groups,
        eval_pairs=eval_pairs,
        holdout_pairs=holdout_pairs(args.holdout_seeds),
        random_food=random_food,
        random_name=random_name,
        blind_food=blind_food,
        reactive_food=reactive_food,
        baseline_timings=baseline_timings,
        paired_race=(
            PairedRace(args.elites, args.min_swap_worlds, args.champ_se_gate)
            if (args.finalists > 0 and args.finalist_seeds > 0) or getattr(args, "paired_gate", False)
            else None
        ),
    )


def _placed_episode(ctx, gen: int, genomes, train_pairs, **options):
    """Run a generation with ADR 0026 random placement; return `(food, alive)` in population order.

    The population order of the generation decides the world groups, and each world seed
    draws its own spawn slot order, so no genome keeps a spawn cell or a set of neighbors.
    """
    args = ctx.args
    order = population_order(args.seed, gen, args.pop)
    slots = [slot_order(args.seed, gen, seed, args.agents_per_world) for seed, _key in train_pairs]
    placed = tree_map(lambda x: x[order], genomes)
    food, alive = ctx.evaluator.episode(
        ctx.brain, grouped(placed, ctx.groups, args.agents_per_world), train_pairs, slot_orders=slots, **options
    )
    shape = food.shape
    return tuple(restore_order(x.reshape(shape[0], -1), order).reshape(shape) for x in (food, alive))


def _train_step_race(ctx, gen: int, genomes):
    """Run paired-SE gated Stage 1: single rollout (`--paired-gate`) or two-stage finalist racing."""
    args = ctx.args
    two_stage = getattr(args, "finalist_seeds", 0) > 0 and not getattr(args, "paired_gate", False)
    if two_stage:
        pairs = train_worlds(args.seed, gen, args.seeds, args.finalist_seeds, TRAIN_SEED_MOD)
        screen_pairs, fin_pairs = pairs[: args.seeds], pairs[args.seeds :]
        options = {}
    else:
        seeds = train_world_seeds(args.seed, gen, args.seeds, TRAIN_SEED_MOD)
        screen_pairs = list(zip(seeds, train_keys(args.seed, gen, args.seeds), strict=True))
        fin_pairs = []
        options = (
            {"next_seeds": train_world_seeds(args.seed, gen + 1, args.seeds, TRAIN_SEED_MOD)}
            if _prefetch_enabled() and gen + 1 < args.gens
            else {}
        )

    def run_step():
        food, alive = _placed_episode(ctx, gen, genomes, screen_pairs, **options)
        if two_stage:
            fitness, race_row = run_stage1_race(ctx, gen, genomes, fin_pairs, food, alive)
        else:
            fitness, race_row = run_stage1_paired(ctx, genomes, food, alive)
        return food, alive, fitness, race_row

    (food, alive, fitness, race_row), timings = _timed(ctx.evaluator, "train", run_step)
    row = {
        "food_mean": float(food.mean()),
        "food_best": float(food.mean(axis=0).max()),
        "alive_frac": float((alive.mean(axis=0) / args.steps).mean()),
        **race_row,
        **timings,
    }
    return fitness, row


def _non_race_fitness(ctx, args, genomes, food, alive):
    """Return food means, per-seed memory rank inputs, and unranked fitness in population order."""
    food_per = food.mean(axis=0, dtype=np.float64).reshape(-1)
    food_weight = getattr(args, "food_weight", 1.0)
    memory = getattr(args, "selection", None) == "memory"
    if memory and food_weight == 0.0:
        scores = stage1_score_matrix(food, alive, None, args)
        return food_per, scores, scores.mean(axis=0)

    cost = 0.0 if memory else layer_cost(args, genomes)
    if food_weight == 1.0 and getattr(args, "neuron_cost", 0.0) == 0.0:
        alive_per = alive.mean(axis=0, dtype=np.float64).reshape(-1)
        fitness = food_per + args.survival_weight * alive_per
    else:
        _conns, hidden = network_size(genomes, n_out=ctx.brain_cfg.n_outputs)
        fitness = stage1_score_matrix(food, alive, as_numpy(hidden, dtype=np.float64), args).mean(axis=0)
    inputs = foraging_rank_inputs(food, alive, args.survival_weight).reshape(food.shape[0], -1) if memory else None
    # Rank checkpoint candidates at the same precision as the saved population and the elite sort.
    return food_per, inputs, (fitness - cost).astype(np.float32)


def train_step(ctx, gen: int, genomes):
    """Run one Stage 1 generation; return `(fitness, history row metrics)`.

    In the `memory` selection mode (ADR 0026) placement is random and the fitness is the
    rank score of each genome across the train seeds. The row keeps the food energy gain and unranked fitness.
    """
    args = ctx.args
    if getattr(ctx, "paired_race", None) is not None:
        return _train_step_race(ctx, gen, genomes)
    memory_mode = args.selection == "memory"
    train_seeds = train_world_seeds(args.seed, gen, args.seeds, TRAIN_SEED_MOD)
    train_pairs = list(zip(train_seeds, train_keys(args.seed, gen, args.seeds), strict=True))
    options = {}
    if _prefetch_enabled() and gen + 1 < args.gens:
        options["next_seeds"] = train_world_seeds(args.seed, gen + 1, args.seeds, TRAIN_SEED_MOD)
    if memory_mode:
        (food, alive), timings = _timed(
            ctx.evaluator, "train", lambda: _placed_episode(ctx, gen, genomes, train_pairs, **options)
        )
    else:
        grouped_genomes = grouped(genomes, ctx.groups, args.agents_per_world)
        (food, alive), timings = _timed(
            ctx.evaluator, "train", lambda: ctx.evaluator.episode(ctx.brain, grouped_genomes, train_pairs, **options)
        )
    food_per, rank_inputs, fitness = _non_race_fitness(ctx, args, genomes, food, alive)
    row = {
        "food_mean": float(food_per.mean()),
        "food_best": float(food_per.max()),
        "fitness_mean": float(fitness.mean()),
        "fitness_best": float(fitness.max()),
        "alive_frac": float((alive.mean(axis=0, dtype=np.float64) / args.steps).mean()),
        **timings,
    }
    if rank_inputs is not None:
        if hasattr(ctx, "capacity"):
            row["parent_fitness"] = rank_inputs.mean(axis=0)
            row["layer_fitness_mean"] = float(rank_inputs.mean())
        fitness = rank_scores(rank_inputs)
    return fitness, row


def _score_worlds(ctx, gen: int, best_single, genomes, pairs, *, phase: str, prefix: str, candidate_idx=None):
    """Score a candidate (or full population in shared mode) on `pairs`, returning `(metrics, timings)`."""
    args = ctx.args
    run_knockout = args.run_knockout
    if args.eval_mode == "shared":
        idx = find_candidate_index(genomes, best_single) if candidate_idx is None else candidate_idx
        runner = ctx.shared_evaluator
        return _timed(
            runner,
            phase,
            lambda: evaluate_shared_population(
                runner,
                ctx.brain,
                genomes,
                pairs,
                run_seed=args.seed,
                gen=gen,
                survival_weight=args.survival_weight,
                steps=args.steps,
                candidate_idx=idx,
                survival_only=getattr(args, "selection", None) == "memory" and getattr(args, "food_weight", 1.0) == 0.0,
                run_knockout=run_knockout,
                prefix=prefix,
            ),
        )
    eval_groups = getattr(args, "eval_groups", None) or ctx.groups
    plastic_single = single_grouped(best_single, args.agents_per_world, eval_groups)
    alive_metric = getattr(args, "checkpoint_metric", "food") == "alive"
    if run_knockout:
        knockout_single = single_grouped(learning_off(best_single), args.agents_per_world, eval_groups)
        if alive_metric:
            (plastic, knockout, alive), timings = _timed(
                ctx.evaluator,
                phase,
                lambda: ctx.evaluator.episode_pair_food_alive(ctx.brain, plastic_single, knockout_single, pairs),
            )
            return {
                f"{prefix}_food_plastic": plastic,
                f"{prefix}_food_knockout": knockout,
                **survival_stats(alive, args.steps, prefix),
            }, timings
        (plastic, knockout), timings = _timed(
            ctx.evaluator,
            phase,
            lambda: ctx.evaluator.episode_pair_mean(ctx.brain, plastic_single, knockout_single, pairs),
        )
        return {f"{prefix}_food_plastic": plastic, f"{prefix}_food_knockout": knockout}, timings
    if alive_metric:
        (food, alive), timings = _timed(
            ctx.evaluator, phase, lambda: ctx.evaluator.episode(ctx.brain, plastic_single, pairs)
        )
        return {f"{prefix}_food_plastic": float(food.mean()), **survival_stats(alive, args.steps, prefix)}, timings
    plastic, timings = _timed(
        ctx.evaluator, phase, lambda: _eval_mean_food(ctx.evaluator, ctx.brain, plastic_single, pairs)
    )
    return {f"{prefix}_food_plastic": plastic}, timings


def evaluate_best(ctx, gen: int, best_single, genomes, candidate_idx=None):
    """Use the selected slot in shared worlds because identical genomes can start at different spawns."""
    args = ctx.args
    score = partial(_score_worlds, ctx, gen, best_single, genomes, candidate_idx=candidate_idx)
    foods, timings = score(ctx.eval_pairs, phase="validation", prefix="eval")
    eval_plastic = foods["eval_food_plastic"]
    eval_knockout = foods.get("eval_food_knockout")
    payload: tuple = (eval_plastic, eval_knockout)
    if ctx.holdout_pairs and args.holdout_every_eval:
        holdout, holdout_timings = score(ctx.holdout_pairs, phase="holdout", prefix="holdout")
        foods.update(holdout)
        timings.update(holdout_timings)
        payload = (eval_plastic, eval_knockout, holdout["holdout_food_plastic"], holdout.get("holdout_food_knockout"))
    controls = ["plastic", "learning_off"] if eval_knockout is not None else ["plastic"]
    eval_mode = args.eval_mode
    meta = {
        "gen": gen,
        **foods,
        "eval_mode": eval_mode,
        "controls_measured": controls,
        "random_food": ctx.random_food,
        "seed": args.seed,
    }
    score_key = foods["eval_alive_frac"] if getattr(args, "checkpoint_metric", "food") == "alive" else eval_plastic
    return CheckpointOutcome(
        row_updates=foods, key=checkpoint_key(score_key), payload=payload, checkpoint_meta=meta, timings=timings
    )


def finalize(ctx, result, writer):
    """Score the winning checkpoint once on holdout seeds after selection ends (#276)."""
    if (
        result is None
        or not getattr(ctx, "holdout_pairs", ())
        or getattr(getattr(ctx, "args", None), "holdout_every_eval", False)
        or result.best_single is None
    ):
        return result
    with checkpoint_brain(ctx, result):
        holdout, timings = _score_worlds(
            ctx,
            int(result.best_gen or 0),
            result.best_single,
            result.best_genomes,
            ctx.holdout_pairs,
            phase="holdout",
            prefix="holdout",
            candidate_idx=result.best_idx,
        )
        outcome = {**holdout, **timings}
        updated_meta = None if result.best_meta is None else {**result.best_meta, **holdout}
        if writer is not None and updated_meta is not None:
            writer.save_checkpoint(result.best_single, ctx.brain_cfg, updated_meta)
    return replace(result, holdout_outcome=outcome, best_meta=updated_meta)


__all__ = [
    "EVAL_SEED_BASE",
    "HOLDOUT_SEED_BASE",
    "MAX_WORLDS",
    "TRAIN_SEED_MOD",
    "ForagingEvaluator",
    "build_summary",
    "checkpoint_key",
    "evaluate_best",
    "finalize",
    "holdout_pairs",
    "judge_pass",
    "setup",
    "spawn_pos",
    "train_step",
]
