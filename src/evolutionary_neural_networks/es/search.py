"""Direct selection in the food-v1 arena: each genome gets its own fitness, the food it eats alone.

In the open world, selection is indirect: an agent has children if it gets enough energy, among 16 to 40 agents
where luck counts for much. Here each genome of one brain type runs alone in the arena on several seeds, and its
fitness is the mean food it eats. Each generation keeps the best `elites` genomes unchanged and fills the rest of
the population with their mutated children (the same mutation as a birth in JaxLife: normal noise of size
`mut_std` on every parameter). The training seeds are new in each generation and never the benchmark seeds, so
a genome cannot learn one map, and an elite that was lucky once does not stay.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.bench.arena import BENCHMARK, SEED_OFFSET, STEPS, Arena, food_spawned
from evolutionary_neural_networks.brains.actions import mask_actions

VAL_SEED_START = 100_000  # progress scores during a search; held-out benchmark seeds are 0..bench_seeds-1
TRAIN_SEED_START = 1_000_000  # arena keys are SEED_OFFSET + seed; disjoint from benchmark and validation seeds
TRAIN_SEED_STRIDE = 1_000_000  # disjoint training-seed block per --seed
TRAIN_SEED_BLOCKS = 2_000  # fits inside signed int32 together with SEED_OFFSET
RACE_KEEP = 64  # two-stage seed racing: genomes kept from stage 1 for re-scoring on stage-2 seeds
ARCHIVE_BINS = 4  # quartile bins per descriptor axis for the behavior archive (population-relative)
ARCHIVE_RESERVE = 8  # elite slots reserved for behavior representatives in `--archive-mode behavior`


def mutate(rng, params, std: float):
    """params + normal noise of size std on every leaf, with one key for each leaf (as JaxLife's mutate)."""
    leaves, treedef = jax.tree.flatten(params)
    keys = jax.random.split(rng, len(leaves))
    noisy = [x + jax.random.normal(k, x.shape) * std for x, k in zip(leaves, keys, strict=True)]
    return jax.tree.unflatten(treedef, noisy)


def crossover_uniform(rng, p1, p2):
    """Uniform per-element 50/50 crossover between two parameter pytrees."""
    l1, treedef = jax.tree.flatten(p1)
    l2 = jax.tree.leaves(p2)
    keys = jax.random.split(rng, len(l1))
    out = [jnp.where(jax.random.bernoulli(k, 0.5, a.shape), b, a) for a, b, k in zip(l1, l2, keys, strict=True)]
    return jax.tree.unflatten(treedef, out)


def crosser(brain: str, config: dict, *, overlap_min: float = 0.3):
    """Brain-specific `(rng, p1, p2) -> child` crossover hook (neuron-atomic + overlap-gated for `growing`)."""
    if brain == "growing":
        from evolutionary_neural_networks.brains.growing import crossover_growing, growing_n_outputs

        n_out = growing_n_outputs(config)

        def _cross(rng, p1, p2):
            return crossover_growing(rng, p1, p2, overlap_min=overlap_min, n_out=n_out)

        return _cross
    return crossover_uniform


def _make_children(
    rng_pick,
    rng_mut,
    best,
    elites: int,
    n_kids: int,
    mut_std: float,
    mutate_fn,
    *,
    crossover_fn=None,
    crossover_rate: float = 0.0,
):
    """Creates `n_kids` children from `best`, using optional sexual crossover before mutation."""
    parents = jax.random.randint(rng_pick, (n_kids,), 0, elites)
    p1 = take(best, parents)
    if crossover_rate > 0.0 and crossover_fn is not None and elites > 1:
        k_do, k_off, k_cr, k_mut = jax.random.split(rng_mut, 4)
        offset = jax.random.randint(k_off, (n_kids,), 1, elites)
        p2 = take(best, (parents + offset) % elites)
        crossed = jax.vmap(crossover_fn)(jax.random.split(k_cr, n_kids), p1, p2)
        do_cr = jax.random.bernoulli(k_do, jnp.clip(crossover_rate, 0.0, 1.0), (n_kids,))
        base = jax.tree.map(lambda c, a: jnp.where(do_cr.reshape(-1, *[1] * (a.ndim - 1)), c, a), crossed, p1)
        return jax.vmap(mutate_fn, in_axes=(0, 0, None))(jax.random.split(k_mut, n_kids), base, mut_std)
    return jax.vmap(mutate_fn, in_axes=(0, 0, None))(jax.random.split(rng_mut, n_kids), p1, mut_std)


def mutator(brain: str, config: dict):
    """Brain-specific `(rng, params, std) -> params` mutation hook (keeps masks intact for `growing`)."""
    if brain == "growing":
        from evolutionary_neural_networks.brains.growing import growing_n_outputs, mutate_growing

        p_add_c = float(config.get("GROW_MUT_ADD_CONN", 0.25))
        p_del_c = float(config.get("GROW_MUT_DEL_CONN", 0.15))
        p_add_n = float(config.get("GROW_MUT_ADD_NEURON", 0.08))
        p_del_n = float(config.get("GROW_MUT_DEL_NEURON", 0.04))
        n_out = growing_n_outputs(config)

        def _mut(rng, params, std: float):
            return mutate_growing(
                rng,
                params,
                std,
                p_add_conn=p_add_c,
                p_del_conn=p_del_c,
                p_add_neuron=p_add_n,
                p_del_neuron=p_del_n,
                n_out=n_out,
            )

        return _mut
    return mutate


def _broadcast_clones(params_batch, k: int):
    """`(batch, ...)` genome rows broadcast to `(batch, k, ...)` clonal copies."""
    return jax.tree.map(lambda x: jnp.broadcast_to(x[:, None], (x.shape[0], k, *x.shape[1:])), params_batch)


def _rank_population(rng_tie, fitness: np.ndarray, elites: int) -> np.ndarray:
    """Ranks genomes by descending fitness.

    On equal fitness, keeps last generation's elites (`index < elites`, in their prior order) ahead of children
    and breaks ties randomly among non-elites. An all-zero or tied batch therefore never overwrites proven elites.
    """
    n = len(fitness)
    idx = np.arange(n)
    is_non_elite = (idx >= elites).astype(np.int32)
    prior_rank = np.where(idx < elites, idx, 0)
    rand_tie = np.asarray(jax.random.uniform(rng_tie, (n,)))
    return np.lexsort((rand_tie, prior_rank, is_non_elite, -fitness))


def descriptors_from_traces(
    pos_x: np.ndarray, pos_y: np.ndarray, actions: np.ndarray, plast, *, world_px: float, solo: bool
) -> np.ndarray:
    """Per-rollout behavior descriptors `(move_rate, action_rate, plast_delta)` from arena traces.

    `pos_x` and `pos_y` have shape `(..., steps + 1)` (start position first, in pixels on a wrapping
    world of `world_px` pixels), `actions` has shape `(..., steps, 12)` (`Action.to_repr` rows: push 2,
    eat 3, hit 4, message_other 6), and `plast` is the mean absolute synaptic weight change of the life.
    `move_rate` is the mean per-step `|dx| + |dy|` from wrapped position steps. `action_rate` is the mean
    `hit + |message_other| + |push|` (push is the carry control), or the mean eat action when `solo`
    (one living agent: hitting, messaging, and carrying have no partner, so eating is the social-free
    action rate). Returns shape `(..., 3)`.
    """
    pos_x = np.asarray(pos_x, dtype=np.float64)
    pos_y = np.asarray(pos_y, dtype=np.float64)
    actions = np.asarray(actions, dtype=np.float64)
    if pos_x.shape[-1] != actions.shape[-2] + 1 or pos_y.shape != pos_x.shape:
        raise ValueError(f"traces disagree: positions {pos_x.shape}, actions {actions.shape}")
    half = 0.5 * float(world_px)
    dx = (np.diff(pos_x, axis=-1) + half) % float(world_px) - half
    dy = (np.diff(pos_y, axis=-1) + half) % float(world_px) - half
    move = (np.abs(dx) + np.abs(dy)).mean(axis=-1) if dx.shape[-1] else np.zeros(pos_x.shape[:-1])
    if solo:
        action = actions[..., 3].mean(axis=-1) if actions.shape[-2] else np.zeros(pos_x.shape[:-1])
    else:
        action = (actions[..., 4] + np.abs(actions[..., 6]) + np.abs(actions[..., 2])).mean(axis=-1)
    return np.stack([move, action, np.asarray(plast, dtype=np.float64)], axis=-1)


def _archive_cells(descriptors: np.ndarray) -> list[tuple[int, ...]]:
    """One archive cell per genome: population-relative quartile bins on each descriptor axis.

    Edges are the population quartiles (constant axes collapse to one bin), so cells adapt to the
    current population spread instead of fixed absolute ranges. Non-finite values take their axis median.
    """
    desc = np.asarray(descriptors, dtype=np.float64)
    if desc.ndim != 2 or desc.shape[0] == 0:
        raise ValueError(f"descriptors must be a non-empty (genomes, axes) array, not shape {desc.shape}")
    cols = []
    for j in range(desc.shape[1]):
        col = desc[:, j]
        if not np.isfinite(col).all():
            fill = float(np.nanmedian(col)) if np.isfinite(col).any() else 0.0
            col = np.where(np.isfinite(col), col, fill)
        edges = np.unique(np.quantile(col, np.linspace(0.0, 1.0, ARCHIVE_BINS + 1)))
        if len(edges) < 3:
            cols.append(np.zeros(len(col), dtype=np.int64))
        else:
            cols.append(np.digitize(col, edges[1:-1]))
    return [tuple(int(cols[j][i]) for j in range(len(cols))) for i in range(len(desc))]


def behavior_archive(
    order: np.ndarray, descriptors: np.ndarray, elites: int, reserve_k: int, rng_archive
) -> tuple[np.ndarray, dict]:
    """Reorders fitness-ranked `order` reserving `reserve_k` elite slots for behavior representatives.

    The top `elites - reserve_k` genomes stay by fitness. Each archive cell (see `_archive_cells`) is
    represented by its fittest genome; representatives of cells not yet covered by the chosen elites are
    taken first, in an order shuffled by the seeded `rng_archive`, then representatives of covered cells,
    then any remaining slots by fitness. Returns the full permutation and logging stats (cells filled by
    the chosen elites, cells seen in the population, and per-axis descriptor ranges).
    """
    order = np.asarray(order)
    desc = np.asarray(descriptors, dtype=np.float64)
    if len(desc) != len(order):
        raise ValueError(f"descriptors ({len(desc)}) must match the ranked population ({len(order)})")
    cells = _archive_cells(desc)
    main_k = max(1, elites - reserve_k) if elites > 1 else 1
    chosen = list(order[:main_k])
    chosen_set = set(int(i) for i in chosen)
    seen = {cells[int(i)] for i in chosen}
    cell_best: dict[tuple[int, ...], int] = {}
    for idx in order:
        cell = cells[int(idx)]
        if cell not in cell_best:
            cell_best[cell] = int(idx)
    candidates = [idx for idx in cell_best.values() if idx not in chosen_set]
    if candidates:
        perm = np.asarray(jax.random.permutation(rng_archive, len(candidates)))
        candidates = [candidates[int(i)] for i in perm]
    for idx in candidates:
        if len(chosen) >= elites:
            break
        if cells[idx] not in seen:
            chosen.append(idx)
            chosen_set.add(idx)
            seen.add(cells[idx])
    for idx in candidates:
        if len(chosen) >= elites:
            break
        if idx not in chosen_set:
            chosen.append(idx)
            chosen_set.add(idx)
            seen.add(cells[idx])
    if len(chosen) < elites:
        for idx in order:
            if len(chosen) >= elites:
                break
            if int(idx) not in chosen_set:
                chosen.append(int(idx))
                chosen_set.add(int(idx))
                seen.add(cells[int(idx)])
    rest = [int(idx) for idx in order if int(idx) not in chosen_set]
    clean = np.where(np.isfinite(desc), desc, np.nan)
    stats = {
        "cells_filled": int(len(seen)),
        "cells_seen": int(len(set(cells))),
        "desc_min": np.nanmin(clean, axis=0) if np.isfinite(clean).any() else np.zeros(desc.shape[1]),
        "desc_max": np.nanmax(clean, axis=0) if np.isfinite(clean).any() else np.zeros(desc.shape[1]),
    }
    return np.asarray(chosen + rest, dtype=order.dtype), stats


def select_elites_with_stats(
    order: np.ndarray,
    params,
    elites: int,
    reserve: int = 0,
    brain: str = "",
    n_out: int = 4,
    *,
    archive_mode: str = "size",
    descriptors: np.ndarray | None = None,
    rng_archive=None,
) -> tuple[np.ndarray, dict | None]:
    """`select_elites` plus behavior-archive stats (`None` in size mode). See `select_elites`."""
    if archive_mode not in ("size", "behavior"):
        raise ValueError(f"archive_mode must be 'size' or 'behavior', not {archive_mode!r}")
    if archive_mode == "behavior":
        if elites <= 1 or descriptors is None or rng_archive is None:
            return order, None
        reserve_k = min(ARCHIVE_RESERVE, elites - 1)
        return behavior_archive(order, descriptors, elites, reserve_k, rng_archive)
    if reserve <= 0 or brain != "growing" or elites <= 1:
        return order, None
    return select_elites(order, params, elites, reserve=reserve, brain=brain, n_out=n_out), None


def _lexicase_filter(scores: np.ndarray, case_order) -> tuple[np.ndarray, int]:
    """Survivor candidate indexes after epsilon filtering over `case_order` cases, in that order.

    Per case, the epsilon is the median absolute deviation of the case scores over the current candidates
    (La Cava and others, 2016), and candidates scoring below `best - epsilon` on that case are dropped.
    Returns the survivors and how many cases were consumed before one candidate remained (or cases ran out).
    """
    cand = np.arange(scores.shape[0])
    used = 0
    for case in case_order:
        if len(cand) <= 1:
            break
        vals = scores[cand, int(case)]
        epsilon = float(np.median(np.abs(vals - np.median(vals))))
        cand = cand[vals >= vals.max() - epsilon]
        used += 1
    return cand, used


def _lexicase_pick(scores, rng) -> tuple[int, int]:
    """One epsilon-lexicase pick over a `(candidates, cases)` score matrix (higher is better).

    Cases are tried in a seeded random order; filtering follows `_lexicase_filter`. If several candidates
    survive all cases, the winner is a seeded uniform choice among them. All randomness comes from `rng`.
    Returns the winning candidate index and the number of cases used.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[0] < 1 or scores.shape[1] < 1:
        raise ValueError(f"lexicase needs a (candidates, cases) matrix with both at least 1, not {scores.shape}")
    rng_order, rng_tie = jax.random.split(rng)
    case_order = np.asarray(jax.random.permutation(rng_order, scores.shape[1]))
    cand, used = _lexicase_filter(scores, case_order)
    if len(cand) == 1:
        return int(cand[0]), used
    return int(np.asarray(jax.random.choice(rng_tie, jnp.asarray(cand)))), used


def _lexicase_pool(rng, cases: np.ndarray, picks: int) -> tuple[list[int], np.ndarray, int]:
    """Runs `picks` independent lexicase picks with replacement over the case matrix `cases`.

    Winners may repeat across picks (as parent sampling does); the pool is the distinct winners in first-pick
    order. Returns the pool, the cases used per pick, and the distinct-parent count (the pool size).
    """
    pool: list[int] = []
    seen: set[int] = set()
    used: list[int] = []
    for _ in range(picks):
        rng, rng_pick = jax.random.split(rng)
        winner, n_used = _lexicase_pick(cases, rng_pick)
        used.append(n_used)
        if winner not in seen:
            seen.add(winner)
            pool.append(winner)
    return pool, np.asarray(used, dtype=np.int64), len(pool)


def select_elites(
    order: np.ndarray,
    params,
    elites: int,
    reserve: int = 0,
    brain: str = "",
    n_out: int = 4,
    *,
    archive_mode: str = "size",
    descriptors: np.ndarray | None = None,
    rng_archive=None,
) -> np.ndarray:
    """Reorders fitness-ranked `order` so the first `elites` entries are the selected parents.

    Size mode (default, `archive_mode="size"`): light NEAT speciation (`brain == "growing"` and
    `reserve > 0`) keeps the top `elites - reserve` genomes by fitness, then fills up to `reserve` slots
    with the highest-fitness remaining genomes whose structural signature `(active_hidden,
    active_conns // 4)` is not yet represented among the chosen elites.

    Behavior mode (`archive_mode="behavior"`): ignores `reserve` and `brain`; reserves
    `min(ARCHIVE_RESERVE, elites - 1)` slots for behavior representatives over the per-genome
    `descriptors` (see `behavior_archive`), shuffled by the seeded `rng_archive`. Remaining non-elite
    indices follow in fitness order so the returned array is always a full permutation of `order`.
    """
    if archive_mode == "behavior":
        result, _stats = select_elites_with_stats(
            order,
            params,
            elites,
            reserve=reserve,
            brain=brain,
            n_out=n_out,
            archive_mode=archive_mode,
            descriptors=descriptors,
            rng_archive=rng_archive,
        )
        return result
    if reserve <= 0 or brain != "growing" or elites <= 1:
        return order
    from evolutionary_neural_networks.brains.growing import network_size

    conns, hidden = network_size(params, n_out=n_out)
    conns_np = np.asarray(conns, dtype=np.int32)
    hidden_np = np.asarray(hidden, dtype=np.int32)
    sigs = [(int(hidden_np[i]), int(conns_np[i]) // 4) for i in range(len(order))]

    main_k = max(1, elites - min(reserve, elites - 1))
    chosen = list(order[:main_k])
    chosen_set = set(chosen)
    seen = {sigs[i] for i in chosen}
    for idx in order[main_k:]:
        if len(chosen) >= elites:
            break
        if sigs[idx] not in seen:
            chosen.append(idx)
            chosen_set.add(idx)
            seen.add(sigs[idx])
    if len(chosen) < elites:
        for idx in order[main_k:]:
            if len(chosen) >= elites:
                break
            if idx not in chosen_set:
                chosen.append(idx)
                chosen_set.add(idx)
    rest = [idx for idx in order if idx not in chosen_set]
    return np.asarray(chosen + rest, dtype=order.dtype)


def run_only(net, brain: str) -> None:
    """Makes a MixedBrain run only `brain`, for worlds where every agent has that type.

    MixedBrain runs every brain type and keeps the action of each agent's own type. The other brains keep their
    carry. The carry keys are the same as before, so the chosen brain acts exactly as in the full MixedBrain.
    """

    def apply(genome, carry, obs):
        action, own = net.brains[brain].apply(genome["params"][brain], carry[brain], obs)
        if net.allowed_actions is not None:
            action = mask_actions(action, net.allowed_actions)
        return action, {**carry, brain: own}

    net.apply = apply


def take(params, idx):
    """The rows `idx` of every leaf (a population of genomes has the genome index first)."""
    return jax.tree.map(lambda x: x[idx], params)


def rows(params) -> int:
    return jax.tree.leaves(params)[0].shape[0]


@dataclasses.dataclass
class Generation:
    params: dict  # the new population, elites first, in fitness order
    fitness: np.ndarray  # final fitness in population order (stage-2 scores for raced genomes)
    order: np.ndarray  # the indexes of that population, best first
    stage1_fitness: np.ndarray | None = None  # raced generations only: stage-1 mean fitness, population order
    stage2_fitness: np.ndarray | None = None  # raced generations only: stage-2 mean fitness (NaN outside the kept set)
    kept_indices: np.ndarray | None = None  # raced generations only: stage-1 survivors, in stage-1 rank order
    descriptors: np.ndarray | None = None  # behavior generations only: (genomes, 3) descriptors, population order
    archive_stats: dict | None = None  # behavior generations only: archive cells and descriptor ranges
    lexicase_cases_used: np.ndarray | None = None  # lexicase only: cases consumed per pick, in pick order
    lexicase_distinct_parents: int | None = (
        None  # lexicase only: distinct winners among the picks (the elite pool size)
    )


class ArenaSearch:
    """Evolves the parameters of one brain type by their food in the arena."""

    def __init__(
        self,
        source_config: dict,
        brain: str,
        steps: int = STEPS,
        batch: int = 2048,
        benchmark: str = BENCHMARK,
        *,
        group_mode: str = "clonal",
        death_fitness_penalty: float = 0.0,
    ):
        if group_mode not in ("clonal", "mixed"):
            raise ValueError(f"group_mode must be 'clonal' or 'mixed', not {group_mode!r}")
        if death_fitness_penalty < 0.0:
            raise ValueError(f"death_fitness_penalty must be 0 or more, not {death_fitness_penalty}")
        self.brain = brain
        self.group_mode = group_mode
        self.death_fitness_penalty = float(death_fitness_penalty)
        self._arena = Arena(source_config, (brain,), steps=steps, benchmark=benchmark)
        run_only(self._arena.net, brain)  # every arena agent has this type
        self.template = self._arena.template(jax.random.PRNGKey(0))
        self.batch = batch
        self.mutate_fn = mutator(brain, self._arena.config)
        if brain == "growing":
            from evolutionary_neural_networks.brains.growing import growing_n_outputs

            self._n_out = growing_n_outputs(self._arena.config)
        else:
            self._n_out = 4
        brain_type = jnp.int32(self._arena.names.index(brain))
        others = {k: v for k, v in self.template["params"].items() if k != brain}
        k_alive = self._arena.num_alive
        pen = self.death_fitness_penalty
        steps_f = float(max(steps, 1))

        if k_alive == 1:

            def food_of(params, key):
                genome = {"type": brain_type, "params": {**others, brain: params}}
                return self._arena._run_one(genome, key)[0]

            def train_of(params, key):
                genome = {"type": brain_type, "params": {**others, brain: params}}
                res = self._arena._run_one(genome, key)
                return res[0] - pen * (1.0 - res[1] / steps_f)

            self._food_group = None
            self._train_food_group = None
        else:

            def food_of(params, key):
                genome = {"type": brain_type, "params": {**others, brain: params}}
                group = jax.tree.map(lambda x: jnp.broadcast_to(x, (k_alive, *jnp.shape(x))), genome)
                return self._arena._run_group(group, key)[0].mean()

            def train_of(params, key):
                genome = {"type": brain_type, "params": {**others, brain: params}}
                group = jax.tree.map(lambda x: jnp.broadcast_to(x, (k_alive, *jnp.shape(x))), genome)
                f, al, _ = self._arena._run_group(group, key)
                return (f - pen * (1.0 - al / steps_f)).mean()

            def food_of_group(group_params, key):
                bt = jnp.broadcast_to(brain_type, (k_alive,))
                oth = jax.tree.map(lambda x: jnp.broadcast_to(x, (k_alive, *jnp.shape(x))), others)
                group = {"type": bt, "params": {**oth, brain: group_params}}
                return self._arena._run_group(group, key)[0]

            def train_of_group(group_params, key):
                bt = jnp.broadcast_to(brain_type, (k_alive,))
                oth = jax.tree.map(lambda x: jnp.broadcast_to(x, (k_alive, *jnp.shape(x))), others)
                group = {"type": bt, "params": {**oth, brain: group_params}}
                f, al, _ = self._arena._run_group(group, key)
                return f - pen * (1.0 - al / steps_f).mean()

            self._food_group = jax.jit(jax.vmap(food_of_group))
            self._train_food_group = jax.jit(jax.vmap(train_of_group)) if pen > 0.0 else self._food_group

        self._food = jax.jit(jax.vmap(food_of))
        self._train_food = jax.jit(jax.vmap(train_of)) if pen > 0.0 else self._food
        self._fresh = jax.jit(jax.vmap(lambda k: self._arena.template(k)["params"][brain]))
        self._desc_one = jax.jit(jax.vmap(lambda g, k: self._arena.descriptors_one(g, k, brain)))
        self._desc_group = jax.jit(jax.vmap(lambda g, k: self._arena.descriptors_group(g, k, brain)))
        self._world_px = float(self._arena.config["MAP_SIZE"]) * float(self._arena.config["CELL_SIZE"])

    def fresh(self, rng, n: int):
        """n new random genomes of the brain type."""
        return self._fresh(jax.random.split(rng, n))

    def _eval_clonal(self, fn, params, seeds: list[int]) -> np.ndarray:
        g = rows(params)
        gi = np.repeat(np.arange(g), len(seeds))
        si = np.tile(np.asarray(seeds), g)
        if len(gi) == 0:
            return np.zeros((g, len(seeds)), dtype=np.float64)
        batch = min(self.batch, len(gi))  # avoid padding small mixed/val calls up to full self.batch
        out = []
        for start in range(0, len(gi), batch):
            idx = np.arange(start, min(start + batch, len(gi)))
            pad = np.concatenate([idx, np.full(batch - len(idx), idx[-1])])  # one compiled shape per chunk size
            keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(si[pad] + SEED_OFFSET))
            out.append(np.asarray(jax.device_get(fn(take(params, jnp.asarray(gi[pad])), keys)))[: len(idx)])
        return np.concatenate(out).astype(np.float64).reshape(g, len(seeds))

    def food(self, params, seeds: list[int]) -> np.ndarray:
        """The food that each genome eats on each seed: shape (genomes, seeds)."""
        return self._eval_clonal(self._food, params, seeds)

    def _eval_mixed(self, fn_group, fn_solo, params, seeds: list[int]) -> np.ndarray:
        k = self._arena.num_alive
        if k == 1 or fn_group is None:
            return self._eval_clonal(fn_solo, params, seeds)
        g = rows(params)
        n_seeds = len(seeds)
        if g == 0 or n_seeds == 0:
            return np.zeros((g, n_seeds), dtype=np.float64)
        # Partition the population into random groups of k for each seed; pad the tail if g % k != 0.
        n_groups = (g + k - 1) // k
        grp_idx = np.empty((n_seeds * n_groups, k), dtype=np.int32)
        grp_seeds = np.empty((n_seeds * n_groups,), dtype=np.int64)
        valid_counts = np.empty((n_seeds * n_groups,), dtype=np.int32)
        for s_i, s in enumerate(seeds):
            perm = np.random.default_rng(int(s) + SEED_OFFSET).permutation(g)
            rem = n_groups * k - g
            if rem > 0:
                extra = np.resize(perm, rem)
                full = np.concatenate([perm, extra])
            else:
                full = perm
            sl = slice(s_i * n_groups, (s_i + 1) * n_groups)
            grp_idx[sl] = full.reshape(n_groups, k)
            grp_seeds[sl] = s
            counts = np.full(n_groups, k, dtype=np.int32)
            if rem > 0:
                counts[-1] = k - rem
            valid_counts[sl] = counts
        total = len(grp_seeds)
        batch = min(self.batch, total)
        raw_out = []
        for start in range(0, total, batch):
            idx = np.arange(start, min(start + batch, total))
            pad = np.concatenate([idx, np.full(batch - len(idx), idx[-1])])
            g_sel = jnp.asarray(grp_idx[pad])  # (batch, k)
            g_params = take(params, g_sel)
            keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(grp_seeds[pad] + SEED_OFFSET))
            raw_out.append(np.asarray(jax.device_get(fn_group(g_params, keys)))[: len(idx)])
        all_food = np.concatenate(raw_out, axis=0)  # (total, k)
        res = np.zeros((g, n_seeds), dtype=np.float64)
        for row_i in range(total):
            s_i = row_i // n_groups
            cnt = valid_counts[row_i]
            res[grp_idx[row_i, :cnt], s_i] = all_food[row_i, :cnt]
        return res

    def food_mixed(self, params, seeds: list[int]) -> np.ndarray:
        """Stage B (r = 0) per-agent food in random mixed-genome groups of `num_alive`: shape (genomes, seeds)."""
        return self._eval_mixed(self._food_group, self._food, params, seeds)

    def train_scores(self, params, seeds: list[int]) -> np.ndarray:
        """Training fitness per genome/seed (food minus optional group survival-shortfall penalty)."""
        if self.death_fitness_penalty == 0.0:
            return self.food_mixed(params, seeds) if self.group_mode == "mixed" else self.food(params, seeds)
        if self.group_mode == "mixed":
            return self._eval_mixed(self._train_food_group, self._train_food, params, seeds)
        return self._eval_clonal(self._train_food, params, seeds)

    def _desc_solo_genome(self, params_batch):
        """Batched solo genomes for `params_batch` rows (see `food_of`)."""
        b = rows(params_batch)
        brain_type = jnp.int32(self._arena.names.index(self.brain))
        others = {k: v for k, v in self.template["params"].items() if k != self.brain}
        oth = jax.tree.map(lambda x: jnp.broadcast_to(x, (b, *jnp.shape(x))), others)
        return {"type": jnp.full((b,), brain_type), "params": {**oth, self.brain: params_batch}}

    def _desc_group_genome(self, group_params_batch):
        """Batched group genomes for `(batch, num_alive, ...)` rows (see `food_of_group`)."""
        b = rows(group_params_batch)
        k = self._arena.num_alive
        brain_type = jnp.int32(self._arena.names.index(self.brain))
        others = {k2: v for k2, v in self.template["params"].items() if k2 != self.brain}
        oth = jax.tree.map(lambda x: jnp.broadcast_to(x, (b, k, *jnp.shape(x))), others)
        return {"type": jnp.full((b, k), brain_type), "params": {**oth, self.brain: group_params_batch}}

    def _behavior_clonal(self, params, seeds: list[int], *, group: bool) -> np.ndarray:
        """`(genomes, seeds, 3)` descriptors from clonal rollouts; `group` broadcasts each genome to copies."""
        g = rows(params)
        if g == 0 or not seeds:
            return np.zeros((g, len(seeds), 3), dtype=np.float64)
        gi = np.repeat(np.arange(g), len(seeds))
        si = np.tile(np.asarray(seeds), g)
        s_idx = np.tile(np.arange(len(seeds)), g)
        out = np.zeros((g, len(seeds), 3), dtype=np.float64)
        batch = min(self.batch, len(gi))
        k = self._arena.num_alive
        for start in range(0, len(gi), batch):
            idx = np.arange(start, min(start + batch, len(gi)))
            pad = np.concatenate([idx, np.full(batch - len(idx), idx[-1])])
            keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(si[pad] + SEED_OFFSET))
            p_batch = take(params, jnp.asarray(gi[pad]))
            if group:
                clones = _broadcast_clones(p_batch, k)
                px, py, act, plast = jax.device_get(self._desc_group(self._desc_group_genome(clones), keys))
                desc = descriptors_from_traces(
                    px.transpose(0, 2, 1),
                    py.transpose(0, 2, 1),
                    act.transpose(0, 2, 1, 3),
                    plast,
                    world_px=self._world_px,
                    solo=False,
                ).mean(axis=1)
            else:
                px, py, act, plast = jax.device_get(self._desc_one(self._desc_solo_genome(p_batch), keys))
                desc = descriptors_from_traces(px, py, act, plast, world_px=self._world_px, solo=(k == 1))
            out[gi[idx], s_idx[idx]] = desc[: len(idx)]
        return out

    def _behavior_mixed(self, params, seeds: list[int]) -> np.ndarray:
        """`(genomes, seeds, 3)` descriptors from mixed group rollouts (mirrors `_eval_mixed` grouping)."""
        k = self._arena.num_alive
        g = rows(params)
        n_seeds = len(seeds)
        if k == 1 or g == 0 or n_seeds == 0:
            return self._behavior_clonal(params, seeds, group=False)
        n_groups = (g + k - 1) // k
        grp_idx = np.empty((n_seeds * n_groups, k), dtype=np.int32)
        grp_seeds = np.empty((n_seeds * n_groups,), dtype=np.int64)
        valid_counts = np.empty((n_seeds * n_groups,), dtype=np.int32)
        for s_i, s in enumerate(seeds):
            perm = np.random.default_rng(int(s) + SEED_OFFSET).permutation(g)
            rem = n_groups * k - g
            full = np.concatenate([perm, np.resize(perm, rem)]) if rem > 0 else perm
            sl = slice(s_i * n_groups, (s_i + 1) * n_groups)
            grp_idx[sl] = full.reshape(n_groups, k)
            grp_seeds[sl] = s
            counts = np.full(n_groups, k, dtype=np.int32)
            if rem > 0:
                counts[-1] = k - rem
            valid_counts[sl] = counts
        total = len(grp_seeds)
        res = np.zeros((g, n_seeds, 3), dtype=np.float64)
        batch = min(self.batch, total)
        for start in range(0, total, batch):
            idx = np.arange(start, min(start + batch, total))
            pad = np.concatenate([idx, np.full(batch - len(idx), idx[-1])])
            g_params = take(params, jnp.asarray(grp_idx[pad]))
            keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(grp_seeds[pad] + SEED_OFFSET))
            px, py, act, plast = jax.device_get(self._desc_group(self._desc_group_genome(g_params), keys))
            desc = descriptors_from_traces(
                px.transpose(0, 2, 1),
                py.transpose(0, 2, 1),
                act.transpose(0, 2, 1, 3),
                plast,
                world_px=self._world_px,
                solo=False,
            )
            for row_i in idx:
                s_i = int(row_i) // n_groups
                cnt = int(valid_counts[row_i])
                local = int(row_i) - start
                res[grp_idx[row_i, :cnt], s_i] = desc[local, :cnt]
        return res

    def behavior_descriptors(self, params, seeds: list[int]) -> np.ndarray:
        """Per-genome `(move_rate, action_rate, plast_delta)`, mean over `seeds`: shape `(genomes, 3)`.

        Runs extra descriptor rollouts (the fitness rollouts do not expose traces); only the behavior
        archive calls this. Clonal groups average over the clonal copies, mixed groups read each genome
        from its group slot. In-life plasticity stays on in these rollouts.
        """
        if self.group_mode == "mixed" and self._arena.num_alive > 1:
            per_seed = self._behavior_mixed(params, seeds)
        elif self._arena.num_alive > 1:
            per_seed = self._behavior_clonal(params, seeds, group=True)
        else:
            per_seed = self._behavior_clonal(params, seeds, group=False)
        return per_seed.mean(axis=1)

    def step(
        self,
        rng,
        params,
        seeds: list[int],
        elites: int,
        mut_std: float,
        *,
        reserve: int = 0,
        crossover_rate: float = 0.0,
        crossover_overlap: float = 0.3,
        race_stage2_seeds: list[int] | None = None,
        race_keep: int = RACE_KEEP,
        archive_mode: str = "size",
    ) -> Generation:
        """Scores the population on `seeds`, then makes the next one: the elites and their mutated children.

        With `race_stage2_seeds`, `seeds` are the stage-1 seeds: the whole population is scored on them, the
        top `race_kept_count(n, race_keep)` genomes are re-scored on the stage-2 seeds, and selection (elites
        and their reserve) uses only the stage-2 scores of the kept genomes. Without it, the scoring,
        ranking, and RNG use below are exactly the flat one-stage search.

        With `archive_mode="behavior"`, descriptors are measured on the seeds that decide selection
        (`seeds`, or the stage-2 seeds for kept genomes when racing) and `ARCHIVE_RESERVE` elite slots go
        to behavior representatives instead of the size-bin reserve; the size mode is untouched.
        """
        if archive_mode not in ("size", "behavior"):
            raise ValueError(f"archive_mode must be 'size' or 'behavior', not {archive_mode!r}")
        n = rows(params)
        if not 0 < elites <= n:
            raise ValueError(f"elites must be from 1 to the population size {n}, not {elites}")
        stage1_fitness = stage2_fitness = kept_indices = None
        descriptors = archive_stats = None
        if race_stage2_seeds is None:
            scores = self.train_scores(params, seeds)
            fitness = scores.mean(axis=1)
            if archive_mode == "behavior":
                descriptors = self.behavior_descriptors(params, seeds)
                rng_tie, rng_pick, rng_mut, rng_arch = jax.random.split(rng, 4)
            else:
                rng_tie, rng_pick, rng_mut = jax.random.split(rng, 3)
                rng_arch = None
            order = _rank_population(rng_tie, fitness, elites)
            order, archive_stats = select_elites_with_stats(
                order,
                params,
                elites,
                reserve=reserve,
                brain=self.brain,
                n_out=self._n_out,
                archive_mode=archive_mode,
                descriptors=descriptors,
                rng_archive=rng_arch,
            )
        else:
            if not seeds or not race_stage2_seeds:
                raise ValueError("seed racing needs at least one stage-1 seed and one stage-2 seed")
            kept_count = race_kept_count(n, race_keep)
            if elites > kept_count:
                raise ValueError(f"elites ({elites}) must not exceed the race-kept count ({kept_count})")
            stage1_fitness = self.train_scores(params, seeds).mean(axis=1)
            stage1_order = np.argsort(-stage1_fitness, kind="stable")
            kept_indices = stage1_order[:kept_count]
            kept_params = take(params, jnp.asarray(kept_indices))
            kept_fitness = self.train_scores(kept_params, race_stage2_seeds).mean(axis=1)
            kept_descriptors = None
            if archive_mode == "behavior":
                kept_descriptors = self.behavior_descriptors(kept_params, race_stage2_seeds)
                rng_tie, rng_pick, rng_mut, rng_arch = jax.random.split(rng, 4)
            else:
                rng_tie, rng_pick, rng_mut = jax.random.split(rng, 3)
                rng_arch = None
            kept_order = _rank_population(rng_tie, kept_fitness, elites)
            kept_order, archive_stats = select_elites_with_stats(
                kept_order,
                kept_params,
                elites,
                reserve=reserve,
                brain=self.brain,
                n_out=self._n_out,
                archive_mode=archive_mode,
                descriptors=kept_descriptors,
                rng_archive=rng_arch,
            )
            if kept_descriptors is not None:
                descriptors = np.full((n, kept_descriptors.shape[1]), np.nan)
                descriptors[kept_indices] = kept_descriptors
            order = np.concatenate([kept_indices[kept_order], stage1_order[kept_count:]])
            fitness = stage1_fitness.copy()
            fitness[kept_indices] = kept_fitness
            stage2_fitness = np.full(n, np.nan)
            stage2_fitness[kept_indices] = kept_fitness
        best = take(params, jnp.asarray(order[:elites]))
        cross_fn = (
            crosser(self.brain, self._arena.config, overlap_min=crossover_overlap) if crossover_rate > 0 else None
        )
        kids = _make_children(
            rng_pick,
            rng_mut,
            best,
            elites,
            n - elites,
            mut_std,
            self.mutate_fn,
            crossover_fn=cross_fn,
            crossover_rate=crossover_rate,
        )
        new = jax.tree.map(lambda a, b: jnp.concatenate([a, b]), best, kids)
        return Generation(new, fitness, order, stage1_fitness, stage2_fitness, kept_indices, descriptors, archive_stats)


class MultiArenaSearch:
    """Evolves one brain type across several arenas simultaneously; fitness is mean food_share across arenas."""

    def __init__(
        self,
        source_config: dict,
        brain: str,
        benchmarks: tuple[str, ...],
        steps: int = STEPS,
        batch: int = 2048,
        *,
        death_fitness_penalty: float = 0.0,
    ):
        if not benchmarks:
            raise ValueError("need at least one benchmark")
        self.brain = brain
        self.benchmarks = tuple(benchmarks)
        self.searches = {
            b: ArenaSearch(
                source_config,
                brain,
                steps=steps,
                batch=batch,
                benchmark=b,
                death_fitness_penalty=death_fitness_penalty,
            )
            for b in benchmarks
        }
        self.spawned = {b: food_spawned(s._arena.config, steps) for b, s in self.searches.items()}
        first = self.searches[self.benchmarks[0]]
        self.template = first.template
        self.mutate_fn = first.mutate_fn
        self._n_out = first._n_out

    def fresh(self, rng, n: int):
        return self.searches[self.benchmarks[0]].fresh(rng, n)

    def food(self, params, seeds: list[int], benchmark: str) -> np.ndarray:
        return self.searches[benchmark].food(params, seeds)

    def behavior_descriptors(self, params, seeds_by_bench: dict[str, list[int]]) -> np.ndarray:
        """Per-genome descriptors averaged over benchmarks: shape `(genomes, 3)`; behavior mode only."""
        return np.mean(
            [self.searches[b].behavior_descriptors(params, seeds_by_bench[b]) for b in self.benchmarks], axis=0
        )

    def step(
        self,
        rng,
        params,
        seeds_by_bench: dict[str, list[int]],
        elites: int,
        mut_std: float,
        *,
        reserve: int = 0,
        crossover_rate: float = 0.0,
        crossover_overlap: float = 0.3,
        race_stage2_seeds_by_bench: dict[str, list[int]] | None = None,
        race_keep: int = RACE_KEEP,
        archive_mode: str = "size",
        selection: str = "mean_share",
    ) -> Generation:
        """Scores the population across all training benchmarks, then selects and mutates.

        The default `selection="mean_share"` ranks genomes by mean food_share across benchmarks. With
        `selection="lexicase"`, the elite pool instead comes from `elites` independent epsilon-lexicase picks
        with replacement over the per-(benchmark, seed) case shares (see `_lexicase_pick`): the pool is the
        distinct winners in pick order, so its size (`lexicase_distinct_parents`) can be below `elites`, and
        children fill the rest of the population. The size-bin `reserve` does not apply under lexicase (one
        diversity mechanism at a time). Cases are the flat one-stage seeds, or the stage-2 seeds of the kept
        genomes when racing; stage-1 keeping stays mean-share either way.

        With `race_stage2_seeds_by_bench`, `seeds_by_bench` are the stage-1 seeds per benchmark: the kept
        genomes are re-scored per benchmark on the stage-2 seeds, and selection uses those stage-2 shares.
        Without it, this is exactly the flat one-stage search.

        With `archive_mode="behavior"`, descriptors are the per-benchmark means on the selection seeds
        (stage-2 seeds for kept genomes when racing); the size mode is untouched. Combined with
        lexicase, the behavior reserve reorders the lexicase pool order at the pool size, so both
        logged stats describe the actual parents; the size-bin reserve still does not apply there.
        """
        if archive_mode not in ("size", "behavior"):
            raise ValueError(f"archive_mode must be 'size' or 'behavior', not {archive_mode!r}")
        n = rows(params)
        if not 0 < elites <= n:
            raise ValueError(f"elites must be from 1 to the population size {n}, not {elites}")
        if selection not in ("mean_share", "lexicase"):
            raise ValueError(f"selection must be 'mean_share' or 'lexicase', not {selection!r}")

        def mean_share(scoring_params, seeds_map):
            shares = []
            for b in self.benchmarks:
                f = self.searches[b].train_scores(scoring_params, seeds_map[b]).mean(axis=1)
                sp = self.spawned[b]
                shares.append(f / sp if sp > 0 else np.zeros_like(f))
            return np.mean(shares, axis=0)

        def case_shares(scoring_params, seeds_map):
            blocks = []
            for b in self.benchmarks:
                f = self.searches[b].train_scores(scoring_params, seeds_map[b])
                sp = self.spawned[b]
                blocks.append(f / sp if sp > 0 else np.zeros_like(f))
            widths = [block.shape[1] for block in blocks]
            return np.hstack(blocks), widths

        def bench_mean(cases: np.ndarray, widths: list[int]) -> np.ndarray:
            parts, start = [], 0
            for width in widths:
                parts.append(cases[:, start : start + width].mean(axis=1))
                start += width
            return np.mean(parts, axis=0)

        stage1_fitness = stage2_fitness = kept_indices = None
        descriptors = archive_stats = None
        lex_cases_used = lex_distinct = None
        pool_size = elites
        if race_stage2_seeds_by_bench is None:
            if selection == "lexicase":
                cases, widths = case_shares(params, seeds_by_bench)
                fitness = bench_mean(cases, widths)
                if archive_mode == "behavior":
                    descriptors = self.behavior_descriptors(params, seeds_by_bench)
                    rng_tie, rng_pick, rng_mut, rng_arch = jax.random.split(rng, 4)
                else:
                    rng_tie, rng_pick, rng_mut = jax.random.split(rng, 3)
                    rng_arch = None
                pool, lex_cases_used, lex_distinct = _lexicase_pool(rng_tie, cases, elites)
                pool_size = len(pool)
                rest = [int(i) for i in np.argsort(-fitness, kind="stable") if int(i) not in set(pool)]
                order = np.asarray([*pool, *rest], dtype=np.int64)
                if archive_mode == "behavior":
                    order, archive_stats = select_elites_with_stats(
                        order,
                        params,
                        pool_size,
                        reserve=reserve,
                        brain=self.brain,
                        n_out=self._n_out,
                        archive_mode=archive_mode,
                        descriptors=descriptors,
                        rng_archive=rng_arch,
                    )
            else:
                fitness = mean_share(params, seeds_by_bench)
                if archive_mode == "behavior":
                    descriptors = self.behavior_descriptors(params, seeds_by_bench)
                    rng_tie, rng_pick, rng_mut, rng_arch = jax.random.split(rng, 4)
                else:
                    rng_tie, rng_pick, rng_mut = jax.random.split(rng, 3)
                    rng_arch = None
                order = _rank_population(rng_tie, fitness, elites)
                order, archive_stats = select_elites_with_stats(
                    order,
                    params,
                    elites,
                    reserve=reserve,
                    brain=self.brain,
                    n_out=self._n_out,
                    archive_mode=archive_mode,
                    descriptors=descriptors,
                    rng_archive=rng_arch,
                )
        else:
            if not seeds_by_bench or any(not seeds_by_bench[b] for b in self.benchmarks):
                raise ValueError("seed racing needs at least one stage-1 seed per benchmark")
            if not race_stage2_seeds_by_bench or any(not race_stage2_seeds_by_bench[b] for b in self.benchmarks):
                raise ValueError("seed racing needs at least one stage-2 seed per benchmark")
            kept_count = race_kept_count(n, race_keep)
            if elites > kept_count:
                raise ValueError(f"elites ({elites}) must not exceed the race-kept count ({kept_count})")
            stage1_fitness = mean_share(params, seeds_by_bench)
            stage1_order = np.argsort(-stage1_fitness, kind="stable")
            kept_indices = stage1_order[:kept_count]
            kept_params = take(params, jnp.asarray(kept_indices))
            if selection == "lexicase":
                cases, widths = case_shares(kept_params, race_stage2_seeds_by_bench)
                kept_fitness = bench_mean(cases, widths)
                kept_descriptors = None
                if archive_mode == "behavior":
                    kept_descriptors = self.behavior_descriptors(kept_params, race_stage2_seeds_by_bench)
                    rng_tie, rng_pick, rng_mut, rng_arch = jax.random.split(rng, 4)
                else:
                    rng_tie, rng_pick, rng_mut = jax.random.split(rng, 3)
                    rng_arch = None
                pool, lex_cases_used, lex_distinct = _lexicase_pool(rng_tie, cases, elites)
                pool_size = len(pool)
                rest = [int(i) for i in np.argsort(-kept_fitness, kind="stable") if int(i) not in set(pool)]
                kept_order = np.asarray([*pool, *rest], dtype=np.int64)
                if archive_mode == "behavior":
                    kept_order, archive_stats = select_elites_with_stats(
                        kept_order,
                        kept_params,
                        pool_size,
                        reserve=reserve,
                        brain=self.brain,
                        n_out=self._n_out,
                        archive_mode=archive_mode,
                        descriptors=kept_descriptors,
                        rng_archive=rng_arch,
                    )
                    descriptors = np.full((n, kept_descriptors.shape[1]), np.nan)
                    descriptors[kept_indices] = kept_descriptors
            else:
                kept_fitness = mean_share(kept_params, race_stage2_seeds_by_bench)
                kept_descriptors = None
                if archive_mode == "behavior":
                    kept_descriptors = self.behavior_descriptors(kept_params, race_stage2_seeds_by_bench)
                    rng_tie, rng_pick, rng_mut, rng_arch = jax.random.split(rng, 4)
                else:
                    rng_tie, rng_pick, rng_mut = jax.random.split(rng, 3)
                    rng_arch = None
                kept_order = _rank_population(rng_tie, kept_fitness, elites)
                kept_order, archive_stats = select_elites_with_stats(
                    kept_order,
                    kept_params,
                    elites,
                    reserve=reserve,
                    brain=self.brain,
                    n_out=self._n_out,
                    archive_mode=archive_mode,
                    descriptors=kept_descriptors,
                    rng_archive=rng_arch,
                )
                if kept_descriptors is not None:
                    descriptors = np.full((n, kept_descriptors.shape[1]), np.nan)
                    descriptors[kept_indices] = kept_descriptors
            order = np.concatenate([kept_indices[kept_order], stage1_order[kept_count:]])
            fitness = stage1_fitness.copy()
            fitness[kept_indices] = kept_fitness
            stage2_fitness = np.full(n, np.nan)
            stage2_fitness[kept_indices] = kept_fitness
        best = take(params, jnp.asarray(order[:pool_size]))
        first_cfg = self.searches[self.benchmarks[0]]._arena.config
        cross_fn = crosser(self.brain, first_cfg, overlap_min=crossover_overlap) if crossover_rate > 0 else None
        kids = _make_children(
            rng_pick,
            rng_mut,
            best,
            pool_size,
            n - pool_size,
            mut_std,
            self.mutate_fn,
            crossover_fn=cross_fn,
            crossover_rate=crossover_rate,
        )
        new = jax.tree.map(lambda a, b: jnp.concatenate([a, b]), best, kids)
        return Generation(
            new,
            fitness,
            order,
            stage1_fitness,
            stage2_fitness,
            kept_indices,
            descriptors,
            archive_stats,
            lex_cases_used,
            lex_distinct,
        )


def train_seed_start(run_seed: int = 0) -> int:
    """First training seed for a new search with `run_seed`; stays inside signed int32 with SEED_OFFSET."""
    return TRAIN_SEED_START + (int(run_seed) % TRAIN_SEED_BLOCKS) * TRAIN_SEED_STRIDE


def train_seeds(start: int, count: int) -> list[int]:
    """`count` consecutive training seeds starting at `start`."""
    return list(range(start, start + count))


def parse_race_seeds(spec) -> tuple[int, int] | None:
    """Parses a `--race-seeds` value such as `"4,16"` into stage seed counts; `None`, `""`, and `"off"` mean off.

    Raises `ValueError` for anything else: seed racing is exactly two stages, each with at least one seed.
    """
    if spec is None:
        return None
    if isinstance(spec, (tuple, list)):
        parts = list(spec)
    else:
        text = str(spec).strip().lower()
        if text in ("", "off", "none"):
            return None
        parts = text.split(",")
    if len(parts) != 2:
        raise ValueError(f"--race-seeds needs two counts 'S1,S2' (for example '4,16') or 'off', not {spec!r}")
    try:
        counts = (int(str(parts[0]).strip()), int(str(parts[1]).strip()))
    except ValueError:
        raise ValueError(f"--race-seeds needs two integer counts 'S1,S2', not {spec!r}") from None
    if min(counts) < 1:
        raise ValueError(f"--race-seeds counts must each be at least 1, not {spec!r}")
    return counts


def race_kept_count(population: int, keep: int = RACE_KEEP) -> int:
    """Genomes kept after stage 1: `keep` (64 by default), or the whole population when it is smaller."""
    if population < 1:
        raise ValueError(f"population must be at least 1, not {population}")
    if keep < 1:
        raise ValueError(f"race keep must be at least 1, not {keep}")
    return min(keep, population)


def race_seed_sets(start: int, race_seeds: tuple[int, int]) -> tuple[list[int], list[int], int]:
    """`(stage1_seeds, stage2_seeds, next_start)` drawn consecutively from the training seed stream at `start`.

    The two sets are disjoint, and their union is exactly the next `S1 + S2` training seeds, so a raced run
    advances `next_train_seed` by `S1 + S2` per generation and never touches the held-out seeds `0..31`.
    """
    s1_count, s2_count = race_seeds
    if min(s1_count, s2_count) < 1:
        raise ValueError(f"race seed counts must each be at least 1, not {race_seeds!r}")
    return train_seeds(start, s1_count), train_seeds(start + s1_count, s2_count), start + s1_count + s2_count
