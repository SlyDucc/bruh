"""Genetic operators, selection ranking, and training-seed streams for arena ES."""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.actions import mask_actions

VAL_SEED_START = 100_000  # progress scores during a search; held-out benchmark seeds are 0..bench_seeds-1
TRAIN_SEED_START = 1_000_000  # arena keys are SEED_OFFSET + seed; disjoint from benchmark and validation seeds
TRAIN_SEED_STRIDE = 1_000_000  # disjoint training-seed block per --seed
TRAIN_SEED_BLOCKS = 2_000  # fits inside signed int32 together with SEED_OFFSET
RACE_KEEP = 64  # two-stage seed racing: genomes kept from stage 1 for re-scoring on stage-2 seeds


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


def select_elites(
    order: np.ndarray, params, elites: int, reserve: int = 0, brain: str = "", n_out: int = 4
) -> np.ndarray:
    """Reorders fitness-ranked `order` so the first `elites` entries are the selected parents.

    Light NEAT speciation (`brain == "growing"` and `reserve > 0`): keeps the top `elites - reserve` genomes by
    fitness, then fills up to `reserve` slots with the highest-fitness remaining genomes whose structural
    signature `(active_hidden, active_conns // 4)` is not yet represented among the chosen elites. Remaining
    non-elite indices follow in fitness order so the returned array is always a full permutation of `order`.
    """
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


@dataclasses.dataclass
class Generation:
    params: dict  # the new population, elites first, in fitness order
    fitness: np.ndarray  # final fitness in population order (stage-2 scores for raced genomes)
    order: np.ndarray  # the indexes of that population, best first
    stage1_fitness: np.ndarray | None = None  # raced generations only: stage-1 mean fitness, population order
    stage2_fitness: np.ndarray | None = None  # raced generations only: stage-2 mean fitness (NaN outside the kept set)
    kept_indices: np.ndarray | None = None  # raced generations only: stage-1 survivors, in stage-1 rank order


def _flat_order(rng, fitness, params, elites, reserve, brain, n_out):
    rng_tie, rng_pick, rng_mut = jax.random.split(rng, 3)
    order = _rank_population(rng_tie, fitness, elites)
    order = select_elites(order, params, elites, reserve=reserve, brain=brain, n_out=n_out)
    return order, rng_pick, rng_mut


def _race_order(score_fn, rng, params, seeds, stage2_seeds, elites, reserve, brain, n_out, race_keep):
    n = rows(params)
    kept_count = race_kept_count(n, race_keep)
    if elites > kept_count:
        raise ValueError(f"elites ({elites}) must not exceed the race-kept count ({kept_count})")
    stage1_fitness = score_fn(params, seeds)
    stage1_order = np.argsort(-stage1_fitness, kind="stable")
    kept_indices = stage1_order[:kept_count]
    kept_params = take(params, jnp.asarray(kept_indices))
    kept_fitness = score_fn(kept_params, stage2_seeds)
    rng_tie, rng_pick, rng_mut = jax.random.split(rng, 3)
    kept_order = _rank_population(rng_tie, kept_fitness, elites)
    kept_order = select_elites(kept_order, kept_params, elites, reserve=reserve, brain=brain, n_out=n_out)
    order = np.concatenate([kept_indices[kept_order], stage1_order[kept_count:]])
    fitness = stage1_fitness.copy()
    fitness[kept_indices] = kept_fitness
    stage2_fitness = np.full(n, np.nan)
    stage2_fitness[kept_indices] = kept_fitness
    return order, fitness, stage1_fitness, stage2_fitness, kept_indices, rng_pick, rng_mut


def _next_generation(
    rng_pick,
    rng_mut,
    params,
    order,
    fitness,
    elites,
    mut_std,
    mutate_fn,
    cross_fn,
    crossover_rate,
    stage1_fitness,
    stage2_fitness,
    kept_indices,
):
    best = take(params, jnp.asarray(order[:elites]))
    kids = _make_children(
        rng_pick,
        rng_mut,
        best,
        elites,
        rows(params) - elites,
        mut_std,
        mutate_fn,
        crossover_fn=cross_fn,
        crossover_rate=crossover_rate,
    )
    new = jax.tree.map(lambda a, b: jnp.concatenate([a, b]), best, kids)
    return Generation(new, fitness, order, stage1_fitness, stage2_fitness, kept_indices)
