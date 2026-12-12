"""Truncation-selection arena searches scoring genomes by food eaten."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.bench.arena import BENCHMARK, SEED_OFFSET, STEPS, Arena, food_spawned
from evolutionary_neural_networks.es.openai_es import (
    RACE_KEEP,
    Generation,
    _flat_order,
    _make_children,
    _next_generation,
    _race_order,
    crosser,
    mutator,
    rows,
    run_only,
    take,
)


def _make_food_fns(arena, brain, brain_type, others, k_alive, pen, steps_f):
    if k_alive == 1:

        def food_of(params, key):
            genome = {"type": brain_type, "params": {**others, brain: params}}
            return arena._run_one(genome, key)[0]

        def train_of(params, key):
            genome = {"type": brain_type, "params": {**others, brain: params}}
            res = arena._run_one(genome, key)
            return res[0] - pen * (1.0 - res[1] / steps_f)

        food_group = None
        train_food_group = None
    else:

        def food_of(params, key):
            genome = {"type": brain_type, "params": {**others, brain: params}}
            group = jax.tree.map(lambda x: jnp.broadcast_to(x, (k_alive, *jnp.shape(x))), genome)
            return arena._run_group(group, key)[0].mean()

        def train_of(params, key):
            genome = {"type": brain_type, "params": {**others, brain: params}}
            group = jax.tree.map(lambda x: jnp.broadcast_to(x, (k_alive, *jnp.shape(x))), genome)
            f, al, _ = arena._run_group(group, key)
            return (f - pen * (1.0 - al / steps_f)).mean()

        def food_of_group(group_params, key):
            bt = jnp.broadcast_to(brain_type, (k_alive,))
            oth = jax.tree.map(lambda x: jnp.broadcast_to(x, (k_alive, *jnp.shape(x))), others)
            group = {"type": bt, "params": {**oth, brain: group_params}}
            return arena._run_group(group, key)[0]

        def train_of_group(group_params, key):
            bt = jnp.broadcast_to(brain_type, (k_alive,))
            oth = jax.tree.map(lambda x: jnp.broadcast_to(x, (k_alive, *jnp.shape(x))), others)
            group = {"type": bt, "params": {**oth, brain: group_params}}
            f, al, _ = arena._run_group(group, key)
            return f - pen * (1.0 - al / steps_f).mean()

        food_group = jax.jit(jax.vmap(food_of_group))
        train_food_group = jax.jit(jax.vmap(train_of_group)) if pen > 0.0 else food_group

    food = jax.jit(jax.vmap(food_of))
    train_food = jax.jit(jax.vmap(train_of)) if pen > 0.0 else food
    return food, train_food, food_group, train_food_group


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
        food, train_food, food_group, train_food_group = _make_food_fns(
            self._arena, brain, brain_type, others, k_alive, pen, steps_f
        )
        self._food_group = food_group
        self._train_food_group = train_food_group
        self._food = food
        self._train_food = train_food
        self._fresh = jax.jit(jax.vmap(lambda k: self._arena.template(k)["params"][brain]))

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
    ) -> Generation:
        """Scores the population on `seeds`, then makes the next one: the elites and their mutated children.

        With `race_stage2_seeds`, `seeds` are stage-1 seeds: score all on them, re-score the top
        `race_kept_count(n, race_keep)` on the stage-2 seeds, and select (elites and reserve) from those.
        Without it, the scoring, ranking and RNG use are exactly the flat one-stage search.
        """
        n = rows(params)
        if not 0 < elites <= n:
            raise ValueError(f"elites must be from 1 to the population size {n}, not {elites}")
        if race_stage2_seeds is None:
            fitness = self.train_scores(params, seeds).mean(axis=1)
            order, rng_pick, rng_mut = _flat_order(rng, fitness, params, elites, reserve, self.brain, self._n_out)
            stage1_fitness = stage2_fitness = kept_indices = None
        else:
            if not seeds or not race_stage2_seeds:
                raise ValueError("seed racing needs at least one stage-1 seed and one stage-2 seed")
            order, fitness, stage1_fitness, stage2_fitness, kept_indices, rng_pick, rng_mut = _race_order(
                lambda p, s: self.train_scores(p, s).mean(axis=1),
                rng,
                params,
                seeds,
                race_stage2_seeds,
                elites,
                reserve,
                self.brain,
                self._n_out,
                race_keep,
            )
        cross_fn = (
            crosser(self.brain, self._arena.config, overlap_min=crossover_overlap) if crossover_rate > 0 else None
        )
        return _next_generation(
            rng_pick,
            rng_mut,
            params,
            order,
            fitness,
            elites,
            mut_std,
            self.mutate_fn,
            cross_fn,
            crossover_rate,
            stage1_fitness,
            stage2_fitness,
            kept_indices,
        )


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

    def _mean_share(self, params, seeds_map):
        shares = []
        for b in self.benchmarks:
            f = self.searches[b].train_scores(params, seeds_map[b]).mean(axis=1)
            sp = self.spawned[b]
            shares.append(f / sp if sp > 0 else np.zeros_like(f))
        return np.mean(shares, axis=0)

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
    ) -> Generation:
        """Scores the population across all training benchmarks using mean food_share, then selects and mutates.

        With `race_stage2_seeds_by_bench`, `seeds_by_bench` are the stage-1 seeds per benchmark: the kept
        genomes are re-scored per benchmark on the stage-2 seeds, and selection uses those stage-2 shares.
        """
        n = rows(params)
        if not 0 < elites <= n:
            raise ValueError(f"elites must be from 1 to the population size {n}, not {elites}")
        if race_stage2_seeds_by_bench is None:
            fitness = self._mean_share(params, seeds_by_bench)
            order, rng_pick, rng_mut = _flat_order(rng, fitness, params, elites, reserve, self.brain, self._n_out)
            stage1_fitness = stage2_fitness = kept_indices = None
        else:
            if not seeds_by_bench or any(not seeds_by_bench[b] for b in self.benchmarks):
                raise ValueError("seed racing needs at least one stage-1 seed per benchmark")
            if not race_stage2_seeds_by_bench or any(not race_stage2_seeds_by_bench[b] for b in self.benchmarks):
                raise ValueError("seed racing needs at least one stage-2 seed per benchmark")
            order, fitness, stage1_fitness, stage2_fitness, kept_indices, rng_pick, rng_mut = _race_order(
                self._mean_share,
                rng,
                params,
                seeds_by_bench,
                race_stage2_seeds_by_bench,
                elites,
                reserve,
                self.brain,
                self._n_out,
                race_keep,
            )
        best = take(params, jnp.asarray(order[:elites]))
        first_cfg = self.searches[self.benchmarks[0]]._arena.config
        cross_fn = crosser(self.brain, first_cfg, overlap_min=crossover_overlap) if crossover_rate > 0 else None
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
        return Generation(new, fitness, order, stage1_fitness, stage2_fitness, kept_indices)
