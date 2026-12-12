"""Scores a population in an arena benchmark, for the benchmark command and the trainer.

Primary scores are food eaten and `food_share` (food eaten / edible food spawned in the arena). Neither depends
on a reference brain. Reference brains (`random`, `still`, `greedy`, `forager`) are reported for context; the
older greedy-normalized `skill` is kept (deprecated) only so old logs stay comparable.
"""

from __future__ import annotations

import time

import jax
import numpy as np

from evolutionary_neural_networks.bench.arena import (
    BENCHMARK,
    BENCHMARKS,
    REFERENCE_BRAINS,
    SEED_OFFSET,
    STEPS,
    Arena,
    food_spawned,
)

METRICS = ("food", "steps_alive", "food_first_half", "food_second_half", "final_energy")


def summarize(values: np.ndarray) -> dict:
    """Mean, standard deviation, and a normal 95% confidence interval of the mean."""
    n = len(values)
    mean = float(values.mean()) if n else float("nan")
    std = float(values.std(ddof=1)) if n > 1 else 0.0
    half = 1.96 * std / np.sqrt(n) if n > 1 else 0.0
    return {"mean": mean, "std": std, "ci95": [mean - half, mean + half], "n": n}


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    """a - b on the same seeds (both arrays: one value per seed)."""
    return summarize(a - b)


def pick_agents(world_state, brain_types, per_type: int, rng: np.random.Generator) -> dict[str, list[int]]:
    """Indexes of up to `per_type` living agents of each brain type, chosen at random."""
    a = world_state.agent_states
    alive = np.asarray(a.alive)
    types = np.asarray(a.genome_params["type"])
    picked = {}
    for t, name in enumerate(brain_types):
        idx = np.flatnonzero(alive & (types == t))
        picked[name] = sorted(rng.choice(idx, size=min(per_type, len(idx)), replace=False).tolist())
    return picked


class Scorer:
    def __init__(
        self,
        source_config: dict,
        source_types: tuple[str, ...],
        seeds: int = 32,
        steps: int = STEPS,
        agents_per_type: int = 16,
        batch: int = 64,
        benchmark: str = BENCHMARK,
    ):
        """Raises ValueError if the source world is not the food world or the benchmark is unknown."""
        self.source_types = tuple(source_types)
        self.benchmark = benchmark
        self.arena = Arena(source_config, self.source_types, steps=steps, benchmark=benchmark)
        self.seeds = list(range(seeds))
        self.steps = steps
        self.agents_per_type = agents_per_type
        self.batch = batch
        self._references: dict | None = None

    def _table(self, genomes: list) -> dict[str, np.ndarray]:
        """{metric: values with shape (genomes, seeds)}."""
        res = self.arena.run(genomes, self.seeds, batch=self.batch)
        return {m: getattr(res, m).reshape(len(genomes), len(self.seeds)) for m in METRICS}

    @staticmethod
    def _by_group(table: dict[str, np.ndarray], groups: list[str]) -> dict[str, dict[str, np.ndarray]]:
        """{group: {metric: per-seed values}}; a group's value on a seed is the mean over its genomes."""
        out = {}
        for name in dict.fromkeys(groups):
            rows = [k for k, g in enumerate(groups) if g == name]
            out[name] = {m: table[m][rows].mean(axis=0) for m in METRICS}
        return out

    def references(self) -> dict[str, dict[str, np.ndarray]]:
        if self._references is None:
            template = self.arena.template(jax.random.PRNGKey(0))
            genomes = [self.arena.genome(ref, template) for ref in REFERENCE_BRAINS]
            self._references = self._by_group(self._table(genomes), list(REFERENCE_BRAINS))
        return self._references

    def _collect_genomes(self, world_state, rng: np.random.Generator):
        """The agents to score as (picked slots by type, genome trees, type per genome)."""
        if world_state is not None:
            picked = pick_agents(world_state, self.source_types, self.agents_per_type, rng)
            params_of = world_state.agent_states.genome_params["params"]
        else:
            picked = {name: list(range(self.agents_per_type)) for name in self.source_types}
            params_of = None
        genomes, groups = [], []
        for name in self.source_types:
            for i in picked[name]:
                template = self.arena.template(jax.random.PRNGKey(10_000 + len(genomes)))
                params = None if params_of is None else jax.tree.map(lambda x, i=i: x[i], params_of)
                genomes.append(self.arena.genome(name, template, params))
                groups.append(name)
        return picked, genomes, groups

    def score(self, world_state=None, rng: np.random.Generator | None = None) -> dict:
        """Scores up to agents_per_type living agents of each type from `world_state` (a mixed population).

        Without a world state, scores fresh genomes of each type. Returns the benchmark results: the
        settings, the agents scored, the mean food and skill of each agent ("per_agent", with its world slot),
        and for each group (brain types, then the reference brains) the summaries of each metric, the skill,
        and the paired differences to random and greedy.
        """
        t0 = time.perf_counter()
        rng = rng if rng is not None else np.random.default_rng(0)
        picked, genomes, groups = self._collect_genomes(world_state, rng)
        table = self._table(genomes) if genomes else None
        per_seed = {**self.references(), **(self._by_group(table, groups) if genomes else {})}
        order = [n for n in self.source_types if n in per_seed] + [r for r in REFERENCE_BRAINS if r in per_seed]

        spawned = food_spawned(self.arena.config, self.steps)
        rand, greedy = per_seed["random"]["food"], per_seed["greedy"]["food"]
        span = greedy.mean() - rand.mean()
        per_agent = []  # each scored agent alone, for picking the best genomes
        slots = [i for name in self.source_types for i in picked[name]]
        for k, (name, slot) in enumerate(zip(groups, slots, strict=True)):
            food = float(table["food"][k].mean())
            share = float(food / spawned) if spawned > 0 else 0.0
            skill = float((food - rand.mean()) / span) if span > 0 else None  # deprecated: greedy-normalized
            per_agent.append({"slot": int(slot), "type": name, "food": food, "food_share": share, "skill": skill})
        out_groups = {}
        for name in order:
            vals = per_seed[name]
            entry = {m: summarize(vals[m]) for m in METRICS}
            entry["food_share"] = summarize(vals["food"] / spawned) if spawned > 0 else summarize(vals["food"] * 0.0)
            entry["skill"] = float((vals["food"].mean() - rand.mean()) / span) if span > 0 else None  # deprecated
            entry["food_vs_random"] = paired(vals["food"], rand)
            entry["food_vs_greedy"] = paired(vals["food"], greedy)
            entry["food_vs_forager"] = paired(vals["food"], per_seed["forager"]["food"])
            # A reference brain that is also a population type falls back to the reference run if that
            # type has died out; the numbers are the same (no parameters), and it counts as one genome.
            entry["agents"] = groups.count(name) or 1
            out_groups[name] = entry
        return {
            "benchmark": self.benchmark,
            "arena": BENCHMARKS[self.benchmark],
            "steps": self.steps,
            "food_spawned": spawned,
            "skill_deprecated": True,
            "seeds": [SEED_OFFSET + s for s in self.seeds],
            "agents": picked,
            "per_agent": per_agent,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "groups": out_groups,
        }


def format_table(groups: dict) -> str:
    lines = [
        f"{'brain':<8} {'agents':>6} {'food':>14} {'share':>7} {'alive steps':>12} {'skill*':>7}  food 1st->2nd half"
    ]
    for name, e in groups.items():
        f, a = e["food"], e["steps_alive"]
        share = "-" if "food_share" not in e else f"{100.0 * e['food_share']['mean']:5.1f}%"
        skill = "-" if e["skill"] is None else f"{e['skill']:.2f}"
        halves = f"{e['food_first_half']['mean']:.1f} -> {e['food_second_half']['mean']:.1f}"
        lines.append(f"{name:<8} {e['agents']:>6} {f['mean']:>7.1f} ±{f['ci95'][1] - f['mean']:<5.1f} "
                     f"{share:>7} {a['mean']:>12.0f} {skill:>7}  {halves}")  # fmt: skip
    lines.append("(*skill is deprecated greedy-normalized score; use food, share, and forager)")
    return "\n".join(lines)
