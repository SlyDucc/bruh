"""Argument parsing and source-population loading for ES searches."""

from __future__ import annotations

import argparse

import numpy as np

_DESCRIPTION = """Evolve genomes by direct selection in an arena benchmark (es/search.py).

    python -m evolutionary_neural_networks.es --genomes runs/best-mem-mut01-s2-1M/genomes.npz --generations 300
    python -m evolutionary_neural_networks.es --snapshot runs/X/snapshots/step01000000.pkl
    python -m evolutionary_neural_networks.es                       # fresh Hebbian genomes in the food world

Each generation scores every genome alone in the arena on --seeds new training seeds, keeps the --elites best,
and fills the population with their mutated children. Every --bench-every generations, the --bench-top best
genomes get validation scores on held-out validation seeds, and the elites go to <out>/genomes.npz (read it with
snapshot.load_genomes, or start a new search from it). At the end of the search, the final --bench-top genomes
are scored once on the benchmark seeds 0..bench_seeds-1. <out>/log.jsonl has one row for each generation.
"""


def _add_source_args(p) -> None:
    src = p.add_mutually_exclusive_group()
    src.add_argument("--genomes", default=None, help="start from a genome file (.npz) from the benchmark or a search")
    src.add_argument("--snapshot", default=None, help="start from the living agents of a population snapshot (.pkl)")
    p.add_argument("--brain", default="hebbian", help="the brain type to evolve")
    p.add_argument(
        "--benchmark",
        default="food-v1",
        help="arena or comma-separated list for mixed training (food/patch/water/cue/cue-mild/cue-rand/flip)",
    )
    p.add_argument(
        "--held-out",
        default=None,
        help="optional extra held-out arena scored once at the end on seeds 0..bench_seeds-1",
    )


def _add_run_args(p) -> None:
    p.add_argument("--population", type=int, default=256, help="genomes in each generation")
    p.add_argument("--elites", type=int, default=32, help="best genomes kept unchanged as the parents")
    p.add_argument("--seeds", type=int, default=8, help="training seeds for each genome in each generation")
    p.add_argument(
        "--race-seeds",
        default=None,
        help="two-stage seed racing 'S1,S2' (for example '4,16'): score every genome on S1 seeds, "
        "keep the top 64, then rescore them on S2 seeds and select elites from those scores; "
        "default off (also 'off'); stage seeds come from the training seed stream",
    )
    p.add_argument("--generations", type=int, default=200)
    p.add_argument("--mut-std", type=float, default=None, help="mutation size (default: the source MUTATION_STD)")
    p.add_argument("--steps", type=int, default=400, help="steps in each arena")
    p.add_argument("--batch", type=int, default=2048, help="arenas run in parallel")
    p.add_argument("--bench-every", type=int, default=10, help="score the best genomes on validation seeds this often")
    p.add_argument("--bench-seeds", type=int, default=32, help="validation seeds and final benchmark seeds")
    p.add_argument("--bench-top", type=int, default=8, help="best genomes (by fitness) scored on val/benchmark seeds")
    p.add_argument("--seed", type=int, default=0, help="random seed for selection, mutation, and training arenas")
    p.add_argument("--out", default=None, help="run directory (default: runs/es-<time>)")


def _add_grow_cost_args(p) -> None:
    p.add_argument("--grow-hidden-max", type=int, default=None, help="growing brain: max hidden neuron slots")
    p.add_argument("--grow-init-conns", type=int, default=None, help="growing brain: initial active connections")
    p.add_argument("--grow-cost-synapse", type=float, default=None, help="growing brain: energy cost per synapse/step")
    p.add_argument("--grow-cost-neuron", type=float, default=None, help="growing brain: energy cost per hidden/step")
    p.add_argument(
        "--grow-cost-hormone", type=float, default=None, help="growing brain: energy cost per active hormone weight"
    )
    p.add_argument("--mut-add-conn", type=float, default=None, help="growing brain: add-connection rate per child")
    p.add_argument("--mut-del-conn", type=float, default=None, help="growing brain: delete-connection rate per child")
    p.add_argument("--mut-add-neuron", type=float, default=None, help="growing brain: add-neuron split rate per child")
    p.add_argument("--mut-del-neuron", type=float, default=None, help="growing brain: delete-neuron rate per child")


def _add_grow_brain_args(p) -> None:
    p.add_argument(
        "--grow-crop-vision",
        action="store_true",
        default=False,
        help="growing brain: when VISION_RANGE > 0, crop grid inputs to the active (2R+1)^2 patch",
    )
    p.add_argument(
        "--grow-hormones",
        type=int,
        default=None,
        help="growing brain: number of unlabeled evolved slow hormone channels (ADR 0006, 0 = off)",
    )
    p.add_argument(
        "--grow-hormones-phasic",
        action="store_true",
        default=False,
        help="growing brain: expose phasic surprise (release - tonic) hormone receptors alongside tonic channels",
    )
    p.add_argument(
        "--grow-stdp",
        action="store_true",
        default=False,
        help="growing brain: add evolved local differential Hebbian / STDP (post_t - post_{t-1}) * pre_j trace term",
    )
    p.add_argument(
        "--grow-no-lifetime-rigl",
        action="store_true",
        default=False,
        help="growing brain: no synapse sprouting or pruning during life (wiring fixed at birth, about 2x faster)",
    )


def _add_grow_synapse_args(p) -> None:
    p.add_argument(
        "--grow-synapse-levels",
        type=int,
        default=None,
        help="growing brain: K > 0 makes each weight a whole level in [-K, K] times a per-neuron unit (needs "
        "--grow-no-lifetime-rigl or --grow-synapse-slots)",
    )
    p.add_argument(
        "--grow-synapse-slots",
        type=int,
        default=None,
        help="growing brain: S > 0 keeps up to S synapses in a list instead of the full matrix (needs "
        "--grow-synapse-levels)",
    )
    p.add_argument(
        "--grow-candidates",
        type=int,
        default=None,
        help="growing brain: candidate connections a synapse-list brain scores at a time for lifetime growth",
    )
    p.add_argument(
        "--grow-retina",
        action="store_true",
        default=False,
        help="growing brain: enable 4-weight evolved translation-invariant plastic retinal filter across grid cells",
    )
    p.add_argument(
        "--grow-predictive",
        action="store_true",
        default=False,
        help="growing brain: enable ADR 0004 local predictive coding (P/Q loop alignment + homeostasis)",
    )
    p.add_argument(
        "--speciate-reserve",
        type=int,
        default=None,
        help="growing brain: elite slots reserved for novel structure (default: 4 for growing, 0 otherwise)",
    )


def _add_es_rule_args(p) -> None:
    p.add_argument(
        "--group-mode",
        choices=("clonal", "mixed"),
        default="clonal",
        help="multi-agent arena mode: clonal (Stage A, r=1, mean group food) or mixed (Stage B, r=0, individual food)",
    )
    p.add_argument(
        "--crossover-rate",
        type=float,
        default=0.0,
        help="fraction of children produced via sexual crossover between two elites before mutation (0 = asexual)",
    )
    p.add_argument(
        "--crossover-overlap",
        type=float,
        default=0.3,
        help="growing brain: minimum Jaccard connection-mask overlap for sexual crossover (else asexual fallback)",
    )


def _add_world_rule_args(p) -> None:
    p.add_argument(
        "--death-penalty",
        type=float,
        default=None,
        help="world rule: energy penalty on every surviving agent per peer death (triggers negative M(t) shock; 0 off)",
    )
    p.add_argument(
        "--death-fitness-penalty",
        type=float,
        default=0.0,
        help="ES fitness penalty * group survival shortfall (1 - steps_alive / steps) to reward keeping all alive",
    )
    p.add_argument(
        "--max-energy",
        type=float,
        default=None,
        help="world rule: maximum agent energy cap (0 uncapped; >= reproduce_threshold when set)",
    )
    p.add_argument(
        "--allow-carry",
        action="store_true",
        default=False,
        help="world rule: enable 1 per-agent item storage slot (pickup/drop via push logit)",
    )
    p.add_argument(
        "--carry-capacity",
        type=float,
        default=None,
        help="with --allow-carry: max food energy held in one storage slot (default 32)",
    )
    p.add_argument(
        "--carry-move-cost",
        type=float,
        default=None,
        help="with --allow-carry: extra movement energy cost per axis while carrying an item (default 0.1)",
    )


def _add_repro_rule_args(p) -> None:
    p.add_argument(
        "--reproduce-threshold",
        type=float,
        default=None,
        help="world rule: minimum energy to reproduce in open-world rollouts",
    )
    p.add_argument(
        "--reproduce-cost",
        type=float,
        default=None,
        help="world rule: energy paid by parent on reproduction in open-world rollouts",
    )
    p.add_argument(
        "--scout-vision-range",
        type=int,
        default=None,
        help="world rule: wider vision radius in cells for slot 0 scout while peers use VISION_RANGE (0 off)",
    )
    p.add_argument(
        "--asym-cue-polarity",
        action="store_true",
        default=False,
        help="world rule: give slot 0 private polarity sensing (+1/-1) while peers see 0 (information asymmetry)",
    )


def build_parser() -> argparse.ArgumentParser:
    """The search's argument parser, built without parsing (the dashboard reads its schema)."""
    p = argparse.ArgumentParser(description=_DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    _add_source_args(p)
    _add_run_args(p)
    _add_grow_cost_args(p)
    _add_grow_brain_args(p)
    _add_grow_synapse_args(p)
    _add_es_rule_args(p)
    _add_world_rule_args(p)
    _add_repro_rule_args(p)
    return p


def parse_args(argv=None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def initial_population(args, search, rng):
    """(params with --population rows, source description). Source genomes come first, unchanged."""
    import jax
    import jax.numpy as jnp

    from evolutionary_neural_networks.es.search import rows, take

    if args.genomes or args.snapshot:
        params = source_params(args)
        m = rows(params)
        idx = jnp.arange(args.population) % m
        start = take(params, idx)
        noise = jax.vmap(search.mutate_fn, in_axes=(0, 0, None))(
            jax.random.split(rng, args.population), start, args.mut_std
        )
        keep = jnp.arange(args.population) < m
        pop = jax.tree.map(lambda a, b: jnp.where(keep.reshape(-1, *[1] * (a.ndim - 1)), a, b), start, noise)
        return pop, {"genomes" if args.genomes else "snapshot": args.genomes or args.snapshot, "count": int(m)}
    return search.fresh(rng, args.population), {"fresh": args.brain}


def resume_state(args) -> tuple[int, int]:
    """(first_generation, first_train_seed) for a new or continued search.

    Uses `meta["next_train_seed"]` when continuing a search so changing `--seeds` never reuses training seeds,
    and takes at least `train_seed_start(args.seed)` so branching with a new `--seed` gets a disjoint block.
    """
    from evolutionary_neural_networks.es.search import train_seed_start

    base = train_seed_start(args.seed)
    if not args.genomes:
        return 0, base
    from evolutionary_neural_networks import snapshot

    meta = snapshot.load_genomes(args.genomes)["meta"]
    if "search" not in meta or "generation" not in meta:
        return 0, base
    gen = int(meta["generation"]) + 1
    if "next_train_seed" in meta:
        return gen, max(base, int(meta["next_train_seed"]))
    return gen, base + gen * args.seeds  # genome files from before next_train_seed was saved


def first_generation(args) -> int:
    """0, or after the last generation of the search that wrote --genomes, so a continued search uses new seeds."""
    return resume_state(args)[0]


def source_config(args) -> dict:
    from evolutionary_neural_networks import snapshot

    if args.genomes:
        return snapshot.load_genomes(args.genomes)["config"]
    if args.snapshot:
        return snapshot.load(args.snapshot)["config"]
    from evolutionary_neural_networks.world.config import food_world_config

    return food_world_config(num_agents=64, map_size=64)


def source_params(args):
    """The genomes of --brain in the source, with the genome index first."""
    from evolutionary_neural_networks import snapshot

    if args.genomes:
        data = snapshot.load_genomes(args.genomes)
        genome, alive = data["genome_params"], None
    else:
        data = snapshot.load(args.snapshot)
        a = data["world_state"].agent_states
        genome, alive = a.genome_params, np.asarray(a.alive)
    if args.brain not in data["brain_types"]:
        raise ValueError(f"the source has no {args.brain} genomes (types: {data['brain_types']})")
    pick = np.asarray(genome["type"]) == data["brain_types"].index(args.brain)
    if alive is not None:
        pick &= alive
    if not pick.any():
        raise ValueError(f"the source has no living {args.brain} agents")
    idx = np.flatnonzero(pick)
    import jax

    return jax.tree.map(lambda x: np.asarray(x)[idx], genome["params"][args.brain])
