"""One benchmark arena episode with evolved genomes, for the world viewer.

    python -m evolutionary_neural_networks.viewer --arena runs/<run>/genomes-best.npz [--arena-rank 0] [--arena-seed 0]

An evolution search (`evolutionary_neural_networks.es`) saves genomes, not worlds. This module builds the
arena that the search scored them in (the benchmark in the genome file, with the options of the search) and puts
a group of the genomes into it, as `Arena._run_group` does. Arena seed s uses the same random key as benchmark
seed s, and the same group: copies of one genome (group mode "clonal"), or the group of the top genomes that
the search draws for that seed ("mixed"). So the viewer shows the episode that the benchmark scored.
The arena world steps with `World.step`; the benchmark can use a faster step function that gives the same result.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks import snapshot
from evolutionary_neural_networks.bench.arena import SEED_OFFSET, STEPS, Arena


@dataclasses.dataclass
class ArenaReplay:
    config: dict  # the arena config
    world: object  # JaxLife World
    brain_types: tuple[str, ...]
    benchmark: str
    steps: int  # the length of a benchmark episode
    group_mode: str
    ranks_of: Callable[[int], list[int]]  # arena seed -> the genome (rank in the file) of each living agent
    make_state: Callable[[int], object]  # arena seed -> the world state at the start of the episode
    group_of: Callable[[int], object]  # arena seed -> the genomes of the living agents, agent index first


def _search_args(path: pathlib.Path) -> dict:
    """The options of the search that wrote the genome file (its config.json), or {}."""
    try:
        data = json.loads((path.parent / "config.json").read_text())
    except (OSError, ValueError):
        return {}
    args = data.get("args") if isinstance(data, dict) else None
    return args if isinstance(args, dict) else {}


def arena_replay(
    path,
    rank: int = 0,
    benchmark: str | None = None,
    steps: int | None = None,
    group_mode: str | None = None,
) -> ArenaReplay:
    """Builds the arena for the genomes in `path` (a file from save_genomes). Raises ValueError for bad options.

    group_mode "clonal" fills the arena with copies of genome `rank`. "mixed" uses the group that contains `rank`
    when the search splits its top genomes (`--bench-top`) into random groups for the seed (`ArenaSearch._eval_mixed`).
    The defaults come from the genome file and the search's config.json.
    """
    from evolutionary_neural_networks.es.search import rows, run_only, take

    path = pathlib.Path(path)
    data = snapshot.load_genomes(path)
    args = _search_args(path)
    if len(data["brain_types"]) != 1:
        raise ValueError(f"expected genomes of one brain type, not {data['brain_types']}")
    brain = data["brain_types"][0]
    benchmark = benchmark or data["meta"].get("benchmark") or args.get("benchmark") or "food-v1"
    benchmark = benchmark.split(",")[0].strip()  # a search on several benchmarks: show the first
    steps = int(steps or args.get("steps") or STEPS)
    group_mode = group_mode or args.get("group_mode") or "clonal"
    if group_mode not in ("clonal", "mixed"):
        raise ValueError(f"group_mode must be 'clonal' or 'mixed', not {group_mode!r}")

    params = data["genome_params"]["params"][brain]
    if brain == "growing":
        from evolutionary_neural_networks.brains.growing import upgrade_genome

        params = upgrade_genome(params)
    count = rows(params)
    if not isinstance(rank, int) or isinstance(rank, bool) or not 0 <= rank < count:
        raise ValueError(f"rank must be from 0 to {count - 1}")

    try:
        arena = Arena(data["config"], (brain,), steps=steps, benchmark=benchmark)
    except KeyError as e:
        raise ValueError(f"unknown benchmark {benchmark!r}") from e
    run_only(arena.net, brain)  # as in the search: every living agent has this type
    k = arena.num_alive
    top = min(int(args.get("bench_top") or count), count)  # the genomes that the search scores in groups
    if group_mode == "mixed" and k > 1 and rank >= top:
        raise ValueError(f"the search scored only its top {top} genomes in mixed groups; choose a rank below {top}")
    template = arena.template(jax.random.PRNGKey(0))

    def ranks_of(seed: int) -> list[int]:
        if group_mode == "clonal" or k == 1:
            return [rank] * k
        perm = np.random.default_rng(int(seed) + SEED_OFFSET).permutation(top)
        groups = np.resize(perm, -(-top // k) * k).reshape(-1, k)  # the tail group is padded as in the search
        return [int(r) for r in next(g for g in groups if rank in g)]

    def group_of(seed: int):
        genomes = [arena.genome(brain, template, {brain: take(params, r)}) for r in ranks_of(seed)]
        return jax.tree.map(lambda *xs: jnp.stack(xs), *genomes)

    config = arena.config
    world = arena.world

    @jax.jit
    def init(key, group):
        # The same start as the slow path of Arena._run_group.
        ws = world.initialize(key)
        a = ws.agent_states
        n = a.alive.shape[0]
        alive = jnp.arange(n) < k
        idx = jnp.minimum(jnp.arange(n), k - 1)
        a = a.replace(
            alive=alive,
            energy=jnp.where(alive, config["INITIAL_ENERGY"], 0.0),
            genome_params=jax.tree.map(lambda x: x[idx], group),
        )
        ws = ws.replace(agent_states=a, t=jnp.int32(ws.t))
        # Strongly typed leaves, so the viewer's compiled chunk does not compile again after one step.
        return jax.tree.map(lambda x: jax.lax.convert_element_type(jnp.asarray(x), jnp.asarray(x).dtype), ws)

    def make_state(seed: int):
        return init(jax.random.PRNGKey(SEED_OFFSET + int(seed)), group_of(seed))

    return ArenaReplay(
        config=config,
        world=world,
        brain_types=arena.names,
        benchmark=benchmark,
        steps=steps,
        group_mode=group_mode,
        ranks_of=ranks_of,
        make_state=make_state,
        group_of=group_of,
    )
