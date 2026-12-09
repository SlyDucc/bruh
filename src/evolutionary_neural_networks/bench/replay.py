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

import argparse
import dataclasses
import json
import pathlib
import sys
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
    arena: object = None  # the Arena that built this replay (the benchmark scoring object)
    brain: str = ""  # the one brain type of the genomes in the file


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
        arena=arena,
        brain=brain,
    )


# ----- Recording one episode to an .npz file (ADR 0008 section 5) -----

ACTIVITY_LIMIT_BYTES = 20 * 1024 * 1024  # above this, store brain activity for the selected agent only
ACTIVITY_MODES = ("auto", "all", "selected")
MAX_REPLAY_SEED = 2**31 - 1


@dataclasses.dataclass
class EpisodeRecord:
    path: pathlib.Path
    steps: int
    agents: int
    food_per_agent: np.ndarray  # total food eaten by each living agent, in slot order
    activity_selected_only: bool
    info: dict  # the JSON metadata stored in the file's "info" array


def _check_int(name: str, value, low: int, high: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
        raise ValueError(f"{name} must be a whole number from {low} to {high}")
    return value


def _activity_plan(hidden_brain, k: int):
    """(keep leaf indexes, per-agent leaf shapes) for one agent's brain carry.

    Leaves are flattened in pytree order, skipping uint32 PRNG keys (not activity). Bool and int leaves
    (masks and counters) become float32 in the recording.
    """
    keep, leaves_info, width = [], [], 0
    for i, (path, leaf) in enumerate(jax.tree.flatten_with_path(hidden_brain)[0]):
        leaf = np.asarray(leaf)
        if leaf.dtype == np.uint32:
            continue
        keep.append(i)
        width += int(np.prod(leaf.shape[1:], dtype=np.int64)) if leaf.ndim > 1 else 1
        label = "/".join(str(getattr(p, "key", getattr(p, "idx", p))) for p in path)
        leaves_info.append({"path": label, "shape": [int(d) for d in leaf.shape[1:]]})
    return keep, leaves_info, width


def _flatten_activity(hidden_brain, keep: list[int], k: int):
    leaves = jax.tree.leaves(hidden_brain)
    parts = [leaves[i][:k].reshape(k, -1).astype(jnp.float32) for i in keep]
    if not parts:
        return jnp.zeros((k, 0), jnp.float32)
    return jnp.concatenate(parts, axis=-1)


def record_episode(
    genome_file,
    rank: int = 0,
    seed: int = 0,
    *,
    out_path=None,
    benchmark: str | None = None,
    steps: int | None = None,
    group_mode: str | None = None,
    activity: str = "auto",
    selected_agent: int | None = None,
) -> EpisodeRecord:
    """Records one full benchmark episode of `genome_file` at `rank` on benchmark `seed` to an .npz file.

    The bench config (source world config, benchmark, steps, and group mode) comes from the genome file and
    the search's config.json, as in `arena_replay`. The default output is
    `<genome file dir>/replays/<file stem>-r<rank>-s<seed>.npz`.

    One row per step (the state after that step), in slot order for the living agents: `positions` in cell
    units ([x, y], so 0 to the map size), `energy`, `alive`, `last_action`, `sent_msgs` (the agent's own
    message state), `heard_msgs` (the messages it received), `food_per_cell` (terrain energy_amount flattened
    in [x][y] order), `predator_positions` in cell units, `brain_activity` (the flattened carry of the
    episode's brain, PRNG leaves excluded) and `food_eaten`. The "info" array holds JSON metadata.

    The episode steps with the same code path as benchmark scoring (`Arena._run_group`, fast step when the
    arena has one, otherwise `World.step`), so the food totals match the benchmark score for the same seed.

    `activity` is "auto" (all agents, or the selected agent only when the estimated activity would exceed
    20 MB), "all", or "selected". The selected agent is `selected_agent` if given, else the first slot whose
    genome rank is `rank`, else slot 0.
    """
    rank = _check_int("rank", rank, 0, 2**31 - 1)
    seed = _check_int("seed", seed, 0, MAX_REPLAY_SEED)
    if activity not in ACTIVITY_MODES:
        raise ValueError(f"activity must be one of {ACTIVITY_MODES}, not {activity!r}")
    genome_path = pathlib.Path(genome_file)
    if not genome_path.is_file():
        raise ValueError(f"no genome file {genome_path}")

    replay = arena_replay(genome_path, rank=rank, benchmark=benchmark, steps=steps, group_mode=group_mode)
    arena = replay.arena
    world = replay.world
    config = replay.config
    k = int(arena.num_alive)
    ranks = replay.ranks_of(seed)
    if selected_agent is None:
        selected = ranks.index(rank) if rank in ranks else 0
    else:
        selected = _check_int("selected_agent", selected_agent, 0, k - 1)
    cell = float(config["CELL_SIZE"])
    map_size = int(config["MAP_SIZE"])

    sample = replay.make_state(seed)
    keep, leaves_info, width = _activity_plan(sample.agent_states.hidden_state_params[replay.brain], k)
    est_bytes = replay.steps * k * width * 4
    selected_only = activity == "selected" or (activity == "auto" and est_bytes > ACTIVITY_LIMIT_BYTES)
    activity_agents = [selected] if selected_only else list(range(k))

    def extract(ws, eat):
        s = ws.agent_states
        b = ws.bot_states
        return {
            "positions": jnp.stack([s.pos_x[:k], s.pos_y[:k]], axis=-1) / cell,
            "energy": s.energy[:k],
            "alive": s.alive[:k],
            "last_action": s.last_action[:k].astype(jnp.float32),
            "sent_msgs": s.self_message[:k].astype(jnp.float32),
            "heard_msgs": s.other_message[:k].astype(jnp.float32),
            "food_per_cell": ws.terrain.energy_amt.reshape(-1).astype(jnp.float32),
            "predator_positions": jnp.stack([b.pos_x, b.pos_y], axis=-1) / cell,
            "brain_activity": _flatten_activity(s.hidden_state_params[replay.brain], keep, k),
            "food_eaten": eat.astype(jnp.float32),
        }

    if arena._step_fast is not None:
        group = jax.vmap(arena._prepare)(replay.group_of(seed))

        @jax.jit
        def run_fast(ws0, grp):
            def body(ws, _):
                ws, eat = arena._step_fast(ws, grp)
                return ws, extract(ws, eat)

            _, traj = jax.lax.scan(body, ws0, None, replay.steps)
            return traj

        ws0 = world.initialize(jax.random.PRNGKey(SEED_OFFSET + seed))
        a = ws0.agent_states
        n = a.alive.shape[0]
        alive = jnp.arange(n) < k
        a = a.replace(alive=alive, energy=jnp.where(alive, config["INITIAL_ENERGY"], 0.0), genome_params=None)
        ws0 = ws0.replace(agent_states=a, t=jnp.int32(ws0.t))
        traj = run_fast(ws0, group)
    else:

        @jax.jit
        def run_slow(ws0):
            def body(ws, _):
                ws, metrics = world.step(ws, None)
                return ws, extract(ws, metrics["eat_gain"][:k])

            _, traj = jax.lax.scan(body, ws0, None, replay.steps)
            return traj

        traj = run_slow(replay.make_state(seed))

    host = {name: np.asarray(value) for name, value in jax.device_get(traj).items()}
    food_per_agent = host["food_eaten"].sum(axis=0).astype(np.float64)
    info = {
        "format": 1,
        "genome_file": genome_path.name,
        "rank": rank,
        "seed": seed,
        "benchmark": replay.benchmark,
        "brain": replay.brain,
        "group_mode": replay.group_mode,
        "ranks": ranks,
        "steps": replay.steps,
        "agents": k,
        "map": [map_size, map_size],
        "cell_size": cell,
        "channels": int(host["sent_msgs"].shape[-1]) if host["sent_msgs"].ndim == 3 else 0,
        "selected_agent": selected,
        "activity_selected_only": selected_only,
        "activity_agents": activity_agents,
        "activity_width": width,
        "activity_leaves": leaves_info,
    }
    if out_path is None:
        stem = genome_path.name.removesuffix(".npz")
        out_path = genome_path.parent / "replays" / f"{stem}-r{rank}-s{seed}.npz"
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        positions=host["positions"].astype(np.float32),
        energy=host["energy"].astype(np.float32),
        alive=host["alive"].astype(bool),
        last_action=host["last_action"].astype(np.float32),
        sent_msgs=host["sent_msgs"].astype(np.float32),
        heard_msgs=host["heard_msgs"].astype(np.float32),
        food_per_cell=host["food_per_cell"].astype(np.float32),
        predator_positions=host["predator_positions"].astype(np.float32),
        brain_activity=host["brain_activity"][:, activity_agents, :].astype(np.float32),
        food_eaten=host["food_eaten"].astype(np.float32),
        info=np.array(json.dumps(info)),
    )
    return EpisodeRecord(
        path=out_path,
        steps=replay.steps,
        agents=k,
        food_per_agent=food_per_agent,
        activity_selected_only=selected_only,
        info=info,
    )


def main(argv: list[str] | None = None) -> int:
    """Records one episode in a child process: --genome FILE --rank N --seed S [--out PATH] [--steps N]."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--genome", required=True, help="genome file of an evolution search run")
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="output .npz path (default: <genome dir>/replays/...)")
    p.add_argument("--benchmark", default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--group-mode", default=None)
    p.add_argument("--activity", default="auto", choices=ACTIVITY_MODES)
    args = p.parse_args(argv)
    try:
        rec = record_episode(
            args.genome,
            rank=args.rank,
            seed=args.seed,
            out_path=args.out,
            benchmark=args.benchmark,
            steps=args.steps,
            group_mode=args.group_mode,
            activity=args.activity,
        )
    except (ValueError, OSError) as e:
        print(e, file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "path": str(rec.path),
                "steps": rec.steps,
                "agents": rec.agents,
                "food_per_agent": [float(x) for x in rec.food_per_agent],
                "activity_selected_only": rec.activity_selected_only,
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
