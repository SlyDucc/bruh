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


def _search_args(path: pathlib.Path, config_path=None) -> dict:
    """The options of the search that wrote the genome file (its config.json), or {}.

    `config_path` names the run config file explicitly (the dashboard passes the run's config.json);
    otherwise the config.json beside the genome file is used. A config file may hold the search args
    under "args" (as `es` writes it) or be the args dict itself.
    """
    source = pathlib.Path(config_path) if config_path is not None else path.parent / "config.json"
    try:
        data = json.loads(source.read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    args = data.get("args")
    return args if isinstance(args, dict) else data


def _run_overrides(args: dict) -> dict:
    """World-config overrides the search applied from its args, as in `es.__main__` (grow_overrides).

    Only arguments that were given (not None) override, and boolean flags only when set, exactly as the
    search builds the config it scores in. The run's config.json args are authoritative for a recording:
    the genome file's saved config can predate them.
    """
    overrides = {
        "GROW_HIDDEN_MAX": args.get("grow_hidden_max"),
        "GROW_INIT_CONNS": args.get("grow_init_conns"),
        "GROW_COST_SYNAPSE": args.get("grow_cost_synapse"),
        "GROW_COST_NEURON": args.get("grow_cost_neuron"),
        "GROW_COST_HORMONE": args.get("grow_cost_hormone"),
        "GROW_MUT_ADD_CONN": args.get("mut_add_conn"),
        "GROW_MUT_DEL_CONN": args.get("mut_del_conn"),
        "GROW_MUT_ADD_NEURON": args.get("mut_add_neuron"),
        "GROW_MUT_DEL_NEURON": args.get("mut_del_neuron"),
        "GROW_CROP_VISION": True if args.get("grow_crop_vision") else None,
        "GROW_HORMONES": args.get("grow_hormones"),
        "GROW_HORMONES_PHASIC": True if args.get("grow_hormones_phasic") else None,
        "GROW_STDP": True if args.get("grow_stdp") else None,
        "GROW_LIFETIME_RIGL": False if args.get("grow_no_lifetime_rigl") else None,
        "GROW_SYNAPSE_LEVELS": args.get("grow_synapse_levels"),
        "GROW_SYNAPSE_SLOTS": args.get("grow_synapse_slots"),
        "GROW_CANDIDATES": args.get("grow_candidates"),
        "GROW_RETINA": True if args.get("grow_retina") else None,
        "GROW_PREDICTIVE": True if args.get("grow_predictive") else None,
        "DEATH_PENALTY": args.get("death_penalty"),
        "MAX_ENERGY": args.get("max_energy"),
        "ALLOW_CARRY": True if args.get("allow_carry") else None,
        "CARRY_CAPACITY": args.get("carry_capacity"),
        "CARRY_MOVE_COST": args.get("carry_move_cost"),
        "REPRODUCE_THRESHOLD": args.get("reproduce_threshold"),
        "REPRODUCE_COST": args.get("reproduce_cost"),
        "SCOUT_VISION_RANGE": args.get("scout_vision_range"),
        "ASYM_CUE_POLARITY": True if args.get("asym_cue_polarity") else None,
    }
    return {k: v for k, v in overrides.items() if v is not None}


def arena_replay(
    path,
    rank: int = 0,
    benchmark: str | None = None,
    steps: int | None = None,
    group_mode: str | None = None,
    config_path=None,
) -> ArenaReplay:
    """Builds the arena for the genomes in `path` (a file from save_genomes). Raises ValueError for bad options.

    group_mode "clonal" fills the arena with copies of genome `rank`. "mixed" uses the group that contains `rank`
    when the search splits its top genomes (`--bench-top`) into random groups for the seed (`ArenaSearch._eval_mixed`).
    The defaults come from the genome file and the search's config.json.
    """
    from evolutionary_neural_networks.es.search import rows, run_only, take

    path = pathlib.Path(path)
    data = snapshot.load_genomes(path)
    args = _search_args(path, config_path)
    if len(data["brain_types"]) != 1:
        raise ValueError(f"expected genomes of one brain type, not {data['brain_types']}")
    brain = data["brain_types"][0]
    # The run's config.json args are authoritative: an explicit choice wins, then the run args, then the
    # genome file's meta. (Meta alone can name a solo control arena of the run, or be absent.)
    benchmark = benchmark or args.get("benchmark") or data["meta"].get("benchmark") or "food-v1"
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

    source_config = {**data["config"], **_run_overrides(args)}
    try:
        arena = Arena(source_config, (brain,), steps=steps, benchmark=benchmark)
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


def _growing_dims(replay) -> tuple[int, int, int]:
    """(n_in, h_max, n_out) of the replay's growing brain, from the brain object or the arena config."""
    brains = getattr(getattr(replay.arena, "net", None), "brains", {}) if replay.arena is not None else {}
    brain_obj = brains.get("growing") if isinstance(brains, dict) else None
    if brain_obj is not None and all(hasattr(brain_obj, a) for a in ("n_in", "h_max", "n_out")):
        return int(brain_obj.n_in), int(brain_obj.h_max), int(brain_obj.n_out)
    from evolutionary_neural_networks.brains.growing import DEFAULT_HIDDEN_MAX, growing_n_inputs, growing_n_outputs

    config = replay.config
    return growing_n_inputs(config), int(config.get("GROW_HIDDEN_MAX", DEFAULT_HIDDEN_MAX)), growing_n_outputs(config)


def _node_activity(hidden_brain, k: int, n_in: int):
    """Node-aligned activations [agent][node] for a growing carry: this step's inputs, then nodes.

    `GrowingBrain.apply` stores `pre = concat[x, state_prev]` as `last_pre` and the new computational
    nodes as `state`, so `concat[last_pre[:, :n_in], state]` is `[x_t, state_t]` with one entry per
    node in input, hidden, output order. Returns None when the carry does not expose that shape.
    """
    if not isinstance(hidden_brain, dict) or "state" not in hidden_brain or "last_pre" not in hidden_brain:
        return None
    state, last_pre = hidden_brain["state"][:k], hidden_brain["last_pre"][:k]
    if state.ndim != 2 or last_pre.ndim != 2 or last_pre.shape[1] - state.shape[1] != n_in:
        return None
    return jnp.concatenate([last_pre[:, :n_in], state], axis=-1).astype(jnp.float32)


def _input_sections(replay, n_in: int) -> tuple[list[str], list[str]]:
    """(subgroup, label) per growing-brain input, in `GrowingBrain.inputs` order.

    The segments are vision, energy (energy and bias), social in (heard messages and neighbour
    features), an optional predator segment, and memory (carry slot and asymmetry cues).
    """
    from evolutionary_neural_networks.brains.growing import (
        carry_enabled,
        crop_vision_enabled,
        growing_msg_channels,
        growing_view_agents,
        imitation_enabled,
        predators_enabled,
        social_enabled,
    )

    config = replay.config
    if crop_vision_enabled(config):
        vision = (2 * int(config["VISION_RANGE"]) + 1) ** 2
    else:
        side = 2 * int(config["TERRAIN_VIEW_RANGE"]) + 1
        vision = side * side
    segments: list[tuple[int, str, str]] = [(vision, "vision", "vision"), (2, "energy", "energy")]
    if social_enabled(config):
        c = growing_msg_channels(config)
        per_nbr = 4 + c + (3 if imitation_enabled(config) else 0) + (1 if carry_enabled(config) else 0)
        social = c + growing_view_agents(config) * per_nbr
        segments.append((social, "social in", "social"))
    if predators_enabled(config):
        segments.append((4, "predator", "predator"))
    memory = (3 if carry_enabled(config) else 0) + (2 if config.get("ASYM_CUE_POLARITY") else 0)
    if memory:
        segments.append((memory, "memory", "memory"))
    subgroups: list[str] = []
    labels: list[str] = []
    for size, subgroup, prefix in segments:
        for i in range(size):
            subgroups.append(subgroup)
            labels.append(f"{prefix} {i}")
    if len(labels) > vision + 1:
        labels[vision] = "energy"
        labels[vision + 1] = "bias"
    if len(subgroups) < n_in:  # an unmodelled tail: keep one label per input
        subgroups += ["input"] * (n_in - len(subgroups))
        labels += [f"input {i}" for i in range(len(labels), n_in)]
    return subgroups[:n_in], labels[:n_in]


def _output_sections(replay, n_out: int) -> tuple[list[str], list[str]]:
    """(subgroup, label) per growing-brain output, in `growing_output_logits` order."""
    from evolutionary_neural_networks.brains.growing import (
        carry_enabled,
        growing_msg_channels,
        predators_enabled,
        social_enabled,
    )

    config = replay.config
    sections: list[tuple[str, str]] = [("moves", "x_move"), ("moves", "y_move"), ("eat", "eat"), ("other", "reproduce")]
    if social_enabled(config):
        c = growing_msg_channels(config)
        sections.append(("messages", "message_other"))
        sections += [("messages", f"self_message {i}") for i in range(c)]
        sections += [("messages", f"other_message {i}") for i in range(c)]
    if predators_enabled(config):
        sections.append(("other", "hit"))
    if carry_enabled(config):
        sections.append(("other", "carry"))
    subgroups = [s for s, _ in sections]
    labels = [label for _, label in sections]
    while len(subgroups) < n_out:
        subgroups.append("other")
        labels.append(f"output {len(labels)}")
    return subgroups[:n_out], labels[:n_out]


def _brain_graph(replay, seed: int, selected: int) -> dict | None:
    """The selected agent's genome as {nodes, synapses} for the web brain panel, or None.

    Only the growing brain exposes both its wiring and node-aligned activations in its carry (see
    `_node_activity`); other brain types (for example the stateless MLP and the LSTM, whose carry is
    not node activations) get None rather than a graph their recorded activity cannot align to.
    """
    if replay.brain != "growing":
        return None
    n_in, h_max, n_out = _growing_dims(replay)
    brains = getattr(getattr(replay.arena, "net", None), "brains", {}) if replay.arena is not None else {}
    brain_obj = brains.get("growing") if isinstance(brains, dict) else None
    params = jax.tree.map(lambda x: x[selected], replay.group_of(seed)["params"]["growing"])
    host = jax.tree.map(np.asarray, jax.device_get(params))
    node_mask = np.asarray(host["node_mask"]) > 0.5
    node_mask[h_max:] = True
    in_sub, in_label = _input_sections(replay, n_in)
    out_sub, out_label = _output_sections(replay, n_out)
    nodes = [
        {"id": i, "group": "input", "subgroup": in_sub[i], "label": in_label[i], "active": True} for i in range(n_in)
    ]
    nodes += [
        {"id": n_in + j, "group": "hidden", "subgroup": "hidden", "label": f"hidden {j}", "active": bool(node_mask[j])}
        for j in range(h_max)
    ]
    nodes += [
        {
            "id": n_in + h_max + j,
            "group": "output",
            "subgroup": out_sub[j],
            "label": out_label[j],
            "active": True,
        }
        for j in range(n_out)
    ]
    synapses = []
    if brain_obj is not None and getattr(brain_obj, "slots", 0):
        syn = params["syn"] if "syn" in params else brain_obj.synapse_list(params)
        syn_host = jax.tree.map(np.asarray, jax.device_get(syn))
        unit = np.asarray(jax.device_get(brain_obj._unit(params)))
        for src, dst, on, level in zip(
            syn_host["src"], syn_host["dst"], syn_host["on"], syn_host["level0"], strict=True
        ):
            src, dst = int(src), int(dst)
            if not on or not node_mask[dst]:
                continue
            synapses.append({"from": src, "to": n_in + dst, "weight": round(float(level) * float(unit[dst]), 4)})
    else:
        from evolutionary_neural_networks.brains.hebbian import W_MAX

        conn = np.asarray(host["conn_mask"]) > 0.5
        src_ok = np.concatenate([np.ones(n_in, bool), node_mask])
        valid = conn & node_mask[:, None] & src_ok[None, :]
        if brain_obj is not None and getattr(brain_obj, "levels", 0):
            weights = np.asarray(jax.device_get(brain_obj.genome_levels(params, conn.astype(np.float32))))
            weights = weights * np.asarray(jax.device_get(brain_obj._unit(params)))[:, None]
        else:
            weights = np.clip(np.asarray(host["w0"], dtype=np.float64), -W_MAX, W_MAX) * valid
        for dst, src in np.argwhere(valid & (weights != 0)):
            synapses.append({"from": int(src), "to": n_in + int(dst), "weight": round(float(weights[dst, src]), 4)})
    return {"nodes": nodes, "synapses": synapses}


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
    config_path=None,
) -> EpisodeRecord:
    """Records one full benchmark episode of `genome_file` at `rank` on benchmark `seed` to an .npz file.

    The bench config (source world config with the run's growing overrides, benchmark, steps, and group
    mode) comes from the run's config.json args (authoritative, `config_path` or beside the genome file)
    and then the genome file, as in `arena_replay`. The default output is
    `<genome file dir>/replays/<file stem>-r<rank>-s<seed>.npz`.

    One row per step (the state after that step), in slot order for the living agents: `positions` in cell
    units ([x, y], so 0 to the map size), `energy`, `age` (the world age of each agent), `alive`,
    `last_action`, `sent_msgs` (the agent's own
    message state), `heard_msgs` (the messages it received), `food_per_cell` (terrain energy_amount flattened
    in [x][y] order), `predator_positions` in cell units, `brain_activity` (the flattened carry of the
    episode's brain, PRNG leaves excluded), `food_eaten` and, for a growing brain, `node_activity`
    ([step][stored agent][node], aligned to `brain_graph` in the info: this step's inputs then the
    computational nodes). The "info" array holds JSON metadata, including the arena ranges
    (`hear_range`, `vision_range`, `scout_vision_range`), `scout_agent` (0 when a scout rule is on,
    else null), and `brain_graph` (the selected genome's {nodes, synapses}, or null for brain types
    whose carry exposes no node activations).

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

    replay = arena_replay(
        genome_path, rank=rank, benchmark=benchmark, steps=steps, group_mode=group_mode, config_path=config_path
    )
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
    sample_carry = sample.agent_states.hidden_state_params[replay.brain]
    keep, leaves_info, width = _activity_plan(sample_carry, k)
    n_in = _growing_dims(replay)[0] if replay.brain == "growing" else 0
    node_ok = replay.brain == "growing" and _node_activity(sample_carry, k, n_in) is not None
    brain_graph = _brain_graph(replay, seed, selected) if node_ok else None
    est_bytes = replay.steps * k * width * 4
    selected_only = activity == "selected" or (activity == "auto" and est_bytes > ACTIVITY_LIMIT_BYTES)
    activity_agents = [selected] if selected_only else list(range(k))

    def extract(ws, eat):
        s = ws.agent_states
        b = ws.bot_states
        out = {
            "positions": jnp.stack([s.pos_x[:k], s.pos_y[:k]], axis=-1) / cell,
            "energy": s.energy[:k],
            "age": s.age[:k].astype(jnp.float32),
            "alive": s.alive[:k],
            "last_action": s.last_action[:k].astype(jnp.float32),
            "sent_msgs": s.self_message[:k].astype(jnp.float32),
            "heard_msgs": s.other_message[:k].astype(jnp.float32),
            "food_per_cell": ws.terrain.energy_amt.reshape(-1).astype(jnp.float32),
            "predator_positions": jnp.stack([b.pos_x, b.pos_y], axis=-1) / cell,
            "brain_activity": _flatten_activity(s.hidden_state_params[replay.brain], keep, k),
            "food_eaten": eat.astype(jnp.float32),
        }
        if node_ok:
            out["node_activity"] = _node_activity(s.hidden_state_params[replay.brain], k, n_in)
        return out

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
        "hear_range": float(config.get("HEAR_RANGE", 0.0) or 0.0),
        "vision_range": int(config.get("VISION_RANGE", 0) or 0),
        "scout_vision_range": int(config.get("SCOUT_VISION_RANGE", 0) or 0),
        "scout_agent": 0
        if (int(config.get("SCOUT_VISION_RANGE", 0) or 0) > 0 or config.get("ASYM_CUE_POLARITY"))
        else None,
        "brain_graph": brain_graph,
        "node_activity": node_ok,
        "node_count": int(host["node_activity"].shape[-1]) if node_ok else None,
    }
    if out_path is None:
        stem = genome_path.name.removesuffix(".npz")
        out_path = genome_path.parent / "replays" / f"{stem}-r{rank}-s{seed}.npz"
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "positions": host["positions"].astype(np.float32),
        "energy": host["energy"].astype(np.float32),
        "age": host["age"].astype(np.float32),
        "alive": host["alive"].astype(bool),
        "last_action": host["last_action"].astype(np.float32),
        "sent_msgs": host["sent_msgs"].astype(np.float32),
        "heard_msgs": host["heard_msgs"].astype(np.float32),
        "food_per_cell": host["food_per_cell"].astype(np.float32),
        "predator_positions": host["predator_positions"].astype(np.float32),
        "brain_activity": host["brain_activity"][:, activity_agents, :].astype(np.float32),
        "food_eaten": host["food_eaten"].astype(np.float32),
        "info": np.array(json.dumps(info)),
    }
    if node_ok:
        arrays["node_activity"] = host["node_activity"][:, activity_agents, :].astype(np.float32)
    np.savez_compressed(out_path, **arrays)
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
    p.add_argument("--config", default=None, help="run config.json (default: config.json beside the genome)")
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
            config_path=args.config,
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
