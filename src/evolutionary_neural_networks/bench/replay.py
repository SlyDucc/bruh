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
    rank: int = 0  # the genome rank in its file that this replay is built around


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
        rank=int(rank),
    )


# ----- recording and branches (ADR 0008 sections 5-6, slice 1) -----
#
# A *recording* is {"meta": JSON-able dict, "arrays": {key: np.ndarray}}. State arrays have one row per
# step, row t = the world state at step t after any edits at t and before the step to t+1, so a recording
# of `steps` steps has steps+1 rows. `eat_gain` has one row per transition (row t is the step from t to
# t+1). A branch re-runs the parent episode from step 0 with the parent seed to the branch start (the
# prefix is therefore the parent recording, bit for bit), re-keys the world RNG with the branch seed,
# applies ablation switches and edits, and then steps to the end. The same (parent, start, seed, edits)
# always gives the same arrays: world.step is seeded by the state RNG and edits never draw randomness.

STATE_KEYS = ("pos_x", "pos_y", "energy", "alive", "age", "self_message", "other_message", "last_action", "food")
ARRAY_KEYS = STATE_KEYS + ("eat_gain", "bot_pos_x", "bot_pos_y")
_CONFIG_KEYS = (
    "MAP_SIZE",
    "CELL_SIZE",
    "FOOD_MAX_PER_CELL",
    "FOOD_AMOUNT",
    "WATER_BODIES",
    "INITIAL_ENERGY",
    "MESSAGE_SIZE",
    "FOOD_SPAWN_PER_STEP",
    "FOOD_DECAY",
    "MESSAGE_COST",
)


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _row(ws, messages: str = "off") -> dict:
    """One recorded step: the per-agent arrays of `ws` as numpy (heard messages follow the ablation mode)."""
    a = ws.agent_states
    heard = np.asarray(a.other_message)
    if messages == "zero":
        heard = np.zeros_like(heard)
    elif messages == "shuffle":
        heard = np.roll(heard, 1, axis=0) if heard.shape[0] > 1 else heard
    bots = ws.bot_states
    return {
        "pos_x": np.asarray(a.pos_x, np.float32),
        "pos_y": np.asarray(a.pos_y, np.float32),
        "energy": np.asarray(a.energy, np.float32),
        "alive": np.asarray(a.alive, np.float32),
        "age": np.asarray(a.age, np.float32),
        "self_message": np.asarray(a.self_message, np.float32),
        "other_message": heard.astype(np.float32),
        "last_action": np.asarray(a.last_action, np.float32),
        "food": np.asarray(ws.terrain.energy_amt, np.float32),
        "bot_pos_x": np.asarray(bots.pos_x, np.float32) if bots.pos_x.shape else np.zeros(0, np.float32),
        "bot_pos_y": np.asarray(bots.pos_y, np.float32) if bots.pos_y.shape else np.zeros(0, np.float32),
    }


def _stack(rows: list[dict]) -> dict:
    return {k: np.stack([r[k] for r in rows]) if rows else np.zeros((0,)) for k in rows[0]}


def _arena_flags(config: dict) -> dict:
    """The arena feature flags the editor gates its tools on, from the recorded config."""
    return {
        "FOOD_CUES": bool(config.get("FOOD_CUES", False)),
        "FOOD_PATCHES": bool(int(config.get("FOOD_PATCHES", 0) or 0) > 0),
        "PREDATORS": bool(int(config.get("PREDATORS", 0) or 0) > 0),
    }


def _arena_rules(config: dict, cue_polarity=None) -> dict:
    """The current per-step rule values (bench/edits.py RULE_CHANGE_KEYS) when they are
    determinable: the spawn/decay/message values come from the config, and the cue
    polarity only from the initial state's bits (it is drawn per episode, not configured).
    """
    rules = {}
    if cue_polarity in (1, -1, 1.0, -1.0):
        rules["cue_polarity"] = int(cue_polarity)
    if "FOOD_SPAWN_PER_STEP" in config:
        rules["food_spawn_rate"] = int(config["FOOD_SPAWN_PER_STEP"])
    if "FOOD_DECAY" in config:
        rules["food_decay"] = float(config["FOOD_DECAY"])
    if "MESSAGE_COST" in config:
        rules["message_cost"] = float(config["MESSAGE_COST"])
    return rules


def _patch_centers_of(state, config: dict) -> list:
    """The active patch centres of a world state, in cell units (bits row 0)."""
    k = int(config.get("FOOD_PATCHES", 0) or 0)
    if k <= 0:
        return []
    bits = state.base_terrain.bits
    return [[int(bits[0, 2 * i]), int(bits[0, 2 * i + 1])] for i in range(_active_patch_count(bits, k))]


def _meta_of(replay: ArenaReplay, seed: int, steps: int) -> dict:
    return _jsonable(
        {
            "benchmark": replay.benchmark,
            "rank": int(getattr(replay, "rank", 0) or 0),
            "steps": int(steps),
            "seed": int(seed),
            "group_mode": replay.group_mode,
            "brain_types": list(replay.brain_types),
            "ranks": [int(r) for r in replay.ranks_of(seed)],
            "config": {k: replay.config[k] for k in _CONFIG_KEYS if k in replay.config},
            "flags": _arena_flags(replay.config),
            "rules": _arena_rules(replay.config),
        }
    )


def record_replay(replay: ArenaReplay, seed: int, steps: int | None = None) -> dict:
    """Records one full episode of `replay` at `seed` (the episode the benchmark scores for that seed).

    Steps the world with ``world.step`` from ``replay.make_state(seed)``, as the viewer does; the summed
    ``eat_gain`` is the food the benchmark scores for the seed (see tests/python/test_es.py).
    """
    steps = int(replay.steps if steps is None else steps)
    if steps < 0:
        raise ValueError(f"steps must be 0 or more, not {steps}")
    ws = replay.make_state(int(seed))
    rows, eats = [], []
    for _ in range(steps):
        rows.append(_row(ws))
        ws, metrics = replay.world.step(ws, None)
        eats.append(np.asarray(metrics["eat_gain"], np.float32))
    rows.append(_row(ws))
    arrays = _stack(rows)
    arrays["eat_gain"] = np.stack(eats) if eats else np.zeros((0, rows[0]["alive"].shape[0]), np.float32)
    return {"meta": _meta_of(replay, int(seed), steps), "arrays": arrays}


def save_replay(path, recording: dict) -> pathlib.Path:
    """Writes a recording (meta as one JSON string plus the arrays) to an .npz file, like save_genomes."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, meta=np.array(json.dumps(recording["meta"])), **recording["arrays"])
    tmp.replace(path)
    return path


def load_replay(path) -> dict:
    """Reads a recording written by save_replay: {"meta", "arrays"}."""
    with np.load(pathlib.Path(path), allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        arrays = {k: z[k] for k in z.files if k != "meta"}
    return {"meta": meta, "arrays": arrays}


def _ablate_genome_tree(params, brain_types: tuple[str, ...], *, hormones_off: bool, plasticity_off: bool):
    """The batched genome_params tree with growing hormones / plasticity switched off (no-op for other brains)."""
    if "growing" not in brain_types or not isinstance(params, dict) or "params" not in params:
        return params
    from evolutionary_neural_networks.brains import growing

    sub = params["params"].get("growing")
    if sub is None:
        return params
    if hormones_off:
        sub = growing.hormones_off(sub)
    if plasticity_off:
        sub = growing.learning_off(sub)
    return {**params, "params": {**params["params"], "growing": sub}}


def _wrap_messages(world, config: dict, brain_types: tuple[str, ...], mode: str):
    """Wraps collect_obs so received messages are zeroed or shuffled (as experiments/ablate_social.py does).

    Returns a restore function. "shuffle" permutes the received other-messages across agents by a cyclic
    shift derived deterministically from the world RNG re-keyed with the step (``fold_in(rng, t)``), so the
    same (seed, step) always gives the same permutation and the multiset of messages is preserved; the
    neighbours' sent-message segment in ``obs.agents`` is rolled by the same shift. ``AgentState.to_obs``
    lays out ``obs.self`` as [log energy, log age, pos, last_action, id, self_message, other_message], so
    the received segment starts at ``other_off``; in ``obs.agents`` rows each visible agent's sent
    (self_message) segment starts at ``self_off``.
    """
    if mode in ("off", None):
        return lambda: None
    if "growing" in brain_types and config.get("GROW_SOCIAL"):
        from evolutionary_neural_networks.brains.growing import growing_msg_channels

        channels = growing_msg_channels(config)
    else:
        channels = int(config["MESSAGE_SIZE"])
    self_off = 4 + int(config["ACTION_REP_SIZE"]) + int(config["ID_SIZE"])
    other_off = self_off + int(config["MESSAGE_SIZE"])
    orig = world.agent.collect_obs

    def wrapped(own_state, own_idx, world_state):
        obs, infos = orig(own_state, own_idx, world_state)
        if mode == "zero":
            self_obs = obs.self.at[other_off : other_off + channels].set(0.0)
            agents = obs.agents.at[:, self_off:other_off].set(0.0)
            seen = (jnp.exp(agents[:, 0]) - 1e-4) > 1e-3
            agents = agents.at[:, 2].set(jnp.where(seen, agents[:, 2], 0.0))
            agents = agents.at[:, 3].set(jnp.where(seen, agents[:, 3], 0.0))
        else:  # shuffle: permute the received messages across agents, deterministically per seed/step
            received = getattr(getattr(world_state, "agent_states", None), "other_message", None)
            rng = getattr(world_state, "rng", None)
            if rng is None:
                rng = jax.random.PRNGKey(0)
            key = jax.random.fold_in(rng, getattr(world_state, "t", 0))
            if received is not None and received.shape[0] > 1:
                shift = 1 + jax.random.randint(key, (), 0, int(received.shape[0]) - 1)
                shuffled = jnp.roll(received, shift, axis=0)[own_idx, :channels]
                self_obs = obs.self.at[other_off : other_off + channels].set(shuffled)
            elif channels > 1:
                shift = 1 + jax.random.randint(key, (), 0, channels - 1)
                seg = jnp.roll(obs.self[other_off : other_off + channels], shift)
                self_obs = obs.self.at[other_off : other_off + channels].set(seg)
            else:
                shift = 1
                self_obs = obs.self
            if obs.agents.shape[0] > 1:
                rolled = jnp.roll(obs.agents[:, self_off:other_off], shift, axis=0)
                agents = obs.agents.at[:, self_off:other_off].set(rolled)
            else:
                agents = obs.agents
        return dataclasses.replace(obs, **{"self": self_obs, "agents": agents}), infos

    world.agent.collect_obs = wrapped

    def restore() -> None:
        world.agent.collect_obs = orig

    return restore


def _parent_and_seed(source, replay, parent_seed):
    """(ArenaReplay, parent seed, steps, meta) for run_branch; arrays alone cannot rebuild a world state."""
    meta = source.get("meta") if isinstance(source, dict) else None
    if isinstance(source, ArenaReplay):
        if parent_seed is None:
            raise ValueError("run_branch from an ArenaReplay needs parent_seed= (the seed the parent episode ran at)")
        return source, int(parent_seed), int(source.steps), _meta_of(source, int(parent_seed), int(source.steps))
    if replay is not None:
        seed = parent_seed if parent_seed is not None else (meta or {}).get("seed")
        if seed is None:
            raise ValueError("run_branch needs the parent seed (parent_seed= or the recording meta 'seed')")
        steps = int((meta or {}).get("steps", replay.steps))
        return replay, int(seed), steps, _meta_of(replay, int(seed), steps)
    raise ValueError(
        "a recording (arrays/.npz) cannot rebuild the world state a branch steps from; "
        "pass the ArenaReplay as replay= (the dashboard child process rebuilds it from the genome file)"
    )


def _branch_switches(branch_config) -> dict:
    switches = {"messages": "off", "hormones_off": False, "plasticity_off": False}
    for k in switches:
        if branch_config and k in branch_config:
            switches[k] = branch_config[k]
    if switches["messages"] not in ("off", "zero", "shuffle"):
        raise ValueError(f"messages must be 'off', 'zero' or 'shuffle', not {switches['messages']!r}")
    for k in ("hormones_off", "plasticity_off"):
        switches[k] = bool(switches[k])
    return switches


def _clean_edits(edits, config, start_step: int, steps: int) -> list[dict]:
    """Validated edits with a step each, sorted by step (stable within one step)."""
    from evolutionary_neural_networks.bench.edits import validate_edit

    clean = []
    for e in edits or ():
        e = validate_edit(e, config)
        step = int(e.get("step", start_step))
        if step < start_step:
            raise ValueError(f"edit at step {step} is before the branch start {start_step}")
        if step > steps:
            raise ValueError(f"edit at step {step} is after the episode end {steps}")
        clean.append({**e, "step": step})
    clean.sort(key=lambda e: e["step"])
    return clean


def _food_map(world):
    """The RandomFood map object of a JaxLife world (``world.terrain.terrain``), or None."""
    return getattr(getattr(world, "terrain", None), "terrain", None)


def _active_patch_count(bits, config_k: int) -> int:
    """Active patch centers: ``bits[1, 1]`` is 0 = config count, -1 = none, > 0 = that many."""
    stored = float(bits[1, 1])
    return int(config_k) if stored == 0.0 else max(0, int(stored)) if stored > 0 else 0


def _sync_patch_count(arena_replay: ArenaReplay, ws) -> None:
    """Points the food map at the patch count the state carries (patch_add/patch_delete edits)."""
    fmap = _food_map(arena_replay.world)
    if fmap is None or not hasattr(fmap, "patches"):
        return
    fmap.patches = _active_patch_count(ws.base_terrain.bits, int(arena_replay.config.get("FOOD_PATCHES", 0) or 0))


def terrain_of_state(ws, config: dict | None = None) -> dict:
    """The saveable terrain of a world state: food, poison cue gains, water cells, patch centers."""
    from evolutionary_neural_networks.world.config import WATER_MOVE_COST

    k = int((config or {}).get("FOOD_PATCHES", 0) or 0)
    bits = ws.base_terrain.bits
    centers = [[int(bits[0, 2 * i]), int(bits[0, 2 * i + 1])] for i in range(_active_patch_count(bits, k))]
    return {
        "food": np.asarray(ws.terrain.energy_amt, np.float32),
        "poison": np.asarray(ws.terrain.energy_gain, np.float32),
        "water": np.asarray(ws.terrain.move_cost >= WATER_MOVE_COST),
        "patch_centers": centers,
    }


def apply_terrain(ws, terrain: dict, config: dict):
    """A world state with its terrain replaced by a saved map's (food, poison, water, patch centers).

    Food on water is dropped and food is clamped to ``FOOD_MAX_PER_CELL``; land costs 1 (the food
    worlds' land cost). ``patch_centers`` may be omitted to keep the state's own centers.
    """
    from evolutionary_neural_networks.world.config import WATER_MOVE_COST

    size = int(config["MAP_SIZE"])
    max_per_cell = float(config.get("FOOD_MAX_PER_CELL", 64.0))

    def cells_of(key):
        arr = np.asarray(terrain[key])
        if arr.shape != (size, size):
            raise ValueError(f"saved map '{key}' must be {size} x {size}, not {arr.shape}")
        return arr

    water = jnp.asarray(cells_of("water").astype(bool))
    energy = jnp.where(water, 0.0, jnp.clip(jnp.asarray(cells_of("food"), np.float32), 0.0, max_per_cell))
    gain = jnp.where(water, 0.0, jnp.asarray(cells_of("poison"), np.float32))
    move = jnp.where(water, WATER_MOVE_COST, 1.0)
    out = ws.replace(terrain=ws.terrain.replace(energy_amt=energy, energy_gain=gain, move_cost=move))
    centers = terrain.get("patch_centers")
    if centers is not None:
        centers = [[int(x), int(y)] for x, y in centers]
        if len(centers) > size // 2:
            raise ValueError(f"saved map has {len(centers)} patch centers; at most {size // 2} fit on a {size} map")
        for x, y in centers:
            if not (0 <= x < size and 0 <= y < size):
                raise ValueError(f"patch center [{x}, {y}] is outside the {size} x {size} map")
        bits = out.base_terrain.bits
        for i, (x, y) in enumerate(centers):
            bits = bits.at[0, 2 * i].set(float(x)).at[0, 2 * i + 1].set(float(y))
        bits = bits.at[1, 0].set(1.0).at[1, 1].set(float(len(centers)) if centers else -1.0)
        out = out.replace(base_terrain=out.base_terrain.replace(bits=bits))
    return out


def _run_episode(
    arena_replay: ArenaReplay,
    ws,
    steps: int,
    clean: list[dict],
    *,
    start_step: int,
    parent_seed: int,
    seed: int,
    rekey: bool,
    branch_config,
    base_meta: dict,
    stop_at: int | None = None,
):
    """Runs an episode from `ws`, applying edits; returns (recording, final state).

    The recording has steps+1 rows (fewer when `stop_at` stops the run at that step, whose state is the
    final one). Slice-2 behaviour on top of slice 1: `rules` edits set the per-step values the step
    function reads (food spawn rate and decay on the food map, message cost in the shared config dict,
    cue polarity through ``bench.edits``); a state that gains water cells turns on the water rules for
    this run only; patch add/delete edits re-point the food map at the state's patch count. Every
    mutation of the shared world/config/map objects is restored before returning, so the ArenaReplay
    is unchanged by a branch.
    """
    from evolutionary_neural_networks.bench.edits import apply_edit
    from evolutionary_neural_networks.world.config import WATER_MOVE_COST
    from evolutionary_neural_networks.world.setup import water_blocks_movement

    config = arena_replay.config
    world = arena_replay.world
    fmap = _food_map(world)
    switches = _branch_switches(branch_config)
    by_step: dict[int, list[dict]] = {}
    for e in clean:
        by_step.setdefault(e["step"], []).append(e)
    group = arena_replay.group_of(parent_seed)
    ranks = arena_replay.ranks_of(parent_seed)

    def with_genome(edit: dict) -> dict:
        if edit["kind"] != "agent_add":
            return edit
        rank = int(edit["rank"])
        if rank not in ranks:
            raise ValueError(
                f"agent_add rank {rank} is not in the parent group {ranks} for seed {parent_seed} "
                "(only clonal/mixed parent groups are supported in slice 1)"
            )
        genome = jax.tree.map(lambda x: x[ranks.index(rank)], group)
        if switches["hormones_off"] or switches["plasticity_off"]:
            ablated = _ablate_genome_tree(
                genome,
                arena_replay.brain_types,
                hormones_off=switches["hormones_off"],
                plasticity_off=switches["plasticity_off"],
            )
            genome = {**genome, "params": ablated["params"]}
        out = dict(edit)
        out["genome"] = genome
        return out

    missing = object()
    config_dicts = [config]
    for extra in (getattr(world, "config", None), getattr(getattr(world, "agent", None), "config", None)):
        if isinstance(extra, dict) and all(extra is not d for d in config_dicts):
            config_dicts.append(extra)
    config_keys = ("MESSAGE_COST", "WATER_BODIES", "FOOD_SPAWN_PER_STEP", "FOOD_DECAY")
    saved_config = [{k: d.get(k, missing) for k in config_keys} for d in config_dicts]
    saved_map_config = (
        {k: fmap.config.get(k, missing) for k in ("FOOD_SPAWN_PER_STEP", "FOOD_DECAY")}
        if fmap is not None and hasattr(fmap, "config")
        else {}
    )
    saved_map = {a: getattr(fmap, a) for a in ("decay", "lakes", "patches") if fmap is not None and hasattr(fmap, a)}
    saved_act = world.agent.act
    orig_water_bodies = int(config.get("WATER_BODIES", 0) or 0)
    water_active = orig_water_bodies > 0 or bool(saved_map.get("lakes"))
    modified = {"rules": False, "changes": {}}

    def set_config(key, value) -> None:
        for d in config_dicts:
            d[key] = value

    def apply_rules(state, edit: dict):
        for key, value in edit["changes"].items():
            if key == "cue_polarity":
                state = apply_edit(state, {"kind": "rules", "changes": {"cue_polarity": value}}, config)
            elif key == "food_spawn_rate":
                if fmap is None or not hasattr(fmap, "config"):
                    raise ValueError("food_spawn_rate needs a RandomFood map (this world has none)")
                fmap.config["FOOD_SPAWN_PER_STEP"] = int(value)
                set_config("FOOD_SPAWN_PER_STEP", int(value))
            elif key == "food_decay":
                if fmap is None or not hasattr(fmap, "decay"):
                    raise ValueError("food_decay needs a RandomFood map (this world has none)")
                fmap.decay = float(value)
                if hasattr(fmap, "config"):
                    fmap.config["FOOD_DECAY"] = float(value)
                set_config("FOOD_DECAY", float(value))
            elif key == "message_cost":
                set_config("MESSAGE_COST", float(value))
            modified["changes"][key] = value
        modified["rules"] = True
        return state

    def ensure_water(state) -> None:
        nonlocal water_active
        if water_active or not bool(jnp.any(state.terrain.move_cost >= WATER_MOVE_COST)):
            return
        if fmap is not None and hasattr(fmap, "lakes"):
            fmap.lakes = max(1, int(fmap.lakes or 0))
        set_config("WATER_BODIES", max(1, orig_water_bodies))
        water_blocks_movement(world.agent, config)
        water_active = True
        modified["rules"] = True
        modified["changes"]["water_bodies"] = int(config.get("WATER_BODIES", 1))

    rows, eats = [], []

    # The messages wrap is installed at start_step (like the hormones/plasticity ablation below), so the
    # prefix before start_step steps exactly as the parent episode did; installing it here, before the
    # loop, would leak the ablation into the prefix.
    def restore():
        return None

    try:
        for t in range(steps + 1):
            if t == start_step:
                restore = _wrap_messages(world, config, arena_replay.brain_types, switches["messages"])
                if rekey:
                    ws = ws.replace(rng=jax.random.PRNGKey(seed))
                if switches["hormones_off"] or switches["plasticity_off"]:
                    a = ws.agent_states
                    ws = ws.replace(
                        agent_states=a.replace(
                            genome_params=_ablate_genome_tree(
                                a.genome_params,
                                arena_replay.brain_types,
                                hormones_off=switches["hormones_off"],
                                plasticity_off=switches["plasticity_off"],
                            )
                        )
                    )
            for edit in by_step.get(t, ()):
                if edit["kind"] == "ablation":
                    new_mode = edit.get("messages")
                    if new_mode is not None and new_mode != switches["messages"]:
                        restore()
                        switches["messages"] = new_mode
                        restore = _wrap_messages(world, config, arena_replay.brain_types, new_mode)
                    if edit.get("hormones") or edit.get("plasticity"):
                        switches["hormones_off"] = switches["hormones_off"] or bool(edit.get("hormones"))
                        switches["plasticity_off"] = switches["plasticity_off"] or bool(edit.get("plasticity"))
                        a = ws.agent_states
                        ws = ws.replace(
                            agent_states=a.replace(
                                genome_params=_ablate_genome_tree(
                                    a.genome_params,
                                    arena_replay.brain_types,
                                    hormones_off=bool(edit.get("hormones")),
                                    plasticity_off=bool(edit.get("plasticity")),
                                )
                            )
                        )
                    continue
                if edit["kind"] == "rules":
                    ws = apply_rules(ws, edit)
                    continue
                ws = apply_edit(ws, with_genome(edit), config)
            rows.append(_row(ws, switches["messages"] if t >= start_step else "off"))
            if stop_at is not None and t == stop_at:
                break
            if t < steps:
                _sync_patch_count(arena_replay, ws)
                ensure_water(ws)
                ws, metrics = world.step(ws, None)
                eats.append(np.asarray(metrics["eat_gain"], np.float32))
    finally:
        restore()
        world.agent.act = saved_act
        for d, saved in zip(config_dicts, saved_config, strict=True):
            for k, v in saved.items():
                if v is missing:
                    d.pop(k, None)
                else:
                    d[k] = v
        if fmap is not None and hasattr(fmap, "config"):
            for k, v in saved_map_config.items():
                if v is missing:
                    fmap.config.pop(k, None)
                else:
                    fmap.config[k] = v
        for attr, v in saved_map.items():
            setattr(fmap, attr, v)
    arrays = _stack(rows)
    arrays["eat_gain"] = np.stack(eats) if eats else np.zeros((0, rows[0]["alive"].shape[0]), np.float32)
    meta = {
        **base_meta,
        "parent_seed": int(parent_seed),
        "start_step": start_step,
        "seed": int(seed),
        "branch_seed": int(seed),
        "edits": clean,
        "branch_config": dict(switches),
        "modified_rules": bool(modified["rules"]),
        # Current rule values: the parent arena values with this branch's changes on top
        # (the changes themselves stay in edits). A branch that changed no rule keeps the
        # parent values, so the editor panel can show them.
        "rules": {**(base_meta.get("rules") or {}), **modified["changes"]},
    }
    return {"meta": meta, "arrays": arrays}, ws


def run_branch(
    source, start_step: int, seed: int, edits=(), *, parent_seed=None, replay=None, branch_config=None
) -> dict:
    """Runs a branch of a recorded episode: same recording shape as record_replay, with edits.

    `source` is an ArenaReplay, or a recording dict / .npz path together with `replay=` (the ArenaReplay
    of the parent episode) and its seed in the recording meta. The prefix before `start_step` is the parent
    episode (re-run from `parent_seed`); at `start_step` the world RNG is re-keyed with `seed`, the branch
    config and ablation switches take effect, and the edits at each step apply before that step is recorded
    and stepped. Edits before `start_step` are an error. `branch_config` may set ``messages``
    ("off"/"zero"/"shuffle"), ``hormones_off`` and ``plasticity_off`` (bools); ablation edits update the
    same switches at their step. An agent_add rank must be in the parent group for the parent seed.
    Slice-2 edits (poison, water, land, patches, predators, rules) apply through ``bench.edits``; a
    branch that paints water or changes a rule records ``modified_rules`` true in its meta.
    """
    arena_replay, parent_seed, steps, base_meta = _parent_and_seed(source, replay, parent_seed)
    start_step = int(start_step)
    if not 0 <= start_step <= steps:
        raise ValueError(f"start_step must be from 0 to {steps}, not {start_step}")
    seed = int(seed)
    clean = _clean_edits(edits, arena_replay.config, start_step, steps)
    ws = arena_replay.make_state(parent_seed)
    recording, _ = _run_episode(
        arena_replay,
        ws,
        steps,
        clean,
        start_step=start_step,
        parent_seed=parent_seed,
        seed=seed,
        rekey=True,
        branch_config=branch_config,
        base_meta=base_meta,
    )
    return recording


def run_branch0(
    replay: ArenaReplay, seed: int, edits=(), *, terrain=None, steps=None, map_label=None, branch_config=None
) -> dict:
    """Runs a branch at step 0 of a new arena: the replay's benchmark config and group at `seed`.

    Unlike ``run_branch`` the world RNG is *not* re-keyed: `seed` is the episode seed, so with no edits
    and no `terrain` the recording is the benchmark episode for that seed (the same arrays as
    ``record_replay``). `terrain` (a saved map: food, poison, water, patch centers; see
    ``terrain_of_state``) replaces the initial terrain; ``map_label`` (the map name, or "empty"/"random")
    is recorded in the meta. Edits apply from step 0. A terrain with water cells turns on the water
    rules for this branch (``modified_rules`` in the meta), as a painted-water edit does.
    """
    if not isinstance(replay, ArenaReplay):
        raise ValueError("run_branch0 needs an ArenaReplay (see arena_replay)")
    seed = int(seed)
    steps = int(replay.steps if steps is None else steps)
    if steps < 0:
        raise ValueError(f"steps must be 0 or more, not {steps}")
    clean = _clean_edits(edits, replay.config, 0, steps)
    ws = replay.make_state(seed)
    if terrain is not None:
        ws = apply_terrain(ws, terrain, replay.config)
    recording, _ = _run_episode(
        replay,
        ws,
        steps,
        clean,
        start_step=0,
        parent_seed=seed,
        seed=seed,
        rekey=False,
        branch_config=branch_config,
        base_meta=_meta_of(replay, seed, steps),
    )
    recording["meta"]["origin"] = "step0"
    recording["meta"]["map"] = map_label
    return recording


def branch_state_at(
    replay: ArenaReplay, parent_seed: int, start_step: int, seed: int, edits=(), step: int = 0, *, branch_config=None
):
    """The world state of a replay branch at `step` (after that step's edits, before the next step)."""
    steps = int(replay.steps)
    start_step, step = int(start_step), int(step)
    if not 0 <= start_step <= steps:
        raise ValueError(f"start_step must be from 0 to {steps}, not {start_step}")
    if not start_step <= step <= steps:
        raise ValueError(f"step must be from {start_step} to {steps}, not {step}")
    clean = _clean_edits(edits, replay.config, start_step, steps)
    _, final = _run_episode(
        replay,
        replay.make_state(int(parent_seed)),
        steps,
        clean,
        start_step=start_step,
        parent_seed=int(parent_seed),
        seed=int(seed),
        rekey=True,
        branch_config=branch_config,
        base_meta=_meta_of(replay, int(parent_seed), steps),
        stop_at=step,
    )
    return final


def branch0_state_at(replay: ArenaReplay, seed: int, edits=(), step: int = 0, *, terrain=None, branch_config=None):
    """The world state of a step-0 branch at `step` (after that step's edits, before the next step)."""
    steps = int(replay.steps)
    step = int(step)
    if not 0 <= step <= steps:
        raise ValueError(f"step must be from 0 to {steps}, not {step}")
    clean = _clean_edits(edits, replay.config, 0, steps)
    ws = replay.make_state(int(seed))
    if terrain is not None:
        ws = apply_terrain(ws, terrain, replay.config)
    _, final = _run_episode(
        replay,
        ws,
        steps,
        clean,
        start_step=0,
        parent_seed=int(seed),
        seed=int(seed),
        rekey=False,
        branch_config=branch_config,
        base_meta=_meta_of(replay, int(seed), steps),
        stop_at=step,
    )
    return final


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
        "flags": _arena_flags(config),
        "rules": _arena_rules(config, float(sample.base_terrain.bits[2, 0])),
        "config": _jsonable(
            {k: config[k] for k in ("FOOD_SPAWN_PER_STEP", "FOOD_DECAY", "MESSAGE_COST") if k in config}
        ),
        "patch_centers": _patch_centers_of(sample, config),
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


# ----- recording and branches (ADR 0008 sections 5-6, slice 1) -----
#
# A *recording* is {"meta": JSON-able dict, "arrays": {key: np.ndarray}}. State arrays have one row per
# step, row t = the world state at step t after any edits at t and before the step to t+1, so a recording
# of `steps` steps has steps+1 rows. `eat_gain` has one row per transition (row t is the step from t to
# t+1). A branch re-runs the parent episode from step 0 with the parent seed to the branch start (the
# prefix is therefore the parent recording, bit for bit), re-keys the world RNG with the branch seed,
# applies ablation switches and edits, and then steps to the end. The same (parent, start, seed, edits)
# always gives the same arrays: world.step is seeded by the state RNG and edits never draw randomness.

STATE_KEYS = ("pos_x", "pos_y", "energy", "alive", "age", "self_message", "other_message", "last_action", "food")
ARRAY_KEYS = STATE_KEYS + ("eat_gain", "bot_pos_x", "bot_pos_y")
_CONFIG_KEYS = (
    "MAP_SIZE",
    "CELL_SIZE",
    "FOOD_MAX_PER_CELL",
    "FOOD_AMOUNT",
    "WATER_BODIES",
    "INITIAL_ENERGY",
    "MESSAGE_SIZE",
    "FOOD_SPAWN_PER_STEP",
    "FOOD_DECAY",
    "MESSAGE_COST",
)


if __name__ == "__main__":
    sys.exit(main())
