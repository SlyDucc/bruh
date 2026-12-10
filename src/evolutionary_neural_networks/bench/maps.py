"""Map benchmarks: a saved terrain plus a base benchmark and a few rule changes (ADR 0008, section 6).

A map benchmark is two files in bench/maps/: <name>-v<N>.npz holds the start terrain (food, poison cue
gains, water cells, patch centers, the same arrays bench/replay.py saves for a branch) and <name>-v<N>.json
holds the base benchmark, the rule changes, and a sha256 hash of the terrain arrays. Files are never
overwritten: a change makes the next version. Loading a map adds it to bench/arena.py's BENCHMARKS as
map:<name>-v<N>, so evolution search and the compare view use it like any other benchmark. Every arena
seed starts from the saved terrain; agents, predators, food spawns, and patch jumps still come from the
seed. A map with water turns the water rules on (WATER_BODIES = 1) with no random lakes: the saved water
cells are the lakes.

This module imports no JAX at module level, but it does import NumPy, and save_benchmark's BENCHMARKS
lookup imports bench.arena (JAX) lazily. The dashboard server therefore never calls it in its own process:
its map-benchmark route spawns a child process for the write (dashboard/routes.py). apply_terrain and
relocate_off_water import JAX lazily, for arena starts.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys

import numpy as np

MAPS_DIR = pathlib.Path(__file__).resolve().parent / "maps"
TERRAIN_KEYS = ("food", "poison", "water", "patch_centers")
# Rule changes a map benchmark may make over its base benchmark. Structural keys are excluded on purpose:
# MAP_SIZE comes from the terrain, FOOD_PATCHES and WATER_BODIES from the saved centers and water, and the
# brain-shape (GROW_*) keys would change the observation shape the base benchmark's genomes expect.
ALLOWED_RULE_CHANGES = frozenset(
    {
        "FOOD_SPAWN_PER_STEP",
        "FOOD_DECAY",
        "FOOD_AMOUNT",
        "FOOD_MAX_PER_CELL",
        "FOOD_PATCH_RADIUS",
        "FOOD_PATCH_MOVE_EVERY",
        "FOOD_PATCH_MIN_DISTANCE",
        "FOOD_CUES",
        "FOOD_CUE_RANDOM",
        "FOOD_CUE_FLIP_EVERY",
        "FOOD_POISON_RATIO",
        "MOTOR_FLIP",
        "MOTOR_FLIP_EVERY",
        "WATER_RADIUS",
        "HEAR_RANGE",
        "MESSAGE_COST",
        "VISION_RANGE",
        "SCOUT_VISION_RANGE",
        "SPAWN_MIN_SEP",
        "SPAWN_MAX_SEP",
        "PREDATORS",
        "PRED_SPEED",
        "PRED_SIGHT_RANGE",
        "PRED_ATTACK_RANGE",
        "PRED_DAMAGE",
        "PRED_INITIAL_ENERGY",
        "PRED_RETREAT_ENERGY",
        "PRED_REGEN",
        "PRED_RESPAWN_STEPS",
        "PRED_SPAWN_MIN_DIST",
        "PRED_CARCASS_FOOD",
        "MAX_ENERGY",
        "ALLOW_CARRY",
        "CARRY_CAPACITY",
        "CARRY_MOVE_COST",
        "DEATH_PENALTY",
        "GROW_COST_SYNAPSE",
        "GROW_COST_NEURON",
        "GROW_COST_HORMONE",
    }
)
_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*\Z")
_VERSION_RE = re.compile(r"(?P<name>.+)-v(?P<version>[0-9]+)\Z")


def _maps_dir(maps_dir) -> pathlib.Path:
    return pathlib.Path(maps_dir) if maps_dir is not None else MAPS_DIR


def _benchmarks(benchmarks=None) -> dict:
    """The BENCHMARKS dict to validate against; imported lazily so this module stays JAX-free at load."""
    if benchmarks is not None:
        return benchmarks
    from evolutionary_neural_networks.bench.arena import BENCHMARKS

    return BENCHMARKS


def _check_name(name) -> str:
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise ValueError(f"bad map name {name!r}: use letters, digits, '-' and '_'")
    return name


def _parse_namever(namever) -> tuple[str, int, str]:
    """(name, version, stem) from 'name-vN' or 'map:name-vN'."""
    stem = namever[len("map:") :] if isinstance(namever, str) and namever.startswith("map:") else namever
    match = _VERSION_RE.match(stem) if isinstance(stem, str) else None
    if match is None:
        raise ValueError(f"bad map benchmark {namever!r}: expected <name>-v<N> or map:<name>-v<N>")
    return match.group("name"), int(match.group("version")), stem


def _check_rules(rules) -> dict:
    if rules is None:
        return {}
    if not isinstance(rules, dict):
        raise ValueError("rules must be an object of config key to value")
    unknown = sorted(set(rules) - ALLOWED_RULE_CHANGES)
    if unknown:
        raise ValueError(f"rule changes not allowed for a map benchmark: {unknown}")
    for key, value in rules.items():
        if not isinstance(value, (int, float, bool, str)):
            raise ValueError(f"rule {key!r} must be a JSON scalar, not {type(value).__name__}")
    return dict(rules)


def _check_base(base, benchmarks: dict) -> dict:
    if not isinstance(base, str) or not base:
        raise ValueError("base must name a benchmark, for example 'recruit-v1'")
    if base.startswith("map:"):
        raise ValueError(f"base {base!r} is itself a map benchmark; base must be a plain benchmark")
    if base not in benchmarks:
        raise ValueError(f"unknown base benchmark {base!r}; known: {sorted(benchmarks)}")
    return benchmarks[base]


def _canonical_arrays(terrain) -> dict:
    """The terrain as canonical arrays (food/poison float32, water bool, patch_centers int32 (K, 2))."""
    if not isinstance(terrain, dict):
        raise ValueError("terrain must be an object with food, poison, water, patch_centers")
    if "food" not in terrain:
        raise ValueError("terrain needs a 'food' array")
    food = np.ascontiguousarray(np.asarray(terrain["food"], dtype=np.float32))
    poison_raw = terrain.get("poison")
    poison = (
        np.zeros_like(food) if poison_raw is None else np.ascontiguousarray(np.asarray(poison_raw, dtype=np.float32))
    )
    water_raw = terrain.get("water")
    water = (
        np.zeros(food.shape, dtype=bool)
        if water_raw is None
        else np.ascontiguousarray(np.asarray(water_raw, dtype=bool))
    )
    centers_raw = terrain.get("patch_centers", [])
    centers = np.asarray(centers_raw, dtype=np.int32)
    if centers.size == 0:
        centers = np.zeros((0, 2), dtype=np.int32)
    elif centers.ndim == 1 and centers.shape == (2,):
        centers = centers.reshape(1, 2)
    return {"food": food, "poison": poison, "water": water, "patch_centers": np.ascontiguousarray(centers)}


def terrain_hash(terrain) -> str:
    """sha256 over the canonical terrain arrays (key, shape, dtype, bytes), so a hash pins one exact terrain."""
    arrays = _canonical_arrays(terrain)
    digest = hashlib.sha256()
    for key in TERRAIN_KEYS:
        arr = arrays[key]
        digest.update(key.encode())
        digest.update(str(arr.shape).encode())
        digest.update(arr.dtype.str.encode())
        digest.update(arr.tobytes())
    return digest.hexdigest()


def normalize_terrain(terrain, map_size: int | None = None, max_per_cell: float | None = None) -> dict:
    """Canonical terrain arrays, validated and normalized: food and poison are dropped on water cells and food
    is clipped to the base benchmark's per-cell maximum. Food must be finite and at least 0; poison holds cue
    gains, so it must be finite and at least -1. Raises ValueError for a malformed terrain."""
    arrays = _canonical_arrays(terrain)
    food, poison, water, centers = (arrays[k] for k in TERRAIN_KEYS)
    if food.ndim != 2 or food.shape[0] != food.shape[1]:
        raise ValueError(f"terrain food must be a square (size, size) array, not {food.shape}")
    size = food.shape[0]
    if map_size is not None and size != int(map_size):
        raise ValueError(f"terrain is {size} x {size} but the base benchmark is {map_size} x {map_size}")
    if poison.shape != food.shape or water.shape != food.shape:
        raise ValueError("terrain food, poison, and water must all have the same shape")
    if centers.ndim != 2 or centers.shape[1] != 2:
        raise ValueError(f"patch_centers must be a list of [x, y] cells, not {centers.shape}")
    if not np.all(np.isfinite(food)) or np.any(food < 0):
        raise ValueError("terrain food must be finite and at least 0")
    # Poison holds cue gains (energy_gain), not amounts: a cue arena's poison colour is negative (the
    # cue-rand colours run down to -1), so -1 is the floor; anything below it is not a cue gain.
    if not np.all(np.isfinite(poison)) or np.any(poison < -1.0):
        raise ValueError("terrain poison must be finite and at least -1 (a cue gain, not an amount)")
    if np.all(water):
        raise ValueError("terrain is all water; agents would have nowhere to start")
    if len(centers):
        if int(centers.min()) < 0 or int(centers.max()) >= size:
            raise ValueError(f"patch centers must be inside the {size} x {size} map")
        if len(centers) > size // 2:
            raise ValueError(f"at most {size // 2} patch centers fit on a {size} map, not {len(centers)}")
    food = np.where(water, 0.0, food)
    if max_per_cell is not None:
        food = np.minimum(food, float(max_per_cell))
    poison = np.where(water, 0.0, poison)
    return {
        "food": np.ascontiguousarray(food, dtype=np.float32),
        "poison": np.ascontiguousarray(poison, dtype=np.float32),
        "water": np.ascontiguousarray(water, dtype=bool),
        "patch_centers": np.ascontiguousarray(centers, dtype=np.int32),
    }


def _next_version(name: str, directory: pathlib.Path) -> int:
    """The next free version for `name`: one past the highest <name>-v<N> file (either half), starting at 1."""
    versions = []
    if directory.is_dir():
        for path in directory.glob(f"{name}-v*.npz"):
            match = _VERSION_RE.match(path.stem)
            if match and match.group("name") == name:
                versions.append(int(match.group("version")))
        for path in directory.glob(f"{name}-v*.json"):
            match = _VERSION_RE.match(path.stem)
            if match and match.group("name") == name:
                versions.append(int(match.group("version")))
    return max(versions, default=0) + 1


def save_benchmark(name, base, rules, terrain, *, maps_dir=None, benchmarks=None) -> str:
    """Writes bench/maps/<name>-v<N>.npz and .json (N = next free version) and returns 'map:<name>-v<N>'.

    Never overwrites an existing version file: the new files are opened exclusively, and an existing target
    raises FileExistsError. The terrain is normalized first (no food on water, food clipped to the base
    benchmark's per-cell maximum), and the JSON hash is taken over the normalized arrays."""
    _check_name(name)
    bench = _benchmarks(benchmarks)
    base_config = _check_base(base, bench)
    clean_rules = _check_rules(rules)
    if "MAP_SIZE" not in base_config:
        raise ValueError(f"base benchmark {base!r} has no MAP_SIZE, so no terrain can match it")
    arrays = normalize_terrain(terrain, int(base_config["MAP_SIZE"]), base_config.get("FOOD_MAX_PER_CELL"))
    directory = _maps_dir(maps_dir)
    directory.mkdir(parents=True, exist_ok=True)
    version = _next_version(name, directory)
    stem = f"{name}-v{version}"
    npz_path, json_path = directory / f"{stem}.npz", directory / f"{stem}.json"
    meta = {
        "benchmark": f"map:{stem}",
        "name": name,
        "version": version,
        "base": base,
        "rules": clean_rules,
        "terrain_hash": terrain_hash(arrays),
        "map_size": int(base_config["MAP_SIZE"]),
    }
    with open(npz_path, "xb") as handle:
        np.savez(handle, **arrays)
    try:
        with open(json_path, "x") as handle:
            json.dump(meta, handle, indent=2, sort_keys=True)
            handle.write("\n")
    except BaseException:
        npz_path.unlink(missing_ok=True)
        raise
    return f"map:{stem}"


def _overrides_for(meta: dict, terrain: dict, benchmarks: dict) -> dict:
    """The BENCHMARKS entry for a map: base config, rule changes, then terrain-start semantics.

    FOOD_PATCHES and WATER_BODIES come from the saved terrain (a map with water turns the water rules on
    with no random lakes), and START_NEAR_FOOD is off so agents start on random land cells from the seed."""
    base_config = _check_base(meta.get("base"), benchmarks)
    rules = _check_rules(meta.get("rules") or {})
    overrides = {**base_config, **rules}
    overrides["FOOD_PATCHES"] = len(terrain["patch_centers"])
    overrides["WATER_BODIES"] = 1 if bool(np.any(terrain["water"])) else 0
    overrides["START_NEAR_FOOD"] = 0
    overrides["MAP_BENCHMARK"] = meta["benchmark"]
    overrides["MAP_NAME"] = meta["name"]
    overrides["MAP_VERSION"] = int(meta["version"])
    overrides["MAP_TERRAIN_HASH"] = meta["terrain_hash"]
    return overrides


def load_map(namever, *, maps_dir=None, benchmarks=None) -> tuple[dict, dict]:
    """(config overrides, terrain) for 'name-vN' or 'map:name-vN' in the maps directory.

    Validates that the JSON names this version, that the sha256 in the JSON matches the npz arrays, that
    the base benchmark exists, and that the rule changes are allowed. Raises ValueError (FileNotFoundError
    for a missing file) on any mismatch."""
    name, version, stem = _parse_namever(namever)
    directory = _maps_dir(maps_dir)
    json_path, npz_path = directory / f"{stem}.json", directory / f"{stem}.npz"
    if not json_path.is_file() or not npz_path.is_file():
        raise FileNotFoundError(f"no map benchmark {stem!r} in {directory}")
    try:
        meta = json.loads(json_path.read_text())
    except ValueError as exc:
        raise ValueError(f"{json_path} is not valid JSON: {exc}") from exc
    if not isinstance(meta, dict) or meta.get("name") != name or int(meta.get("version", -1)) != version:
        raise ValueError(f"{json_path} does not describe {stem!r}")
    if meta.get("benchmark") not in (None, f"map:{stem}"):
        raise ValueError(f"{json_path} benchmark {meta.get('benchmark')!r} does not match {stem!r}")
    meta.setdefault("benchmark", f"map:{stem}")
    with np.load(npz_path) as data:
        raw = {key: data[key] for key in data.files}
    arrays = _canonical_arrays(raw)
    if terrain_hash(arrays) != meta.get("terrain_hash"):
        raise ValueError(f"{npz_path} terrain does not match the hash in {json_path}")
    bench = _benchmarks(benchmarks)
    base_config = _check_base(meta.get("base"), bench)
    terrain = normalize_terrain(arrays, int(base_config["MAP_SIZE"]), base_config.get("FOOD_MAX_PER_CELL"))
    if terrain_hash(terrain) != meta.get("terrain_hash"):
        raise ValueError(f"{npz_path} terrain does not match the hash in {json_path}")
    return _overrides_for(meta, terrain, bench), terrain


def register_maps(benchmarks=None, *, maps_dir=None) -> list[str]:
    """Adds every maps/*.json of the maps directory to BENCHMARKS as map:<stem>; returns the names added.

    A map whose hash, base, or rules are invalid raises ValueError: the files are part of the code, so a
    corrupt one should fail loudly instead of silently changing the benchmark list."""
    bench = _benchmarks(benchmarks)
    directory = _maps_dir(maps_dir)
    added = []
    if directory.is_dir():
        for json_path in sorted(directory.glob("*.json")):
            namever = json_path.stem
            try:
                overrides, _terrain = load_map(namever, maps_dir=directory, benchmarks=bench)
            except ValueError as exc:
                raise ValueError(f"{json_path}: {exc}") from exc
            bench[f"map:{namever}"] = overrides
            added.append(f"map:{namever}")
    return added


def apply_terrain(ws, terrain: dict, config: dict):
    """A world state with its terrain replaced by a saved map's (food, poison, water, patch centers).

    Food on water is dropped and food is clipped to FOOD_MAX_PER_CELL. Patch centers are stored in
    base_terrain.bits (row 0, flagged in row 1) exactly as world/food.py stores its random centers, so
    FOOD_PATCHES in the config must equal the number of saved centers (load_map's overrides set it).
    JAX is imported here, not at module level."""
    import jax.numpy as jnp

    from evolutionary_neural_networks.world.config import WATER_MOVE_COST

    size = int(config["MAP_SIZE"])
    max_per_cell = float(config.get("FOOD_MAX_PER_CELL", 64.0))
    arrays = normalize_terrain(terrain, size, max_per_cell)
    water = jnp.asarray(arrays["water"])
    energy = jnp.asarray(arrays["food"])
    gain = jnp.asarray(arrays["poison"])
    move = jnp.where(water, WATER_MOVE_COST, 1.0).astype(energy.dtype)
    out = ws.replace(terrain=ws.terrain.replace(energy_amt=energy, energy_gain=gain, move_cost=move))
    centers = arrays["patch_centers"]
    bits = out.base_terrain.bits
    for i, (x, y) in enumerate(centers.tolist()):
        bits = bits.at[0, 2 * i].set(float(x)).at[0, 2 * i + 1].set(float(y))
    bits = bits.at[1, 0].set(1.0).at[1, 1].set(float(len(centers)) if len(centers) else -1.0)
    return out.replace(base_terrain=out.base_terrain.replace(bits=bits))


def relocate_off_water(ws, rng, config: dict):
    """A world state whose agents (and bots, when present) starting on water moved to a random land cell.

    The same seeded relocation as world/setup.py's start_on_land, for states whose initialize ran against
    random terrain before the saved map replaced it. Land is read from the state's own move_cost."""
    import jax
    import jax.numpy as jnp

    from evolutionary_neural_networks.world.config import WATER_MOVE_COST

    cell, size = float(config["CELL_SIZE"]), int(config["MAP_SIZE"])
    land = (ws.terrain.move_cost < WATER_MOVE_COST).reshape(-1)
    updates = {}
    for field in ("agent_states", "bot_states"):
        states = getattr(ws, field, None)
        if states is None or not hasattr(states, "pos_x") or states.pos_x.shape[0] == 0:
            continue
        rng, rng_pick = jax.random.split(rng)
        cx = (jnp.floor(states.pos_x / cell).astype(jnp.int32)) % size
        cy = (jnp.floor(states.pos_y / cell).astype(jnp.int32)) % size
        wet = ws.terrain.move_cost[cx, cy] >= WATER_MOVE_COST
        picks = jax.random.categorical(rng_pick, jnp.where(land, 0.0, -jnp.inf), shape=wet.shape)
        x = jnp.where(wet, (picks // size + 0.5) * cell, states.pos_x)
        y = jnp.where(wet, (picks % size + 0.5) * cell, states.pos_y)
        updates[field] = states.replace(pos_x=x, pos_y=y)
    return ws.replace(**updates) if updates else ws


# Registering on module load: when the arena module is already loaded, its BENCHMARKS gains every map in
# bench/maps/ as soon as this module is imported. arena.py also calls register_maps at its own load, which
# covers the arena-first order (this module loading alone stays JAX-free for the dashboard server).
_arena = sys.modules.get("evolutionary_neural_networks.bench.arena")
if _arena is not None and hasattr(_arena, "BENCHMARKS"):
    register_maps(_arena.BENCHMARKS)
