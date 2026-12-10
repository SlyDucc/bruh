"""G4 memory-v1, cache-v1 seasons and conservation, defaults-off parity, and the profile evaluator smoke test.

CPU only: JAX_PLATFORMS=cpu is set before importing jax, as in the other test modules.
"""

import importlib.util
import json
import os
import pathlib

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")

from evolutionary_neural_networks import snapshot  # noqa: E402
from evolutionary_neural_networks.world.config import FOOD_DEFAULTS, food_world_config  # noqa: E402

NEW_KEYS = (
    "MEMORY_CUE", "MEMORY_DELAY", "MEMORY_CUE_STEPS", "MEMORY_CUE_AMOUNT", "MEMORY_TARGET_AMOUNT",
    "MEMORY_DISTRACTOR_POISON", "SEASONS", "SEASON_LENGTH", "SEASON_FAMINE_DECAY", "FOOD_CONSERVATION_COUNTERS",
)  # fmt: skip
EXPERIMENTS = pathlib.Path(__file__).resolve().parents[2] / "experiments"


def _src():
    return food_world_config(num_agents=16, map_size=16, seed=0)


def _load_eval_module():
    spec = importlib.util.spec_from_file_location(
        "eval_intelligence_profile", EXPERIMENTS / "eval_intelligence_profile.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _patch_mask(size, cx, cy, plus):
    idx = jnp.arange(size)
    dx = jnp.abs(idx - cx)
    dx = jnp.minimum(dx, size - dx)
    dy = jnp.abs(idx - cy)
    dy = jnp.minimum(dy, size - dy)
    if plus:
        return (dx[:, None] + dy[None, :]) <= 1
    return (dx[:, None] <= 1) & (dy[None, :] <= 1)


def test_g4_benchmarks_registered_with_documented_defaults() -> None:
    from evolutionary_neural_networks.bench.arena import BENCHMARKS, Arena

    mem = BENCHMARKS["memory-v1"]
    assert mem["MAP_SIZE"] == 32 and mem["VISION_RANGE"] == 2
    assert mem["MEMORY_CUE"] is True and mem["MEMORY_DELAY"] == 30 and mem["MEMORY_CUE_STEPS"] == 10
    assert mem["FOOD_SPAWN_PER_STEP"] == 0 and mem["FOOD_INITIAL_CELLS"] == 0
    # 079-1: enough energy to reach the sector, no age bill, reproduction impossible but consistent.
    assert mem["INITIAL_ENERGY"] == 96.0 and mem["AGE_COST"] == 1e9
    assert mem["REPRODUCE_COST"] > mem["INITIAL_ENERGY"] and mem["REPRODUCE_THRESHOLD"] >= mem["REPRODUCE_COST"]
    assert mem["ALLOW_CARRY"] is False and mem["SEASONS"] is False  # source keys off explicitly
    cache = BENCHMARKS["cache-v1"]
    assert cache["ALLOW_CARRY"] is True and cache["MAX_ENERGY"] == 56.0
    assert cache["CARRY_CAPACITY"] == 64.0
    assert cache["AGE_COST"] == 1e9 and cache["LIFE_COST"] == 0.65
    # 082: one motionless famine (100 steps) burns 65 energy: more than the stomach, less than stomach + carry.
    assert cache["MAX_ENERGY"] < 100 * cache["LIFE_COST"] < cache["MAX_ENERGY"] + cache["CARRY_CAPACITY"]
    assert cache["SEASONS"] is True and cache["SEASON_FAMINE_DECAY"] == 0.05 and cache["ARENA_STEPS"] == 800
    assert FOOD_DEFAULTS["MEMORY_CUE"] is False and FOOD_DEFAULTS["SEASONS"] is False
    assert FOOD_DEFAULTS["FOOD_CONSERVATION_COUNTERS"] is False and FOOD_DEFAULTS["MEMORY_DELAY"] == 30
    arena = Arena(_src(), ("still",), benchmark="cache-v1")  # no run: construction only
    assert arena.steps == 800  # the benchmark carries its own episode length


def test_memory_v1_silent_delay() -> None:
    """053: landmarks visible at steps 0..9, no residual anywhere at steps 10..39, target only from step 40."""
    from evolutionary_neural_networks.bench.arena import Arena

    arena = Arena(_src(), ("still",), steps=45, benchmark="memory-v1")
    size = int(arena.config["MAP_SIZE"])
    cell = float(arena.config["CELL_SIZE"])
    tpl = arena.template(jax.random.PRNGKey(0))
    genome = arena.genome("still", tpl)

    def one(g, key):
        ws = arena.world.initialize(key)
        a = ws.agent_states
        alive0 = jnp.arange(a.alive.shape[0]) == 0
        ws = ws.replace(
            agent_states=a.replace(
                alive=alive0, energy=jnp.where(alive0, arena.config["INITIAL_ENERGY"], 0.0), genome_params=None
            ),
            t=jnp.int32(ws.t),
        )
        bits = ws.base_terrain.bits
        land = _patch_mask(size, bits[2, 9].astype(jnp.int32), bits[2, 10].astype(jnp.int32), plus=True)
        dist = _patch_mask(size, bits[2, 12].astype(jnp.int32), bits[2, 13].astype(jnp.int32), plus=True)
        target = _patch_mask(size, bits[2, 7].astype(jnp.int32), bits[2, 8].astype(jnp.int32), plus=False)
        sx = (jnp.floor(a.pos_x[0] / cell).astype(jnp.int32)) % size
        sy = (jnp.floor(a.pos_y[0] / cell).astype(jnp.int32)) % size
        tdx = jnp.abs(sx - bits[2, 7].astype(jnp.int32))
        tdx = jnp.minimum(tdx, size - tdx).astype(jnp.float32)
        tdy = jnp.abs(sy - bits[2, 8].astype(jnp.int32))
        tdy = jnp.minimum(tdy, size - tdy).astype(jnp.float32)
        sector_dist = jnp.hypot(tdx, tdy)
        g_b = jax.tree.map(lambda x: jnp.broadcast_to(x, (1, *jnp.shape(x))), g)

        def body(ws_, _):
            t_e, t_g = ws_.terrain.energy_amt, ws_.terrain.energy_gain
            row = (
                jnp.sum(jnp.where(land, t_e, 0.0)),
                jnp.sum(jnp.where(land, t_g, 0.0)),
                jnp.sum(jnp.where(dist, t_e, 0.0)),
                jnp.sum(jnp.where(dist, t_g, 0.0)),
                jnp.sum(jnp.where(target, t_e, 0.0)),
                jnp.sum(jnp.where(target, t_g, 0.0)),
                jnp.sum(t_e),
                jnp.sum(t_g),
            )
            ws_, _ = arena._step_fast(ws_, g_b)
            return ws_, row

        _, rows = jax.lax.scan(body, ws, None, 45)
        return sector_dist, jnp.stack(rows, axis=-1)  # (steps, 6) per episode

    fn = jax.jit(jax.vmap(one))
    g_batch = jax.tree.map(lambda x: jnp.stack([x, x]), genome)
    keys = jnp.stack([jax.random.PRNGKey(1_000_000 + s) for s in (0, 1)])
    dists, rows = jax.device_get(fn(g_batch, keys))
    rows = np.asarray(rows)  # (seeds, 45, 6): land e/g, dist e/g, target e/g
    np.testing.assert_allclose(dists, np.clip(dists, 10.0, 14.0), atol=1e-5)  # sector is 10..14 cells away
    # Steps 0..9: the still agent never eats, so both landmarks hold their full patch.
    np.testing.assert_allclose(rows[:, :10, 0], 5 * 8.0, atol=1e-4)
    np.testing.assert_allclose(rows[:, :10, 2], 5 * 8.0, atol=1e-4)  # distractor poison patch energy
    np.testing.assert_allclose(rows[:, :10, 3], 5 * 2.0, atol=1e-4)  # distractor cue gain is Type B (2.0)
    # Steps 10..39: silent delay - no food, cue, or poison residual at landmarks, distractor, or target.
    np.testing.assert_allclose(rows[:, 10:40, :6], 0.0, atol=1e-4)
    # ... and nothing anywhere else on the terrain either (global sums, cols 6-7).
    np.testing.assert_allclose(rows[:, 10:40, 6:], 0.0, atol=1e-4)
    # From step 40: the rich 3x3 target patch (9 x 64) with food cues; landmarks stay gone.
    np.testing.assert_allclose(rows[:, 40:, 4], 9 * 64.0, atol=1e-3)
    np.testing.assert_allclose(rows[:, 40:, 5], 9 * 1.0, atol=1e-4)
    np.testing.assert_allclose(rows[:, 40:, 0], 0.0, atol=1e-4)


def test_memory_v1_fast_equals_slow() -> None:
    """The cue removal and the step-40 target spawn are identical on the fast and the slow step."""
    from evolutionary_neural_networks.bench.arena import Arena

    def run(fast: bool):
        arena = Arena(_src(), ("greedy",), steps=60, benchmark="memory-v1")
        if not fast:
            arena._step_fast = None
            arena._run = jax.jit(jax.vmap(arena._run_one))
        tpl = arena.template(jax.random.PRNGKey(0))
        return arena.run([arena.genome("greedy", tpl)], seeds=[0, 1], batch=2)

    fast, slow = run(True), run(False)
    for field in ("food", "steps_alive", "final_energy"):
        np.testing.assert_allclose(getattr(fast, field), getattr(slow, field), rtol=1e-5, atol=1e-4)
    assert fast.food.sum() > 0  # the landmark food is eaten, so the run is not vacuous


def test_cache_v1_seasons_gate_spawns_and_decay() -> None:
    """Plenty spawns and decays at FOOD_DECAY; famine spawns nothing and decays terrain at 5% a step."""
    from evolutionary_neural_networks.bench.arena import Arena

    arena = Arena(_src(), ("still",), steps=5, benchmark="cache-v1")
    food = arena.world.terrain.terrain
    ws = arena.world.initialize(jax.random.PRNGKey(0))
    zeros = jnp.zeros_like(ws.terrain.energy_amt)
    one_cell = zeros.at[3, 3].set(100.0)

    def updated(energy, t):
        state = ws.replace(terrain=ws.terrain.replace(energy_amt=energy), t=jnp.int32(t))
        terrain, _, _ = food.update(state, jax.random.PRNGKey(1))
        return np.asarray(terrain.energy_amt)

    plenty = updated(zeros, 0)
    assert plenty.sum() > 0  # plenty spawns food
    famine = updated(one_cell, 100)
    np.testing.assert_allclose(famine.sum(), 95.0, atol=1e-3)  # 5% decay and no spawn anywhere
    np.testing.assert_allclose(famine[3, 3], 95.0, atol=1e-3)
    plenty_decay = updated(one_cell, 0)
    assert plenty_decay[3, 3] >= 99.9  # plenty decay is FOOD_DECAY 0.001 (spawns may add on the same cell)
    # Carried food does not decay: a still agent holding 20 energy keeps it through a famine step.
    tpl = arena.template(jax.random.PRNGKey(0))
    genome = arena.genome("still", tpl)
    g_b = jax.tree.map(lambda x: jnp.broadcast_to(x, (1, *jnp.shape(x))), genome)
    a = ws.agent_states
    alive0 = jnp.arange(a.alive.shape[0]) == 0
    a2 = a.replace(
        alive=alive0,
        energy=jnp.where(alive0, 100.0, 0.0),
        genome_params=None,
        id=a.id.at[0, -2].set(20.0),
    )
    state = ws.replace(
        agent_states=a2,
        terrain=ws.terrain.replace(energy_amt=zeros),
        t=jnp.int32(100),
    )
    state, _ = arena._step_fast(state, g_b)
    np.testing.assert_allclose(np.asarray(state.agent_states.id[0, -2]), 20.0, atol=1e-4)


def test_cache_v1_conservation_under_vmap_stacked_agents() -> None:
    """050: spawned == eaten + on_map + carried + decayed at every step, 4 agents stacked through vmap.

    The totals come from the world counters in base bits row 3 ([3, 0] spawned after the per-cell cap,
    [3, 1] decayed), the fast step's eaten food, the terrain sum, and the carry slots. The identity is
    checked with an absolute tolerance of 1.0 energy unit for float32 counter storage over 110 steps
    (10 steps into the first famine, so famine decay is inside the identity).
    """
    from evolutionary_neural_networks.bench.arena import Arena

    arena = Arena(_src(), ("greedy",), steps=110, benchmark="cache-v1", num_alive=4)
    tpl = arena.template(jax.random.PRNGKey(0))
    genome = arena.genome("greedy", tpl)
    k = arena.num_alive

    size = int(arena.config["MAP_SIZE"])
    cell = float(arena.config["CELL_SIZE"])

    def one(g, key):
        ws = arena.world.initialize(key)
        a = ws.agent_states
        n = a.alive.shape[0]
        alive0 = jnp.arange(n) < k
        # Stack every alive agent on agent 0's cell (the old multi-agent-one-cell duplication
        # scenario) and stock that cell to at least 100 food; the stamped delta is added to the
        # spawned counter so the identity below stays exact.
        sx = (jnp.floor(a.pos_x[0] / cell).astype(jnp.int32)) % size
        sy = (jnp.floor(a.pos_y[0] / cell).astype(jnp.int32)) % size
        cell_food = ws.terrain.energy_amt[sx, sy]  # terrain is indexed [x, y]
        stocked = jnp.maximum(cell_food, 100.0)
        ws = ws.replace(
            agent_states=a.replace(
                alive=alive0,
                energy=jnp.where(alive0, 100.0, 0.0),
                genome_params=None,
                pos_x=a.pos_x.at[:k].set(a.pos_x[0]),
                pos_y=a.pos_y.at[:k].set(a.pos_y[0]),
            ),
            terrain=ws.terrain.replace(energy_amt=ws.terrain.energy_amt.at[sx, sy].set(stocked)),
            base_terrain=ws.base_terrain.replace(bits=ws.base_terrain.bits.at[3, 0].add(stocked - cell_food)),
            t=jnp.int32(ws.t),
        )
        sa = ws.agent_states
        stacked = jnp.all(sa.pos_x[:k] == sa.pos_x[0]) & jnp.all(sa.pos_y[:k] == sa.pos_y[0])
        g_b = jax.tree.map(lambda x: jnp.broadcast_to(x, (k, *jnp.shape(x))), g)

        def body(carry, _):
            ws_, eaten = carry
            ws_, eat_k = arena._step_fast(ws_, g_b)
            s = ws_.agent_states
            eaten = eaten + eat_k.sum()
            on_map = jnp.sum(ws_.terrain.energy_amt)
            carried = jnp.sum(jnp.maximum(s.id[:k, -2], 0.0))
            spawned = ws_.base_terrain.bits[3, 0]
            decayed = ws_.base_terrain.bits[3, 1]
            residual = spawned - (eaten + on_map + carried + decayed)
            return (ws_, eaten), (residual, s.alive[:k].sum())

        (ws_end, eaten_total), (residual, alive_n) = jax.lax.scan(
            body, (ws, jnp.asarray(0.0, jnp.float32)), None, arena.steps
        )
        carried_end = jnp.sum(jnp.maximum(ws_end.agent_states.id[:k, -2], 0.0))
        return residual, alive_n[-1], stacked, eaten_total, carried_end

    fn = jax.jit(jax.vmap(one))
    g_batch = jax.tree.map(lambda x: jnp.stack([x, x]), genome)
    keys = jnp.stack([jax.random.PRNGKey(1_000_000 + s) for s in (0, 1)])
    residual, alive_end, stacked, eaten_total, carried_end = jax.device_get(fn(g_batch, keys))
    assert np.all(np.asarray(stacked))  # all alive agents really share one cell
    assert np.all(np.asarray(eaten_total) + np.asarray(carried_end) > 0.0)  # stacked agents eat or carry
    assert np.all(np.asarray(alive_end) == k)  # no deaths: the fixture keeps every agent alive for 110 steps
    assert float(np.max(np.abs(np.asarray(residual)))) <= 1.0  # float32 counters; see the docstring tolerance


def test_cache_v1_fast_equals_slow() -> None:
    """Seasons spawns and famine decay are identical on the fast and the slow step."""
    from evolutionary_neural_networks.bench.arena import Arena

    def run(fast: bool):
        arena = Arena(_src(), ("greedy",), steps=130, benchmark="cache-v1")
        if not fast:
            arena._step_fast = None
            arena._run = jax.jit(jax.vmap(arena._run_one))
        tpl = arena.template(jax.random.PRNGKey(0))
        return arena.run([arena.genome("greedy", tpl)], seeds=[0], batch=1)

    fast, slow = run(True), run(False)
    for field in ("food", "steps_alive", "final_energy"):
        np.testing.assert_allclose(getattr(fast, field), getattr(slow, field), rtol=1e-4, atol=1e-4)
    assert fast.food.sum() > 0


def test_new_keys_default_off_parity_on_patch_v3() -> None:
    """Bit-identical patch-v3 results with the new keys absent (an old snapshot) and at their defaults."""
    from evolutionary_neural_networks.bench.arena import Arena

    cfg = _src()
    stripped = {key: value for key, value in cfg.items() if key not in NEW_KEYS}

    def run(config):
        arena = Arena(config, ("mlp",), steps=60, benchmark="patch-v3")
        tpl = arena.template(jax.random.PRNGKey(0))
        genomes = [arena.genome(name, tpl) for name in ("greedy", "mlp")]
        return arena.run(genomes, seeds=[0, 1], batch=4)

    with_defaults, absent = run(cfg), run(stripped)
    for field in ("food", "steps_alive", "final_energy"):
        np.testing.assert_array_equal(getattr(with_defaults, field), getattr(absent, field))
    assert with_defaults.food.sum() > 0


# --- Scripted policies through the real fast step (079 gates) ---
#
# The harness replaces the arena network with a brain that applies the logit vector the policy
# chooses from the full world state each step (the memsim pattern). Policies differ only in what
# state they may read: the oracle reads the target sector bits, the cue policy reads only the
# radius-VISION_RANGE window, and the cache policies read only the radius-4 terrain window.


class _ScriptedBrain:
    """Applies the policy-chosen logit vector (params) as the action every step."""

    def __init__(self, config):
        self.config = config

    @staticmethod
    def initialize_carry(rng, input_shape):
        return jnp.zeros((1,), jnp.float32)

    def init(self, rng, carry, obs):
        return {}

    def apply(self, params, carry, obs):
        from agent_brains.brain import logits_to_actions  # JaxLife

        return logits_to_actions(params, self.config), carry


def _wrap_delta(d, size):
    return (d + size / 2) % size - size / 2


def _agent_cell(pos, cell, size):
    return (int(pos[0] // cell) % size, int(pos[1] // cell) % size)


def _toward(pos, target_cell, cell, size):
    world = size * cell
    dx = _wrap_delta((target_cell[0] + 0.5) * cell - pos[0], world)
    dy = _wrap_delta((target_cell[1] + 0.5) * cell - pos[1], world)
    return float(np.clip(dx / 2, -1, 1)), float(np.clip(dy / 2, -1, 1))


def _visible_cells(state, cell, size, radius, edible_only):
    cx, cy = _agent_cell(state["pos"], cell, size)
    cells = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            x, y = (cx + dx) % size, (cy + dy) % size
            energy, gain = float(state["terr"][x, y]), float(state["gain"][x, y])
            if energy > 0.5 and (not edible_only or gain == 1.0):
                cells.append((x, y, energy, dx, dy))
    return cells


def _logits(config, move_x=0.0, move_y=0.0, eat=-1.0, push=0.0):
    from evolutionary_neural_networks.brains.actions import action_logits_size

    v = np.zeros(action_logits_size(config), np.float32)
    v[0], v[1], v[2], v[3] = move_x, move_y, push, eat
    return v


def _run_scripted(arena, policy, seeds, steps):
    """Runs `policy(state, t, mem, config)` per seed through the arena fast step.

    Returns [(food_eaten, steps_alive, final_energy)] per seed; steps_alive is the step count at
    death (or `steps` when the agent is still alive at a step start on the last step).
    """
    from evolutionary_neural_networks.bench.arena import SEED_OFFSET

    arena.world.agent.network = _ScriptedBrain(arena.config)
    step_jit = jax.jit(arena._step_fast)
    width = len(_logits(arena.config))
    out = []
    for seed in seeds:
        ws = arena.world.initialize(jax.random.PRNGKey(SEED_OFFSET + seed))
        a = ws.agent_states
        alive0 = jnp.arange(a.alive.shape[0]) == 0
        ws = ws.replace(
            agent_states=a.replace(
                alive=alive0, energy=jnp.where(alive0, arena.config["INITIAL_ENERGY"], 0.0), genome_params=None
            ),
            t=jnp.int32(ws.t),
        )
        mem, food, alive_steps = {}, 0.0, steps
        for t in range(steps):
            if not bool(ws.agent_states.alive[0]):
                alive_steps = t
                break
            state = {
                "pos": np.array([float(ws.agent_states.pos_x[0]), float(ws.agent_states.pos_y[0])]),
                "energy": float(ws.agent_states.energy[0]),
                "carry": float(ws.agent_states.id[0, -2]),
                "terr": np.asarray(ws.terrain.energy_amt, np.float32),
                "gain": np.asarray(ws.terrain.energy_gain, np.float32),
                "bits2": np.asarray(ws.base_terrain.bits[2], np.float32),
            }
            logits, mem = policy(state, t, mem, arena.config)
            ws, eat_k = step_jit(ws, jnp.asarray(logits, jnp.float32).reshape(1, width))
            food += float(np.asarray(eat_k)[0])
        out.append((food, alive_steps, float(ws.agent_states.energy[0]) if bool(ws.agent_states.alive[0]) else 0.0))
    return out


def _oracle_policy(state, t, mem, config):
    """Knows the target sector from step 0 (bits row 2): go there, then drain the richest block cell."""
    cell, size = float(config["CELL_SIZE"]), int(config["MAP_SIZE"])
    tx, ty = int(state["bits2"][7]), int(state["bits2"][8])
    cx, cy = _agent_cell(state["pos"], cell, size)
    eat = 1.0 if float(state["gain"][cx, cy]) == 1.0 and float(state["terr"][cx, cy]) > 0.5 else -1.0
    best = max(
        (
            ((tx + dx) % size, (ty + dy) % size, float(state["terr"][(tx + dx) % size, (ty + dy) % size]))
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
        ),
        key=lambda c: c[2],
    )
    if best[2] > 0.5:
        mx, my = (0.0, 0.0) if (best[0], best[1]) == (cx, cy) else _toward(state["pos"], best[:2], cell, size)
    else:
        mx, my = _toward(state["pos"], (tx, ty), cell, size)
    return _logits(config, mx, my, eat), mem


def _cue_policy(state, t, mem, config):
    """Sees only the landmark in the radius-2 window during steps 0..9, remembers its heading, follows
    it through the silent delay, then sweeps across the expected sector distance until the patch is in
    view. Eats the richest visible edible cell whenever one is in view."""
    cell, size = float(config["CELL_SIZE"]), int(config["MAP_SIZE"])
    radius = int(config.get("VISION_RANGE", 2)) or 2
    world = size * cell
    if "start" not in mem:
        mem["start"] = (state["pos"][0], state["pos"][1])
    cx, cy = _agent_cell(state["pos"], cell, size)
    eat = 1.0 if float(state["gain"][cx, cy]) == 1.0 and float(state["terr"][cx, cy]) > 0.5 else -1.0
    visible = _visible_cells(state, cell, size, radius, edible_only=True)
    if t < 10 and visible:
        points = []
        for x, y, _e, _dx, _dy in visible:
            px = state["pos"][0] + _wrap_delta((x + 0.5) * cell - state["pos"][0], world)
            py = state["pos"][1] + _wrap_delta((y + 0.5) * cell - state["pos"][1], world)
            points.append((px, py))
        cen = (float(np.mean([q[0] for q in points])), float(np.mean([q[1] for q in points])))
        d = np.array([_wrap_delta(cen[0] - mem["start"][0], world), _wrap_delta(cen[1] - mem["start"][1], world)])
        mem["dir"] = tuple(float(v) for v in d / (float(np.hypot(d[0], d[1])) or 1.0))
        mx = float(np.clip(_wrap_delta(cen[0] - state["pos"][0], world) / 2, -1, 1))
        my = float(np.clip(_wrap_delta(cen[1] - state["pos"][1], world) / 2, -1, 1))
        return _logits(config, mx, my, eat), mem
    if visible:
        bx, by, _be, _dx, _dy = max(visible, key=lambda c: c[2])
        if (bx, by) == (cx, cy):
            return _logits(config, 0.0, 0.0, eat), mem
        mx, my = _toward(state["pos"], (bx, by), cell, size)
        return _logits(config, mx, my, eat), mem
    mem.setdefault("dir", (1.0, 0.0))
    d = np.array(mem["dir"], np.float64)
    rel = np.array(
        [
            _wrap_delta(state["pos"][0] - mem["start"][0], world),
            _wrap_delta(state["pos"][1] - mem["start"][1], world),
        ]
    )
    traveled = float(np.hypot(rel[0], rel[1])) / cell
    if traveled < 10.0:
        return _logits(config, float(d[0]), float(d[1]), eat), mem
    # Perpendicular sweep passes at the expected sector distance: u along the ray, v across it (cells).
    perp = np.array([-d[1], d[0]])
    u, v = float(rel @ d) / cell, float(rel @ perp) / cell
    waypoints = [(10.5, -6.0), (10.5, 6.0), (13.5, 6.0), (13.5, -6.0), (9.0, -6.0), (9.0, 6.0)]
    idx = mem.get("wp", 0)
    while idx < len(waypoints) and abs(u - waypoints[idx][0]) < 0.7 and abs(v - waypoints[idx][1]) < 0.7:
        idx += 1
    mem["wp"] = idx
    if idx >= len(waypoints):
        return _logits(config, float(d[0]), float(d[1]), eat), mem
    wu, wv = waypoints[idx]
    target = np.array(mem["start"], np.float64) + d * (wu * cell) + perp * (wv * cell)
    mx = float(np.clip(_wrap_delta(target[0] - state["pos"][0], world) / 2, -1, 1))
    my = float(np.clip(_wrap_delta(target[1] - state["pos"][1], world) / 2, -1, 1))
    return _logits(config, mx, my, eat), mem


def _sweeper_policy(state, t, mem, config):
    """No-memory control: fixed +x walker, eats edible food on its cell."""
    cell, size = float(config["CELL_SIZE"]), int(config["MAP_SIZE"])
    cx, cy = _agent_cell(state["pos"], cell, size)
    eat = 1.0 if float(state["gain"][cx, cy]) == 1.0 and float(state["terr"][cx, cy]) > 0.5 else -1.0
    return _logits(config, 1.0, 0.0, eat), mem


def test_memory_v1_scripted_oracle_and_cue_beat_sweeper() -> None:
    """079-1 gate: with INITIAL_ENERGY 96 the oracle and the cue-heading policy reach the delayed patch
    (mean share > 0.5 over 8 seeds), while a no-memory +x sweeper stays below 0.3."""
    from evolutionary_neural_networks.bench.arena import Arena, food_spawned

    steps = 200
    arena = Arena(_src(), ("still",), steps=steps, benchmark="memory-v1")
    denom = food_spawned(arena.config, steps)
    assert denom == 616.0
    shares = {}
    for name, policy in (("oracle", _oracle_policy), ("cue", _cue_policy), ("sweeper", _sweeper_policy)):
        shares[name] = [food / denom for food, _alive, _energy in _run_scripted(arena, policy, range(8), steps)]
    assert float(np.mean(shares["oracle"])) > 0.5
    assert float(np.mean(shares["cue"])) > 0.5
    assert float(np.mean(shares["sweeper"])) < 0.3


def _forage_logits(state, t, mem, config):
    """Reactive foraging in the radius-4 window: chase the best food-per-distance cell, eat on the
    current cell, otherwise sweep a diagonal that rotates every 96 sweep steps."""
    cell, size = float(config["CELL_SIZE"]), int(config["MAP_SIZE"])
    cx, cy = _agent_cell(state["pos"], cell, size)
    cur_e = float(state["terr"][cx, cy])
    eat = 1.0 if cur_e > 0.5 else -1.0
    visible = _visible_cells(state, cell, size, 4, edible_only=False)
    if visible:
        bx, by, _be, _dx, _dy = max(visible, key=lambda c: c[2] / (1.0 + 0.8 * float(np.hypot(c[3], c[4]))))
        if (bx, by) == (cx, cy):
            return _logits(config, 0.0, 0.0, eat), mem
        mx, my = _toward(state["pos"], (bx, by), cell, size)
        return _logits(config, mx, my, eat), mem
    mem["sweep"] = mem.get("sweep", 0) + 1
    hx, hy = mem.get("dir", (1.0, 0.69))
    if mem["sweep"] >= 96:
        hx, hy = -hy, hx
        mem["dir"] = (hx, hy)
        mem["sweep"] = 0
    return _logits(config, hx, hy, eat), mem


def _reactive_policy(state, t, mem, config):
    """`forager` control: reactive foraging in plenty and famine alike, never carries."""
    return _forage_logits(state, t, mem, config)


def _wait_policy(state, t, mem, config):
    """No-carry control: forages in plenty, stands still (and does not eat) in famine, never carries."""
    if (t // int(config.get("SEASON_LENGTH", 100))) % 2 == 1:
        return _logits(config, 0.0, 0.0, -1.0), mem
    return _forage_logits(state, t, mem, config)


def _cache_policy(state, t, mem, config):
    """Caching policy: in plenty, forage and eat, pick up a rich cell once the stomach is nearly
    full, then consolidate (drop onto a second rich cell and pick the combined amount up). In
    famine, stand still, drop the carry when the stomach is low, eat it, and re-pick-up the
    remainder so it does not decay. A full stomach alone (56) cannot cover a 65-energy famine."""
    cell, size = float(config["CELL_SIZE"]), int(config["MAP_SIZE"])
    season = int(config.get("SEASON_LENGTH", 100))
    cx, cy = _agent_cell(state["pos"], cell, size)
    cur_e = float(state["terr"][cx, cy])
    energy, carry = state["energy"], state["carry"]
    if (t // season) % 2 == 1:  # famine
        if carry > 1.0 and energy <= 28.0:
            return _logits(config, 0.0, 0.0, -1.0, push=-1.0), mem
        if cur_e > 0.5 and energy < 48.0:
            return _logits(config, 0.0, 0.0, 1.0), mem
        if carry <= 1.0 and cur_e > 2.0 and energy >= 50.0:
            return _logits(config, 0.0, 0.0, -1.0, push=1.0), mem
        return _logits(config, 0.0, 0.0, -1.0), mem
    phase = t % season
    if carry > 2.0 and (energy < 18.0 or (energy < 28.0 and not _visible_cells(state, cell, size, 4, False))):
        return _logits(config, 0.0, 0.0, -1.0, push=-1.0), mem  # emergency ration: eat the carry
    if 15.0 <= carry < 60.0 and cur_e >= 20.0 and phase < 90:
        return _logits(config, 0.0, 0.0, -1.0, push=-1.0), mem  # consolidate onto this rich cell
    if carry <= 1e-3 and cur_e >= 28.0 and energy >= 40.0 and phase < 92:
        return _logits(config, 0.0, 0.0, -1.0, push=1.0), mem
    if carry <= 1e-3 and 85 <= phase < 92 and cur_e >= 20.0 and energy >= 35.0:
        return _logits(config, 0.0, 0.0, -1.0, push=1.0), mem
    if phase >= 92 and carry <= 1e-3 and cur_e >= 32.0 and energy >= 50.0:
        return _logits(config, 0.0, 0.0, -1.0, push=1.0), mem
    if energy >= 54.0 and carry >= 40.0:
        return _logits(config, 0.0, 0.0, 1.0 if cur_e > 0.5 else -1.0), mem  # full: do not burn travel energy
    return _forage_logits(state, t, mem, config)


def test_cache_v1_scripted_policies_gate() -> None:
    """079-2 + 082 gate over 800 steps on 4 seeds: the caching policy survives every famine and
    scores at least 1.8x both controls, and both controls die in a famine (the reactive forager
    keeps moving and scavenging; the wait-no-carry forager stands still on a full stomach, and
    100 steps at LIFE_COST 0.65 burn 65 > MAX_ENERGY 56)."""
    from evolutionary_neural_networks.bench.arena import Arena

    steps = 800
    arena = Arena(_src(), ("still",), steps=steps, benchmark="cache-v1")
    season = int(arena.config["SEASON_LENGTH"])
    results = {}
    for name, policy in (
        ("reactive", _reactive_policy),
        ("wait-nocarry", _wait_policy),
        ("cache", _cache_policy),
    ):
        results[name] = _run_scripted(arena, policy, range(4), steps)
    for _food, alive_steps, final_energy in results["cache"]:
        assert alive_steps == steps and final_energy > 0.0  # survives all 800 steps on every seed
    for name in ("reactive", "wait-nocarry"):
        for _food, alive_steps, _energy in results[name]:
            assert alive_steps < steps
            assert ((alive_steps - 1) // season) % 2 == 1  # died in a famine block
    cache_mean = float(np.mean([f for f, _a, _e in results["cache"]]))
    for name in ("reactive", "wait-nocarry"):
        other_mean = float(np.mean([f for f, _a, _e in results[name]]))
        assert cache_mean >= 1.8 * other_mean


def test_cli_steps_default_to_benchmark_arena_steps() -> None:
    """079-6: the bench and ES CLIs use a None sentinel for --steps (explicit values still win), and
    cache-v1 resolves to its ARENA_STEPS 800 while arenas without one fall back to STEPS 400. The
    replay CLI already defaults --steps to None and falls back to the benchmark ARENA_STEPS."""
    from evolutionary_neural_networks.bench.__main__ import parse_args as bench_parse
    from evolutionary_neural_networks.bench.arena import BENCHMARKS, STEPS
    from evolutionary_neural_networks.es.__main__ import parse_args as es_parse

    assert bench_parse([]).steps is None and es_parse([]).steps is None
    assert bench_parse(["--steps", "123"]).steps == 123
    assert es_parse(["--steps", "7"]).steps == 7
    assert int(BENCHMARKS["cache-v1"].get("ARENA_STEPS", STEPS)) == 800
    assert int(BENCHMARKS["food-v1"].get("ARENA_STEPS", STEPS)) == 400


def test_eval_script_smoke_and_battery_check(tmp_path) -> None:
    """Tiny fixture checkpoint through the profile CLI; td_off reports unsupported instead of fake numbers."""
    from evolutionary_neural_networks.bench.arena import BENCHMARKS, Arena

    ep = _load_eval_module()
    ep.check_battery(ep.BATTERY)  # every battery arena exists on this branch
    with pytest.raises(SystemExit, match="near matches"):
        ep.check_battery(["memory-v9"])

    arena = Arena(_src(), ("growing",), steps=10, benchmark="memory-v1")
    tpl = arena.template(jax.random.PRNGKey(0))
    growing_idx = arena.names.index("growing")
    genome_params = {
        "type": jnp.full((2,), growing_idx, jnp.int32),
        "params": jax.tree.map(lambda x: jnp.stack([x, x]), tpl["params"]),
    }
    agents = [
        {"slot": 0, "type": "growing", "food": 3.0},
        {"slot": 1, "type": "growing", "food": 1.0},
    ]
    ckpt = tmp_path / "fixture.npz"
    snapshot.save_genomes(ckpt, arena.config, arena.names, genome_params, agents, shares={"growing": 1.0})
    out = tmp_path / "profile.json"
    rc = ep.main(
        [
            str(ckpt),
            "--top",
            "1",
            "--seeds",
            "0..1",
            "--steps",
            "25",
            "--arenas",
            "memory-v1,cache-v1",
            "--knockouts",
            "state_reset,msg_shuffled,td_off,learning_off,freeze_at_shift",
            "--batch",
            "2",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    result = json.loads(out.read_text())["checkpoints"][0]
    assert result["brain"] == "growing" and result["rows"] == [0]  # top row by agents food
    mem = result["arenas"]["memory-v1"]
    assert mem["status"] == "ok" and mem["denominator"] == 616.0  # edible only: 40 landmark + 576 target
    assert "median_share" in mem["arms"]["live"] and "trace" in mem["arms"]["live"]
    assert mem["arms"]["state_reset"]["status"] == "ok"
    assert mem["arms"]["msg_shuffled"]["status"] == "unsupported"  # solo arena (079-4)
    assert "solo arena" in mem["arms"]["msg_shuffled"]["reason"]
    assert mem["arms"]["freeze_at_shift"]["status"] == "unsupported"  # no shift on memory-v1
    assert mem["arms"]["td_off"]["status"] == "unsupported" and "TD" in mem["arms"]["td_off"]["reason"]
    # The fixture genome was built without carry inputs, so cache-v1 (ALLOW_CARRY) cannot apply it.
    assert result["arenas"]["cache-v1"]["status"] in ("incompatible", "error")
    with pytest.raises(SystemExit) as excinfo:
        ep.main(["--help"])
    assert excinfo.value.code == 0
    assert "memory-v1" in BENCHMARKS and "cache-v1" in BENCHMARKS
