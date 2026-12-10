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
    cache = BENCHMARKS["cache-v1"]
    assert cache["ALLOW_CARRY"] is True and cache["MAX_ENERGY"] == 104.0
    assert cache["CARRY_CAPACITY"] == 56.0  # documented pick from the goal range 48..64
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
    checked with an absolute tolerance of 1.0 energy unit for float32 counter storage over 130 steps.
    """
    from evolutionary_neural_networks.bench.arena import Arena

    arena = Arena(_src(), ("growing",), steps=130, benchmark="cache-v1", num_alive=4)
    tpl = arena.template(jax.random.PRNGKey(0))
    genome = arena.genome("growing", tpl)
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
        cell_food = ws.terrain.energy_amt[sy, sx]
        stocked = jnp.maximum(cell_food, 100.0)
        ws = ws.replace(
            agent_states=a.replace(
                alive=alive0,
                energy=jnp.where(alive0, 100.0, 0.0),
                genome_params=None,
                pos_x=a.pos_x.at[:k].set(a.pos_x[0]),
                pos_y=a.pos_y.at[:k].set(a.pos_y[0]),
            ),
            terrain=ws.terrain.replace(energy_amt=ws.terrain.energy_amt.at[sy, sx].set(stocked)),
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

        _, (residual, alive_n) = jax.lax.scan(body, (ws, jnp.asarray(0.0, jnp.float32)), None, arena.steps)
        return residual, alive_n[-1], stacked

    fn = jax.jit(jax.vmap(one))
    g_batch = jax.tree.map(lambda x: jnp.stack([x, x]), genome)
    keys = jnp.stack([jax.random.PRNGKey(1_000_000 + s) for s in (0, 1)])
    residual, alive_end, stacked = jax.device_get(fn(g_batch, keys))
    assert np.all(np.asarray(stacked))  # all alive agents really share one cell
    assert np.all(np.asarray(alive_end) == k)  # no deaths: the fixture keeps every agent alive for 130 steps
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
            "state_reset,msg_shuffled,td_off,learning_off",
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
    assert mem["status"] == "ok" and mem["denominator"] > 0
    assert "median_share" in mem["arms"]["live"] and "trace" in mem["arms"]["live"]
    assert mem["arms"]["state_reset"]["status"] == "ok"
    assert mem["arms"]["td_off"]["status"] == "unsupported" and "TD" in mem["arms"]["td_off"]["reason"]
    # The fixture genome was built without carry inputs, so cache-v1 (ALLOW_CARRY) cannot apply it.
    assert result["arenas"]["cache-v1"]["status"] in ("incompatible", "error")
    with pytest.raises(SystemExit) as excinfo:
        ep.main(["--help"])
    assert excinfo.value.code == 0
    assert "memory-v1" in BENCHMARKS and "cache-v1" in BENCHMARKS
