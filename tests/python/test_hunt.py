"""PRED_BEHAVIOR (flee prey and static tough food) and the hunt-v1 and nut-v1 arenas (ADR 0010)."""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.bench import arena as arena_module
from evolutionary_neural_networks.bench.arena import BENCHMARKS, Arena, arena_config
from evolutionary_neural_networks.brains import reference
from evolutionary_neural_networks.world.config import food_world_config
from evolutionary_neural_networks.world.setup import _clamp_nonneg_hit, build_world

HIT_AT_ZERO = 7.0 * np.exp(-0.1 * 0.08)  # HIT_STRENGTH * exp(-(d + 0.1) * HIT_DISTANCE_DECAY) at d = 0


def _arena(benchmark: str, num_alive: int | None = None, steps: int = 60) -> Arena:
    config = food_world_config(num_agents=8, map_size=32)
    return Arena(config, ("hunter",), steps=steps, benchmark=benchmark, num_alive=num_alive)


def _group(arena: Arena):
    genome = arena.genome("hunter", arena.template(jax.random.PRNGKey(0)))
    k = arena.num_alive
    return jax.vmap(arena._prepare)(jax.tree.map(lambda x: jnp.broadcast_to(x, (k, *jnp.shape(x))), genome))


def _start(arena: Arena, seed: int = 0, energy: float = 1000.0):
    """The arena's world with `num_alive` agents with `energy` each, and the other bots far away."""
    ws = arena.world.initialize(jax.random.PRNGKey(seed))
    a = ws.agent_states
    alive = jnp.arange(a.alive.shape[0]) < arena.num_alive
    a = a.replace(alive=alive, energy=jnp.where(alive, energy, 0.0), genome_params=None)
    far = 100.0 + 12.0 * jnp.arange(ws.bot_states.pos_x.shape[0])
    b = ws.bot_states.replace(pos_x=far, pos_y=far[::-1])
    return ws.replace(agent_states=a, bot_states=b, t=jnp.int32(ws.t))


def _stack_on_bot0(ws, offsets: list[float]):
    """Puts one agent per offset (in pixels, along x) next to bot 0."""
    a, b = ws.agent_states, ws.bot_states
    n = len(offsets)
    x = a.pos_x.at[:n].set(b.pos_x[0] + jnp.asarray(offsets))
    y = a.pos_y.at[:n].set(b.pos_y[0])
    return ws.replace(agent_states=a.replace(pos_x=x, pos_y=y))


_MAX_ROLLOUT_STEPS = 80  # longest rollout in this file; the runner scans this far and masks
_RUNNERS: dict = {}
_BOT_JIT: dict = {}
_STEP_JIT: dict = {}


def _arena_key(arena: Arena, k: int):
    """Fingerprint of the arena config bits that change the compiled step."""
    c = arena.config
    return (c.get("PRED_BEHAVIOR"), c.get("HIT_AGENTS"), c.get("PRED_REGEN"), k)


def _runner(arena: Arena, k: int):
    """Return a cached jitted rollout runner; `steps` is a traced argument."""
    key = _arena_key(arena, k)
    if key not in _RUNNERS:

        def run(ws, group, steps):
            def body(ws, i):
                timer = ws.bot_states.memory[:, 0]
                food_before = ws.terrain.energy_amt.sum()
                stepped, _ = arena._step_fast(ws, group)
                killed = (timer <= 1e-6) & (stepped.bot_states.memory[:, 0] >= 0.99)
                gain = jnp.where(killed.any(), stepped.terrain.energy_amt.sum() - food_before, 0.0)
                live = i < steps
                ws = jax.tree.map(lambda new, old: jnp.where(live, new, old), stepped, ws)
                out = (
                    jnp.where(live, killed.sum(), 0),
                    ws.bot_states.pos_x[0],
                    ws.bot_states.pos_y[0],
                    jnp.where(live, gain, 0.0),
                )
                return ws, out

            final, (kills, bx, by, gain) = jax.lax.scan(body, ws, jnp.arange(_MAX_ROLLOUT_STEPS))
            return final, kills, bx, by, gain

        _RUNNERS[key] = jax.jit(run)
    return _RUNNERS[key]


def _bot_jit(arena: Arena):
    """Return a cached jitted `bot_update` for this arena config."""
    key = _arena_key(arena, 0)
    if key not in _BOT_JIT:
        _BOT_JIT[key] = jax.jit(lambda ws: arena.world.bot_update(ws, {}))
    return _BOT_JIT[key]


def _world_step_jit(arena: Arena):
    """Return a cached jitted `World.step` for this arena config."""
    key = _arena_key(arena, 0)
    if key not in _STEP_JIT:
        _STEP_JIT[key] = jax.jit(lambda ws: arena.world.step(ws, None))
    return _STEP_JIT[key]


def _rollout(arena: Arena, ws, steps: int):
    """Steps `steps` times on the fast path; returns (final ws, kills, bot-0 positions, terrain food gain at kills)."""
    assert steps <= _MAX_ROLLOUT_STEPS
    ws, kills, bx, by, gain = _runner(arena, arena.num_alive)(ws, _group(arena), jnp.int32(steps))
    return ws, int(kills[:steps].sum()), np.asarray(bx[:steps]), np.asarray(by[:steps]), float(gain[:steps].max())


def test_pred_behavior_default_is_hunt_and_unknown_values_raise() -> None:
    assert food_world_config()["PRED_BEHAVIOR"] == "hunt"
    assert "PRED_BEHAVIOR" not in BENCHMARKS["pred-v2"]
    assert BENCHMARKS["hunt-v1"]["PRED_BEHAVIOR"] == "flee" and BENCHMARKS["nut-v1"]["PRED_BEHAVIOR"] == "static"
    for name in ("hunt-v1-ctrl", "nut-v1-ctrl"):
        assert BENCHMARKS[name]["ARENA_NUM_ALIVE"] == 1
    config = arena_config(food_world_config(num_agents=16, map_size=32), "hunt-v1")
    config["PRED_BEHAVIOR"] = "sprint"
    with pytest.raises(ValueError, match="PRED_BEHAVIOR"):
        build_world(config, food=True, shares={"forager": 1.0})


def test_flee_prey_runs_away_and_never_bites(monkeypatch) -> None:
    ar = _arena("hunt-v1", num_alive=1)
    ws = _stack_on_bot0(_start(ar), [10.0])  # inside the prey's sight (24 px) and a hunter's bite range (12 px)
    d0 = 10.0
    after = _bot_jit(ar)(ws)
    d1 = float(jnp.abs(after.bot_states.pos_x[0] - after.agent_states.pos_x[0]))
    assert d1 == pytest.approx(d0 + float(ar.config["PRED_SPEED"]), abs=1e-3)  # one step straight away
    assert float(after.agent_states.energy[0]) == 1000.0

    # The same setup with a hunting bot bites, so the check above can fail.
    monkeypatch.setitem(BENCHMARKS["hunt-v1"], "PRED_BEHAVIOR", "hunt")
    hunt = _arena("hunt-v1", num_alive=1)
    ws = _stack_on_bot0(_start(hunt), [10.0])
    assert float(_bot_jit(hunt)(ws).agent_states.energy[0]) < 1000.0


def test_static_bot_never_moves_or_bites() -> None:
    ar = _arena("nut-v1", num_alive=1)
    ws = _stack_on_bot0(_start(ar), [3.0])
    x0, y0 = np.asarray(ws.bot_states.pos_x), np.asarray(ws.bot_states.pos_y)
    bot = _bot_jit(ar)
    for _ in range(20):
        ws = bot(ws)
    np.testing.assert_array_equal(np.asarray(ws.bot_states.pos_x), x0)
    np.testing.assert_array_equal(np.asarray(ws.bot_states.pos_y), y0)
    assert float(ws.agent_states.energy[0]) == 1000.0


def test_close_range_damage_matches_the_benchmark_arithmetic() -> None:
    for name in ("hunt-v1", "nut-v1"):
        spec = BENCHMARKS[name]
        assert spec["HIT_STRENGTH"] == 7.0 and spec["HIT_DISTANCE_DECAY"] == 0.08
        assert spec["PRED_REGEN"] >= 2 * HIT_AT_ZERO if name == "hunt-v1" else spec["PRED_REGEN"] >= HIT_AT_ZERO
    assert 3 * HIT_AT_ZERO > BENCHMARKS["hunt-v1"]["PRED_REGEN"]
    assert 2 * HIT_AT_ZERO > BENCHMARKS["nut-v1"]["PRED_REGEN"]


@pytest.mark.parametrize(
    ("benchmark", "n", "expect_kill"),
    [
        ("hunt-v1", 1, False),
        ("hunt-v1", 2, False),
        ("hunt-v1", 3, True),
        ("nut-v1", 1, False),
        ("nut-v1", 2, True),
    ],
)
def test_hitters_need_enough_agents_to_kill(monkeypatch, benchmark: str, n: int, expect_kill: bool) -> None:
    monkeypatch.setattr(reference, "HUNTER_MIN_ALLIES", 0)  # hit with no ally in view: tests the physics only
    ar = _arena(benchmark, num_alive=n)
    ws = _stack_on_bot0(_start(ar), [1.0 + i for i in range(n)])
    _, kills, _, _, gain = _rollout(ar, ws, 80)
    assert (kills > 0) == expect_kill, f"{benchmark} with {n} hitters"
    if expect_kill:
        assert gain > 200.0  # the carcass (256) lands on the map, less what the agents eat that step


def test_static_nut_stays_in_place_while_cracked(monkeypatch) -> None:
    monkeypatch.setattr(reference, "HUNTER_MIN_ALLIES", 0)
    ar = _arena("nut-v1", num_alive=2)
    ws = _stack_on_bot0(_start(ar), [1.0, 2.0])
    x0, y0 = float(ws.bot_states.pos_x[0]), float(ws.bot_states.pos_y[0])
    _, kills, bx, by, _ = _rollout(ar, ws, 12)
    assert kills == 0 and np.all(bx == x0) and np.all(by == y0)


@pytest.mark.parametrize(("benchmark", "n", "steps"), [("nut-v1", 2, 20), ("hunt-v1", 3, 10)])
def test_agents_survive_cracking_with_the_real_start_energy(benchmark: str, n: int, steps: int) -> None:
    """The hunter's own ally rule (no patch): the hits kill the bot, and they never hurt the hitters."""
    ar = _arena(benchmark, num_alive=n)
    ws = _stack_on_bot0(_start(ar, energy=float(ar.config["INITIAL_ENERGY"])), [1.0 + i for i in range(n)])
    ws, kills, _, _, gain = _rollout(ar, ws, steps)
    assert kills == 1 and gain > 200.0
    assert bool(ws.agent_states.alive[:n].all())
    assert float(ws.agent_states.energy[:n].min()) > 0.0


def test_hit_agents_flag_controls_damage_between_agents(monkeypatch) -> None:
    ar = _arena("nut-v1", num_alive=2)
    ws = _stack_on_bot0(_start(ar), [1.0, 2.0])
    ws, _, _, _, _ = _rollout(ar, ws, 3)
    assert float(ws.agent_states.energy[:2].min()) > 1000.0 - 3 * 3.0  # HIT_COST, life, and food only
    monkeypatch.setitem(BENCHMARKS["nut-v1"], "HIT_AGENTS", True)
    old = _arena("nut-v1", num_alive=2)
    ws = _stack_on_bot0(_start(old), [1.0, 2.0])
    ws, _, _, _, _ = _rollout(old, ws, 3)
    assert float(ws.agent_states.energy[:2].max()) < 1000.0 - 3 * 6.0  # the allies hit each other


def test_hit_is_capped_by_hit_max() -> None:
    @dataclasses.dataclass
    class Act:
        hit: float

        def replace(self, **kw):
            return dataclasses.replace(self, **kw)

    class Brain:
        @staticmethod
        def apply(genome, carry, obs):
            return Act(hit=obs), carry

    capped, uncapped = Brain(), Brain()
    _clamp_nonneg_hit(capped, 1.0)
    _clamp_nonneg_hit(uncapped)
    assert [capped.apply(None, None, v)[0].hit for v in (5.0, 0.4, -2.0)] == [1.0, 0.4, 0.0]
    assert [uncapped.apply(None, None, v)[0].hit for v in (5.0, 0.4, -2.0)] == [5.0, 0.4, 0.0]
    for name in ("hunt-v1", "hunt-v1-ctrl", "nut-v1", "nut-v1-ctrl"):
        assert BENCHMARKS[name]["HIT_MAX"] == 1.0 and BENCHMARKS[name]["HIT_AGENTS"] is False


def test_flee_prey_under_an_agent_still_moves() -> None:
    ar = _arena("hunt-v1", num_alive=1)
    ws = _stack_on_bot0(_start(ar), [0.0])  # the agent sits exactly on the prey
    after = _bot_jit(ar)(ws)
    moved = np.hypot(
        float(after.bot_states.pos_x[0] - ws.bot_states.pos_x[0]),
        float(after.bot_states.pos_y[0] - ws.bot_states.pos_y[0]),
    )
    assert moved == pytest.approx(float(ar.config["PRED_SPEED"]), abs=1e-3)


@pytest.mark.parametrize(("benchmark", "n", "steps"), [("hunt-v1", 3, 8), ("nut-v1", 2, 24)])
def test_fast_step_matches_world_step_through_a_kill(benchmark: str, n: int, steps: int) -> None:
    """Hits, the kill, the carcass drop, and the respawn timer: the fast step and `World.step` give the same state."""
    ar = _arena(benchmark, num_alive=n)
    genome = ar.genome("hunter", ar.template(jax.random.PRNGKey(0)))
    ws0 = _stack_on_bot0(_start(ar, energy=float(ar.config["INITIAL_ENERGY"])), [1.0 + i for i in range(n)])
    slots = ws0.agent_states.alive.shape[0]
    slow = ws0.replace(
        agent_states=ws0.agent_states.replace(
            genome_params=jax.tree.map(lambda x: jnp.broadcast_to(x, (slots, *jnp.shape(x))), genome)
        )
    )
    fast, _, _, _, _ = _rollout(ar, ws0, steps)
    killed = 0
    step_jit = _world_step_jit(ar)
    for _ in range(steps):
        slow, metrics = step_jit(slow)
        killed += int(metrics["pred_kills"])
    assert killed == 1
    for name in ("energy", "pos_x", "pos_y", "memory"):
        np.testing.assert_allclose(
            np.asarray(getattr(fast.bot_states, name)), np.asarray(getattr(slow.bot_states, name)), atol=1e-3
        )
    np.testing.assert_allclose(
        np.asarray(fast.terrain.energy_amt), np.asarray(slow.terrain.energy_amt), atol=1e-2, rtol=1e-4
    )
    np.testing.assert_allclose(
        np.asarray(fast.agent_states.energy[:n]), np.asarray(slow.agent_states.energy[:n]), atol=1e-2, rtol=1e-4
    )
    assert arena_module.REFERENCE_BRAINS == ("random", "still", "greedy", "forager")  # hunter stays out of ES logs


@pytest.mark.parametrize("bad", [{"HIT_DISTANCE_DECAY": 0.0}, {"PUSH_SPEED": 1.0}])
def test_hit_agents_off_rejects_configs_it_cannot_honor(bad) -> None:
    from evolutionary_neural_networks.world.setup import no_agent_hits_rules

    config = {"HIT_AGENTS": False, "HIT_DISTANCE_DECAY": 0.08, "PUSH_SPEED": 0.0, **bad}
    with pytest.raises(ValueError):
        no_agent_hits_rules(object(), config)


def test_v2_arenas_are_scarce_and_keep_the_group_rule() -> None:
    import math

    one_hit = 7.0 * math.exp(-0.1 * 0.08)  # an agent on top of the bot at full hit
    for name in ("hunt-v2", "nut-v2", "nut-v2-pair"):
        b = BENCHMARKS[name]
        assert b["FOOD_SPAWN_PER_STEP"] == 1 and b["FOOD_PATCHES"] == 0
        assert 0.25 * b["PRED_CARCASS_FOOD"] <= b["FOOD_MAX_PER_CELL"]  # the carcass middle cell is never clipped
        assert b["HIT_AGENTS"] is False and b["HIT_MAX"] == 1.0
    assert BENCHMARKS["nut-v2"]["PRED_REGEN"] >= one_hit  # 1 agent never cracks a nut
    assert BENCHMARKS["hunt-v2"]["PRED_REGEN"] >= 2 * one_hit  # 1 or 2 agents never kill a prey
    assert BENCHMARKS["nut-v2-pair"]["ARENA_NUM_ALIVE"] == 2 and BENCHMARKS["nut-v2-ctrl"]["ARENA_NUM_ALIVE"] == 1
