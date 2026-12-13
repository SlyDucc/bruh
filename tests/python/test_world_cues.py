"""World tests for food cues, poison schedules, and motor-flip rules."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from world_helpers import _config

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")

from evolutionary_neural_networks.brains.actions import FOOD_ONLY_ACTIONS  # noqa: E402
from evolutionary_neural_networks.world.setup import build_world  # noqa: E402


def test_food_cues_poison_hurts_and_flips_on_schedule() -> None:
    """FOOD_CUES spawns Type A (1) and Type B (2); eating poison loses energy, and polarity flips every T steps."""
    c = _config(
        FOOD_PATCHES=0,
        FOOD_INITIAL_CELLS=40,
        FOOD_SPAWN_PER_STEP=2,
        FOOD_DECAY=0.0,
        FOOD_CUES=True,
        FOOD_CUE_FLIP_EVERY=4,
        FOOD_POISON_RATIO=1.0,
    )
    world = build_world(c, food=True, shares={"greedy": 1.0})
    ws = world.initialize(jax.random.PRNGKey(0))
    eg = np.asarray(ws.terrain.energy_gain)
    assert (eg == 1.0).sum() > 0 and (eg == 2.0).sum() > 0
    pol0 = float(ws.base_terrain.bits[2, 0])
    assert pol0 in (-1.0, 1.0)

    # Place agent 0 on a food cell and agent 1 on a poison cell; both eat.
    food_val, poison_val = (1.0, 2.0) if pol0 > 0 else (2.0, 1.0)
    fx, fy = np.argwhere(eg == food_val)[0]
    px, py = np.argwhere(eg == poison_val)[0]
    a = ws.agent_states
    n = a.alive.shape[0]
    cell = c["CELL_SIZE"]
    a = a.replace(
        alive=jnp.arange(n) < 2,
        energy=jnp.where(jnp.arange(n) < 2, 32.0, 0.0),
        pos_x=a.pos_x.at[0].set((fx + 0.5) * cell).at[1].set((px + 0.5) * cell),
        pos_y=a.pos_y.at[0].set((fy + 0.5) * cell).at[1].set((py + 0.5) * cell),
    )
    ws_test = ws.replace(agent_states=a)
    nxt, m = world.step(ws_test, None)
    # Agent 0 (food) gains energy and reports eat_gain > 0; agent 1 (poison) loses > 5 energy and reports eat_gain == 0.
    assert float(m["eat_gain"][0]) > 5.0 and float(m["eat_gain"][1]) == 0.0
    # After 3 more steps (total 4 steps), polarity flips cleanly.
    cur = nxt
    for _ in range(3):
        cur, _ = world.step(cur, None)
    assert float(cur.base_terrain.bits[2, 0]) == -pol0


def test_motor_flip_reverses_movement_and_flips_on_schedule() -> None:
    """MOTOR_FLIP multiplies movement by base_terrain.bits[2, 1..2] and negates both axes every T steps."""
    from agent_brains.brain import logits_to_actions

    from evolutionary_neural_networks.brains.actions import action_logits_size
    from evolutionary_neural_networks.brains.mixed import MixedBrain

    class _MoveEast:
        def __init__(self, cfg):
            self.cfg = cfg

        def initialize_carry(self, rng, input_shape):
            return jnp.zeros((1,))

        def init(self, rng, carry, obs):
            return {}

        def apply(self, params, carry, obs):
            return logits_to_actions(jnp.zeros(action_logits_size(self.cfg)).at[0].set(1.0), self.cfg), carry

    c = _config(FOOD_PATCHES=0, MOTOR_FLIP=True, MOTOR_FLIP_EVERY=3)
    world = build_world(c, food=True, shares={"still": 1.0})
    world.agent.network = MixedBrain({"east": _MoveEast(c)}, {"east": 1.0}, FOOD_ONLY_ACTIONS)
    ws = world.initialize(jax.random.PRNGKey(0))
    # Force (sx, sy) = (-1, +1) and place agent 0 in the middle of the map.
    bits = ws.base_terrain.bits.at[2, 1].set(-1.0).at[2, 2].set(1.0).at[2, 3].set(1.0)
    a = ws.agent_states
    n = a.alive.shape[0]
    mid = c["MAP_SIZE"] * c["CELL_SIZE"] / 2.0
    a = a.replace(
        alive=jnp.arange(n) == 0,
        energy=jnp.where(jnp.arange(n) == 0, 32.0, 0.0),
        pos_x=a.pos_x.at[0].set(mid),
        pos_y=a.pos_y.at[0].set(mid),
    )
    ws = ws.replace(base_terrain=ws.base_terrain.replace(bits=bits), agent_states=a)
    ws1, _ = world.step(ws, None)
    idx = int(np.flatnonzero(np.asarray(ws1.agent_states.alive))[0])
    assert float(ws1.agent_states.pos_x[idx]) == pytest.approx(mid - c["MOVE_SPEED"], abs=1e-4)
    ws2, _ = world.step(ws1, None)
    ws3, _ = world.step(ws2, None)
    # After step 3 (t: 0->1->2->3), signs flip to (+1, -1).
    assert float(ws3.base_terrain.bits[2, 1]) == 1.0 and float(ws3.base_terrain.bits[2, 2]) == -1.0


def test_food_cue_random_colours_vary_and_poison_matches_rule() -> None:
    """FOOD_CUE_RANDOM draws two per-episode colours in [-1, -0.25] U [0.25, 1] (>= 0.5 apart) and poisons one."""
    c = _config(
        FOOD_PATCHES=0,
        FOOD_INITIAL_CELLS=40,
        FOOD_SPAWN_PER_STEP=2,
        FOOD_DECAY=0.0,
        FOOD_CUES=True,
        FOOD_CUE_RANDOM=True,
        FOOD_CUE_FLIP_EVERY=0.0,
        FOOD_POISON_RATIO=0.25,
    )
    world = build_world(c, food=True, shares={"greedy": 1.0})
    seen_pairs = set()
    for s in range(6):
        ws = world.initialize(jax.random.PRNGKey(s))
        eg_a = float(ws.base_terrain.bits[2, 4])
        eg_b = float(ws.base_terrain.bits[2, 5])
        ca, cb = 2.0 * (eg_a - 1.0), 2.0 * (eg_b - 1.0)
        assert 0.25 - 1e-5 <= abs(ca) <= 1.0 + 1e-5 and 0.25 - 1e-5 <= abs(cb) <= 1.0 + 1e-5
        assert abs(ca - cb) >= 0.5 - 1e-5
        seen_pairs.add((round(ca, 3), round(cb, 3)))
    assert len(seen_pairs) >= 5  # colours vary across seeds

    ws = world.initialize(jax.random.PRNGKey(0))
    eg = np.asarray(ws.terrain.energy_gain)
    eg_a, eg_b = float(ws.base_terrain.bits[2, 4]), float(ws.base_terrain.bits[2, 5])
    pol = float(ws.base_terrain.bits[2, 0])
    food_eg, poison_eg = (eg_a, eg_b) if pol > 0 else (eg_b, eg_a)
    fx, fy = np.argwhere(np.isclose(eg, food_eg, atol=1e-4))[0]
    px, py = np.argwhere(np.isclose(eg, poison_eg, atol=1e-4))[0]
    a = ws.agent_states
    n = a.alive.shape[0]
    cell = c["CELL_SIZE"]
    a = a.replace(
        alive=jnp.arange(n) < 2,
        energy=jnp.where(jnp.arange(n) < 2, 32.0, 0.0),
        pos_x=a.pos_x.at[0].set((fx + 0.5) * cell).at[1].set((px + 0.5) * cell),
        pos_y=a.pos_y.at[0].set((fy + 0.5) * cell).at[1].set((py + 0.5) * cell),
    )
    nxt, m = world.step(ws.replace(agent_states=a), None)
    assert float(m["eat_gain"][0]) > 5.0 and float(m["eat_gain"][1]) == 0.0
    # After stepping, energy_gain stays unclipped on occupied cells (matches eg_a or eg_b).
    eg_nxt = np.asarray(nxt.terrain.energy_gain)
    occ = eg_nxt > 0.0
    assert occ.any()
    assert np.all(np.isclose(eg_nxt[occ], eg_a, atol=1e-4) | np.isclose(eg_nxt[occ], eg_b, atol=1e-4))
