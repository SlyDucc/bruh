"""Hand-written reference brains with no parameters, for benchmarks and as viewer opponents.

- random: uniform random action outputs (the floor).
- still: all outputs zero, so it never moves or eats (shows the cost of living alone).
- greedy: walks to the nearest food cell it can see and always eats (a practical ceiling).
- forager, hunter, cache, and oracle: the stronger scripted references. The hunter chases and hits bots (hunt/nut
  arenas), the cache stores food in plenty and spends it in famine (cache-v1), and the oracle is a forager/hunter
  that a caller may inform about one privileged fact per episode (the G1 oracle-vs-mute gate).

They have the same interface as JaxLife's Flax brains (initialize_carry, init, apply), so MixedBrain can hold them.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from agent_brains.brain import logits_to_actions  # JaxLife

from evolutionary_neural_networks.brains.actions import action_logits_size

HUNTER_HIT_RANGE = 1.5  # cells: `HunterBrain` hits a bot at or inside this distance
HUNTER_MIN_ALLIES = 1  # other agents in view that `HunterBrain` needs before it hits
TERRAIN_FIELDS = 7  # TerrainState.to_obs: energy_amt, move_cost, push_cost, energy_gain, message, reproduce, max


class _NoParams:
    def __init__(self, config: dict):
        self.config = config

    def init(self, rng, carry, obs):
        return {}

    @staticmethod
    def initialize_carry(rng, input_shape):
        return jnp.zeros((1,), jnp.float32)


class StillBrain(_NoParams):
    def apply(self, params, carry, obs):
        return logits_to_actions(jnp.zeros(action_logits_size(self.config)), self.config), carry


class RandomBrain(_NoParams):
    """The carry is a PRNG key, split each step."""

    @staticmethod
    def initialize_carry(rng, input_shape):
        return rng

    def apply(self, params, carry, obs):
        key, sub = jax.random.split(carry)
        logits = jax.random.uniform(sub, (action_logits_size(self.config),), minval=-1.0, maxval=1.0)
        return logits_to_actions(logits, self.config), key


def food_grid(obs, config: dict) -> jnp.ndarray:
    """Food (terrain energy) in the agent's view as [dy, dx] around its cell, from the flattened grid observation.

    JaxLife builds the view with meshgrid (rows are y, columns are x) and then concatenates the 7 terrain
    fields per row, so row i of the flat grid is [energy x 9, move_cost x 9, ...].
    """
    side = 2 * config["TERRAIN_VIEW_RANGE"] + 1
    return obs.grid.reshape(side, TERRAIN_FIELDS, side)[:, 0, :]


def water_grid(obs, config: dict) -> jnp.ndarray:
    """1 where the agent's view shows water (move_cost at least WATER_MOVE_COST), else 0, as [dy, dx]."""
    from evolutionary_neural_networks.world.config import WATER_MOVE_COST

    side = 2 * config["TERRAIN_VIEW_RANGE"] + 1
    move_cost = obs.grid.reshape(side, TERRAIN_FIELDS, side)[:, 1, :]
    return (move_cost >= WATER_MOVE_COST).astype(jnp.float32)


def cue_grid(obs, config: dict) -> jnp.ndarray:
    """Item cue colour in [-1, 1] (0 for empty), as [dy, dx], decoded from terrain.energy_gain.

    Fixed-cue worlds (FOOD_CUE_RANDOM False) map 1.0 -> +1 (Type A) and 2.0 -> -1 (Type B).
    Random-cue worlds encode c in [-1, 1] as 1.0 + 0.5 * c in [0.5, 1.5] (0.0 = empty).
    """
    side = 2 * config["TERRAIN_VIEW_RANGE"] + 1
    eg = obs.grid.reshape(side, TERRAIN_FIELDS, side)[:, 3, :]
    if config.get("FOOD_CUE_RANDOM"):
        return jnp.where(eg >= 0.25, 2.0 * (eg - 1.0), 0.0)
    return jnp.where(eg >= 1.5, -1.0, jnp.where(eg >= 0.5, 1.0, 0.0))


class GreedyBrain(_NoParams):
    def apply(self, params, carry, obs):
        r, cell = self.config["TERRAIN_VIEW_RANGE"], self.config["CELL_SIZE"]
        food = food_grid(obs, self.config)
        offsets = jnp.arange(-r, r + 1)
        dy, dx = jnp.meshgrid(offsets, offsets, indexing="ij")
        # Nearest food first (ties go to more food): travel costs energy, so far-away riches can starve it.
        score = jnp.where(food > 0.5, 100.0 - jnp.hypot(dx, dy) + 0.001 * food, -1.0)
        best = jnp.argmax(score)
        tx, ty = dx.reshape(-1)[best], dy.reshape(-1)[best]
        px, py = obs.self[2], obs.self[3]  # AgentState.to_obs: log energy, log age, pos_x, pos_y, ...
        has_food = score.reshape(-1)[best] > 0
        target_x = (jnp.floor(px / cell) + tx + 0.5) * cell
        target_y = (jnp.floor(py / cell) + ty + 0.5) * cell
        logits = jnp.zeros(action_logits_size(self.config))
        logits = logits.at[0].set(jnp.where(has_food, jnp.clip((target_x - px) / 2.0, -1.0, 1.0), 0.0))
        logits = logits.at[1].set(jnp.where(has_food, jnp.clip((target_y - py) / 2.0, -1.0, 1.0), 0.0))
        logits = logits.at[3].set(1.0)  # always eat; eating costs nothing in JaxLife
        return logits_to_actions(logits, self.config), carry


class ForagerBrain(_NoParams):
    """Stronger scripted reference: chases rich visible food, sweeps when empty, slides around water, adapts to flips.

    - Scores visible edible food by `food / (1 + 0.8 * dist)` so it leaves nearly-empty cells for rich ones.
    - When no edible food is visible, pauses briefly (4 steps) if it recently saw food (waiting for a patch
      spawn), then sweeps along a torus-covering diagonal `(1.0, 0.69)`, turning on a water shore or after 96
      sweep steps.
    - When WATER_BODIES > 0, checks whether the next step enters water and slides along the open axis (or turns).
    - On FOOD_CUES worlds, flips its preferred cue (+1/-1) after any poison bite (energy drop > 3 while eating)
      and eats only cells matching its current guess (zero hidden-state cheating).
    - On MOTOR_FLIP worlds, infers each axis sign (sx, sy) in one step from wrapped displacement vs last move.
    """

    @staticmethod
    def initialize_carry(rng, input_shape):
        return {
            "cue": jnp.asarray(1.0, jnp.float32),
            "good_cue": jnp.asarray(99.0, jnp.float32),
            "bad_cue": jnp.asarray(99.0, jnp.float32),
            "last_cell_cue": jnp.asarray(0.0, jnp.float32),
            "last_cell_food": jnp.asarray(0.0, jnp.float32),
            "sx": jnp.asarray(1.0, jnp.float32),
            "sy": jnp.asarray(1.0, jnp.float32),
            "hx": jnp.asarray(1.0, jnp.float32),
            "hy": jnp.asarray(0.69, jnp.float32),  # incommensurate diagonal sweeps torus with max area/energy
            "sweep": jnp.asarray(0, jnp.int32),
            "empty": jnp.asarray(0, jnp.int32),
            "seen": jnp.asarray(0, jnp.int32),
            "last_energy": jnp.asarray(0.0, jnp.float32),
            "last_pos": jnp.zeros((2,), jnp.float32),
            "last_cmd": jnp.zeros((2,), jnp.float32),
            "started": jnp.asarray(0.0, jnp.float32),
        }

    def apply(self, params, carry, obs):
        r, cell = self.config["TERRAIN_VIEW_RANGE"], self.config["CELL_SIZE"]
        world_size = float(self.config["MAP_SIZE"] * cell)
        half = 0.5 * world_size
        food = food_grid(obs, self.config)
        energy = jnp.exp(obs.self[0])
        px, py = obs.self[2], obs.self[3]
        started = carry["started"] > 0.5

        cue = carry["cue"]
        good_cue, bad_cue = carry["good_cue"], carry["bad_cue"]
        cell_cue = jnp.asarray(0.0, jnp.float32)
        if self.config.get("FOOD_CUES"):
            last_ate = obs.self[4 + 3] > 0.5  # Action.to_repr index 3 is eat
            cgrid = cue_grid(obs, self.config)
            cell_cue = cgrid[r, r]
            if self.config.get("FOOD_CUE_RANDOM"):
                age = jnp.exp(obs.self[1])
                base_cost = (
                    float(self.config["LIFE_COST"])
                    + age / float(self.config["AGE_COST"])
                    + float(self.config["EAT_COST"])
                    + float(self.config["MOVE_COST"])
                )
                d_e = energy - carry["last_energy"]
                tasted = started & last_ate & (carry["last_cell_food"] > 4.0)
                ate_good = (d_e + base_cost) > 0.5 * float(self.config["EAT_RATE"]) * carry["last_cell_food"]
                lc = carry["last_cell_cue"]
                good_cue = jnp.where(
                    tasted & ate_good,
                    lc,
                    jnp.where(tasted & (~ate_good) & (jnp.abs(good_cue - lc) < 0.15), 99.0, good_cue),
                )
                bad_cue = jnp.where(
                    tasted & (~ate_good),
                    lc,
                    jnp.where(tasted & ate_good & (jnp.abs(bad_cue - lc) < 0.15), 99.0, bad_cue),
                )
                know_good = good_cue < 10.0
                know_bad = bad_cue < 10.0
                edible_mask = jnp.where(
                    know_good,
                    jnp.abs(cgrid - good_cue) < 0.15,
                    jnp.where(know_bad, jnp.abs(cgrid - bad_cue) >= 0.15, jnp.ones_like(cgrid, dtype=bool)),
                )
                target_food = jnp.where(edible_mask & (food > 0.5), food, 0.0)
                eat_now = edible_mask[r, r] & (food[r, r] > 0.5)
            else:
                poisoned = started & last_ate & ((energy - carry["last_energy"]) < -3.0)
                cue = jnp.where(poisoned, -cue, cue)
                target_food = jnp.where(cgrid * cue > 0.0, food, 0.0)
                eat_now = (cgrid[r, r] * cue) > 0.0
        else:
            target_food = food
            eat_now = jnp.asarray(True)

        sx, sy = carry["sx"], carry["sy"]
        if self.config.get("MOTOR_FLIP"):
            dx_obs = (px - carry["last_pos"][0] + half) % world_size - half
            dy_obs = (py - carry["last_pos"][1] + half) % world_size - half
            ok_x = started & (jnp.abs(carry["last_cmd"][0]) > 0.1) & (jnp.abs(dx_obs) > 0.05)
            ok_y = started & (jnp.abs(carry["last_cmd"][1]) > 0.1) & (jnp.abs(dy_obs) > 0.05)
            sx = jnp.where(ok_x, jnp.where(dx_obs * carry["last_cmd"][0] > 0.0, 1.0, -1.0), sx)
            sy = jnp.where(ok_y, jnp.where(dy_obs * carry["last_cmd"][1] > 0.0, 1.0, -1.0), sy)

        offsets = jnp.arange(-r, r + 1)
        dy, dx = jnp.meshgrid(offsets, offsets, indexing="ij")
        dist = jnp.hypot(dx, dy)
        # Value per travel step: leave drained cells (< 2 energy) when richer food is in view.
        score = jnp.where(target_food > 0.5, target_food / (1.0 + 0.8 * dist), -1.0)
        best = jnp.argmax(score)
        tx, ty = dx.reshape(-1)[best], dy.reshape(-1)[best]
        has_food = score.reshape(-1)[best] > 0
        target_x = (jnp.floor(px / cell) + tx + 0.5) * cell
        target_y = (jnp.floor(py / cell) + ty + 0.5) * cell
        chase_x = jnp.clip((target_x - px) / 2.0, -1.0, 1.0)
        chase_y = jnp.clip((target_y - py) / 2.0, -1.0, 1.0)

        # Wait briefly (4 steps) at a recently active patch before launching a torus-covering sweep.
        seen = jnp.where(has_food, jnp.int32(1), carry["seen"])
        empty = jnp.where(has_food, jnp.int32(0), carry["empty"] + jnp.int32(1))
        wait_patch = (~has_food) & (seen > 0) & (empty <= 4)
        sweeping = (~has_food) & (~wait_patch)

        hx, hy = carry["hx"], carry["hy"]
        sweep = jnp.where(sweeping, carry["sweep"] + jnp.int32(1), jnp.int32(0))
        turn = sweeping & (sweep >= 96)
        hx = jnp.where(turn, -carry["hy"], hx)
        hy = jnp.where(turn, carry["hx"], hy)
        sweep = jnp.where(turn, jnp.int32(0), sweep)

        raw_x = jnp.where(has_food, chase_x, jnp.where(wait_patch, 0.0, hx))
        raw_y = jnp.where(has_food, chase_y, jnp.where(wait_patch, 0.0, hy))

        # Slide around water if the next step enters a water cell.
        if self.config.get("WATER_BODIES", 0) > 0:
            wgrid = water_grid(obs, self.config)
            speed = float(self.config["MOVE_SPEED"])
            cx0 = jnp.floor(px / cell).astype(jnp.int32)
            cy0 = jnp.floor(py / cell).astype(jnp.int32)

            def is_wet(mx, my):
                dcx = jnp.clip(jnp.floor((px + speed * mx) / cell).astype(jnp.int32) - cx0, -r, r)
                dcy = jnp.clip(jnp.floor((py + speed * my) / cell).astype(jnp.int32) - cy0, -r, r)
                return wgrid[r + dcy, r + dcx] > 0.5

            blocked = is_wet(raw_x, raw_y)
            slide_x = ~is_wet(raw_x, 0.0) & (jnp.abs(raw_x) > 0.1)
            slide_y = ~is_wet(0.0, raw_y) & (jnp.abs(raw_y) > 0.1)
            alt_x = jnp.where(slide_x, raw_x, jnp.where(slide_y, 0.0, -raw_y))
            alt_y = jnp.where(slide_x, 0.0, jnp.where(slide_y, raw_y, raw_x))
            raw_x = jnp.where(blocked, alt_x, raw_x)
            raw_y = jnp.where(blocked, alt_y, raw_y)
            shore_turn = blocked & sweeping
            hx = jnp.where(shore_turn, -hy, hx)
            hy = jnp.where(shore_turn, carry["hx"], hy)

        cmd_x, cmd_y = raw_x * sx, raw_y * sy
        hit_val = jnp.asarray(0.0, jnp.float32)
        if int(self.config.get("PREDATORS", 0)) > 0 and obs.bots.shape[0] > 0:
            b0 = obs.bots[0]
            b_energy = jnp.maximum(jnp.exp(b0[0]) - 1e-4, 0.0)
            b_seen = b_energy > 1e-3
            b_dx, b_dy = b0[1], b0[2]
            b_dist = jnp.hypot(b_dx, b_dy)
            # Hit whenever a predator is within strike range; if alone, flee away while striking; if an ally is
            # visible nearby, hold ground/engage so two agents physically defeat the predator together.
            ally_seen = (
                jnp.any(jnp.maximum(jnp.exp(obs.agents[:, 0]) - 1e-4, 0.0) > 1e-3)
                if obs.agents.shape[0] > 0
                else jnp.asarray(False)
            )
            hit_val = jnp.where(b_seen & (b_dist <= 2.2 * cell), 1.0, 0.0)
            flee = b_seen & (~ally_seen) & (b_dist <= 2.4 * cell)
            b_norm = jnp.maximum(b_dist, 1e-5)
            flee_x = jnp.clip(-b_dx / b_norm, -1.0, 1.0) * sx
            flee_y = jnp.clip(-b_dy / b_norm, -1.0, 1.0) * sy
            cmd_x = jnp.where(flee, flee_x, cmd_x)
            cmd_y = jnp.where(flee, flee_y, cmd_y)
        logits = jnp.zeros(action_logits_size(self.config))
        logits = logits.at[0].set(cmd_x)
        logits = logits.at[1].set(cmd_y)
        logits = logits.at[3].set(jnp.where(eat_now, 1.0, -1.0))
        if int(self.config.get("PREDATORS", 0)) > 0:
            logits = logits.at[5].set(hit_val)
        new_carry = {
            "cue": cue,
            "good_cue": good_cue,
            "bad_cue": bad_cue,
            "last_cell_cue": cell_cue,
            "last_cell_food": food[r, r],
            "sx": sx,
            "sy": sy,
            "hx": hx,
            "hy": hy,
            "sweep": sweep,
            "empty": empty,
            "seen": seen,
            "last_energy": energy,
            "last_pos": jnp.array([px, py], jnp.float32),
            "last_cmd": jnp.array([cmd_x, cmd_y], jnp.float32),
            "started": jnp.asarray(1.0, jnp.float32),
        }
        return logits_to_actions(logits, self.config), new_carry


class HunterBrain(ForagerBrain):
    """Scripted group hunter for the hunt and nut arenas (ADR 0010): the forager, plus chasing and hitting bots.

    - Walks straight to the nearest visible bot (prey or tough food) and keeps walking until it is on top of it.
    - Hits with full strength while the bot is within `HUNTER_HIT_RANGE` cells and at least `HUNTER_MIN_ALLIES`
      other agents are in view. Alone it waits next to the bot: a lone hit only costs energy (it cannot win).
    - Forages like `ForagerBrain` when no bot is in view, and never hits then.
    The ally rule is the only coordination in the script: it has no signal that calls allies.
    """

    def apply(self, params, carry, obs):
        action, new_carry = super().apply(params, carry, obs)
        if int(self.config.get("PREDATORS", 0)) == 0 or obs.bots.shape[0] == 0:
            return action, new_carry
        cell = self.config["CELL_SIZE"]
        b0 = obs.bots[0]
        seen = jnp.maximum(jnp.exp(b0[0]) - 1e-4, 0.0) > 1e-3
        b_dx, b_dy = b0[1], b0[2]
        b_dist = jnp.hypot(b_dx, b_dy)
        n_allies = jnp.sum(jnp.maximum(jnp.exp(obs.agents[:, 0]) - 1e-4, 0.0) > 1e-3)
        hit = jnp.where(seen & (b_dist <= HUNTER_HIT_RANGE * cell) & (n_allies >= HUNTER_MIN_ALLIES), 1.0, 0.0)
        x_move = jnp.where(seen, jnp.clip(b_dx / 2.0, -1.0, 1.0), action.x_move)
        y_move = jnp.where(seen, jnp.clip(b_dy / 2.0, -1.0, 1.0), action.y_move)
        return action.replace(x_move=x_move, y_move=y_move, hit=hit), new_carry


class CacheBrain(ForagerBrain):
    """Scripted caching reference (G1/G4 `cache-v1`): pick up food in plenty, spend carried food in famine.

    Uses only the normal observation and action interface, plus the carried amount in `obs.self` (the storage slot
    in `id[-3:]` when `ALLOW_CARRY` is on):
    - Plenty (food visible) and empty-handed on a food cell: pick up (`push`) instead of eating, until carrying.
    - Carrying and no food visible (famine): drop the item (`push` down), then eat the dropped food on later steps.
    - Otherwise it forages exactly like `ForagerBrain`.
    The store/spend mode lives in the brain carry (`cache_mode`), never in the observation.
    """

    @staticmethod
    def initialize_carry(rng, input_shape):
        return {**ForagerBrain.initialize_carry(rng, input_shape), "cache_mode": jnp.asarray(0.0, jnp.float32)}

    def apply(self, params, carry, obs):
        action, new_carry = super().apply(params, carry, obs)
        if not self.config.get("ALLOW_CARRY"):
            return action, {**new_carry, "cache_mode": carry.get("cache_mode", jnp.asarray(0.0, jnp.float32))}
        r = self.config["TERRAIN_VIEW_RANGE"]
        food = food_grid(obs, self.config)
        plenty = jnp.max(food) > 0.5
        on_food = food[r, r] > 0.5
        amt_idx = 4 + int(self.config["ACTION_REP_SIZE"]) + int(self.config["ID_SIZE"]) - 2
        carried = obs.self[amt_idx] > 0.5
        mode = carry.get("cache_mode", jnp.asarray(0.0, jnp.float32))
        spending = (mode > 0.5) | (carried & (~plenty))
        new_mode = jnp.where(spending & (~on_food) & (~carried), 0.0, jnp.where(spending, 1.0, mode))
        pickup = (~carried) & (~spending) & plenty & on_food
        drop = carried & spending
        # `eat` is a gate (0 or 1) after `logits_to_actions`, so "do not eat" is 0.0 here, not -1.0.
        eat_now = jnp.where(spending & on_food, 1.0, jnp.where(pickup | drop, 0.0, action.eat.astype(jnp.float32)))
        push = jnp.where(pickup, 1.0, jnp.where(drop, -1.0, action.push))
        new_carry = {**new_carry, "cache_mode": new_mode.astype(jnp.float32)}
        return action.replace(push=push, eat=eat_now), new_carry


class OracleBrain(HunterBrain):
    """Privileged-information reference for the G1 gate: a forager/hunter a caller can inform about one fact.

    The privileged facts live only on this policy object (`privileged_patch`, `privileged_polarity`,
    `privileged_bot`, `privileged_target`, in world pixels for positions). They are never written into any
    observation, so evolved brains in the same world cannot see them. A caller that steps the world itself
    (as `experiments/oracle_gate.py` does) sets them from the world state before each step; unset facts are
    a no-op and the policy degrades to `HunterBrain`. Positions are `[x, y]` in world units.

    Facts are per agent: `privileged_patch` and `privileged_bot` may be one `[x, y]` point or an `(K, 2)`
    array of candidates, and the brain heads for the candidate nearest its own position. The optional
    `privileged_knowers` `(N, 2)` positions with `privileged_knower_mask` `(N,)` gate a fact to receivers
    inside `HEAR_RANGE` of a knower (the causal oracle arm, mail 078); with no knowers set every agent is
    eligible (the god arm, fact from step 0, an upper bound no message can beat). `privileged_bot_mask`
    marks which bot candidates are live.
    """

    def __init__(self, config: dict):
        super().__init__(config)
        self.privileged_patch = None
        self.privileged_target = None
        self.privileged_bot = None
        self.privileged_polarity = None
        self.privileged_knowers = None
        self.privileged_knower_mask = None
        self.privileged_bot_mask = None

    def clear_privileged(self) -> None:
        self.privileged_patch = None
        self.privileged_target = None
        self.privileged_bot = None
        self.privileged_polarity = None
        self.privileged_knowers = None
        self.privileged_knower_mask = None
        self.privileged_bot_mask = None

    def _near_knower(self, px, py):
        """True when this agent may use the fact: no knower gate set, or a masked knower is in hear range."""
        if self.privileged_knowers is None:
            return jnp.asarray(True)
        knowers = jnp.atleast_2d(jnp.asarray(self.privileged_knowers, jnp.float32))
        cell = float(self.config["CELL_SIZE"])
        world_size = float(self.config["MAP_SIZE"]) * cell
        half = 0.5 * world_size
        hear_cfg = float(self.config.get("HEAR_RANGE", 0.0))
        hear = hear_cfg * cell if hear_cfg > 0 else jnp.inf
        dx = (knowers[:, 0] - px + half) % world_size - half
        dy = (knowers[:, 1] - py + half) % world_size - half
        near = jnp.hypot(dx, dy) <= hear
        if self.privileged_knower_mask is None:
            return jnp.any(near)
        return jnp.any(near & jnp.asarray(self.privileged_knower_mask, bool))

    def _nearest(self, candidates, px, py, mask=None):
        """The candidate nearest (toroidally) to (px, py). `candidates` is (K, 2)."""
        cand = jnp.asarray(candidates, jnp.float32)
        cell = float(self.config["CELL_SIZE"])
        world_size = float(self.config["MAP_SIZE"]) * cell
        half = 0.5 * world_size
        dx = (cand[:, 0] - px + half) % world_size - half
        dy = (cand[:, 1] - py + half) % world_size - half
        dist2 = dx * dx + dy * dy
        if mask is not None:
            dist2 = jnp.where(jnp.asarray(mask, bool), dist2, jnp.inf)
        return cand[jnp.argmin(dist2)]

    def _move_toward(self, action, target_xy, px, py):
        cell = float(self.config["CELL_SIZE"])
        world_size = float(self.config["MAP_SIZE"]) * cell
        half = 0.5 * world_size
        dx = (jnp.asarray(target_xy[0], jnp.float32) - px + half) % world_size - half
        dy = (jnp.asarray(target_xy[1], jnp.float32) - py + half) % world_size - half
        return action.replace(x_move=jnp.clip(dx / 2.0, -1.0, 1.0), y_move=jnp.clip(dy / 2.0, -1.0, 1.0))

    def apply(self, params, carry, obs):
        px, py = obs.self[2], obs.self[3]
        eligible = self._near_knower(px, py)
        # Polarity (taste-v1, mail 075): run the forager with the true cue guess for eligible agents, so at
        # polarity -1 it targets Type B cells instead of parking on poison with the inherited +1 guess.
        if self.privileged_polarity is not None and self.config.get("FOOD_CUES") and isinstance(carry, dict):
            pol = jnp.asarray(self.privileged_polarity, jnp.float32)
            carry = {**carry, "cue": jnp.where(eligible, pol, carry.get("cue", jnp.asarray(1.0, jnp.float32)))}
        action, new_carry = super().apply(params, carry, obs)
        r, cell = self.config["TERRAIN_VIEW_RANGE"], self.config["CELL_SIZE"]
        food = food_grid(obs, self.config)
        # Episode polarity (taste-v1): eat only the good cue, and walk to visible good food.
        if self.privileged_polarity is not None and self.config.get("FOOD_CUES"):
            pol = jnp.asarray(self.privileged_polarity, jnp.float32)
            cgrid = cue_grid(obs, self.config)
            good = (cgrid * pol > 0.0) & (food > 0.5)
            offsets = jnp.arange(-r, r + 1)
            dy_g, dx_g = jnp.meshgrid(offsets, offsets, indexing="ij")
            score = jnp.where(good, food / (1.0 + 0.8 * jnp.hypot(dx_g, dy_g)), -1.0)
            best = jnp.argmax(score)
            has_good = (score.reshape(-1)[best] > 0) & eligible
            tx, ty = dx_g.reshape(-1)[best], dy_g.reshape(-1)[best]
            target_x = (jnp.floor(px / cell) + tx + 0.5) * cell
            target_y = (jnp.floor(py / cell) + ty + 0.5) * cell
            chase_x = jnp.where(has_good, jnp.clip((target_x - px) / 2.0, -1.0, 1.0), action.x_move)
            chase_y = jnp.where(has_good, jnp.clip((target_y - py) / 2.0, -1.0, 1.0), action.y_move)
            eat_oracle = jnp.where(
                cgrid[r, r] * pol > 0.0, 1.0, jnp.where(cgrid[r, r] * pol < 0.0, 0.0, action.eat.astype(jnp.float32))
            )
            eat = jnp.where(eligible, eat_oracle, action.eat.astype(jnp.float32))
            action = action.replace(x_move=chase_x, y_move=chase_y, eat=eat)
        # Patch position (recruit-v1) or a known target sector (memory-v1): head there when nothing is in view.
        raw_target = self.privileged_patch if self.privileged_patch is not None else self.privileged_target
        if raw_target is not None:
            cand = jnp.asarray(raw_target, jnp.float32)
            target = self._nearest(cand, px, py) if cand.ndim == 2 else cand
            moved = self._move_toward(action, target, px, py)
            go = (jnp.max(food) <= 0.5) & eligible
            action = action.replace(
                x_move=jnp.where(go, moved.x_move, action.x_move),
                y_move=jnp.where(go, moved.y_move, action.y_move),
            )
        # Nearest prey position (hunt/nut): head there when no bot is in view.
        if self.privileged_bot is not None and int(self.config.get("PREDATORS", 0)) > 0 and obs.bots.shape[0] > 0:
            b0 = obs.bots[0]
            bot_seen = jnp.maximum(jnp.exp(b0[0]) - 1e-4, 0.0) > 1e-3
            cand = jnp.asarray(self.privileged_bot, jnp.float32)
            target = self._nearest(cand, px, py, self.privileged_bot_mask) if cand.ndim == 2 else cand
            moved = self._move_toward(action, target, px, py)
            go = (~bot_seen) & eligible
            if self.privileged_bot_mask is not None:
                go = go & jnp.any(jnp.asarray(self.privileged_bot_mask, bool))
            action = action.replace(
                x_move=jnp.where(go, moved.x_move, action.x_move),
                y_move=jnp.where(go, moved.y_move, action.y_move),
            )
        return action, new_carry
