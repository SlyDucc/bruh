"""Arena rule wrappers for sensory ranges, predator bots, and carrying items."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import jax
import jax.numpy as jnp

from evolutionary_neural_networks.brains.plasticity import TERRAIN_FIELDS


def _sensory_params(config):
    r_max = int(config["TERRAIN_VIEW_RANGE"])
    r_vis = int(config.get("VISION_RANGE", 0))
    r_scout = int(config.get("SCOUT_VISION_RANGE", 0))
    r_hear = float(config.get("HEAR_RANGE", 0.0))
    asym_cue = bool(config.get("ASYM_CUE_POLARITY", False))
    if r_vis < 0 or r_vis > r_max:
        raise ValueError(f"VISION_RANGE must be from 0 to TERRAIN_VIEW_RANGE ({r_max}), not {r_vis}")
    if r_scout < 0 or r_scout > r_max:
        raise ValueError(f"SCOUT_VISION_RANGE must be from 0 to TERRAIN_VIEW_RANGE ({r_max}), not {r_scout}")
    if r_hear < 0.0:
        raise ValueError(f"HEAR_RANGE must be 0 or more, not {r_hear}")
    cell = float(config["CELL_SIZE"])
    world_size = float(config["MAP_SIZE"]) * cell
    half = 0.5 * world_size
    side = 2 * r_max + 1
    self_msg_off = 4 + int(config["ACTION_REP_SIZE"]) + int(config["ID_SIZE"])
    other_msg_off = self_msg_off + int(config["MESSAGE_SIZE"])
    vis_px_base = (float(r_vis) + 0.5) * cell if r_vis > 0 else jnp.inf
    vis_px_scout = (float(r_scout) + 0.5) * cell if r_scout > 0 else vis_px_base
    hear_px = r_hear * cell if r_hear > 0.0 else jnp.inf

    offsets = jnp.arange(-r_max, r_max + 1)
    dy_g, dx_g = jnp.meshgrid(offsets, offsets, indexing="ij")
    grid_mask_base = (
        ((jnp.abs(dx_g) <= r_vis) & (jnp.abs(dy_g) <= r_vis)).astype(jnp.float32)[:, None, :] if r_vis > 0 else None
    )
    grid_mask_scout = (
        ((jnp.abs(dx_g) <= r_scout) & (jnp.abs(dy_g) <= r_scout)).astype(jnp.float32)[:, None, :]
        if r_scout > 0
        else None
    )

    n_bots = int(config.get("NUM_BOTS", 0))
    n_view_bots = int(config.get("AGENT_NUM_VIEW_BOTS", 0))
    return SimpleNamespace(
        r_vis=r_vis,
        r_scout=r_scout,
        r_hear=r_hear,
        asym_cue=asym_cue,
        cell=cell,
        world_size=world_size,
        half=half,
        side=side,
        self_msg_off=self_msg_off,
        other_msg_off=other_msg_off,
        vis_px_base=vis_px_base,
        vis_px_scout=vis_px_scout,
        hear_px=hear_px,
        grid_mask_base=grid_mask_base,
        grid_mask_scout=grid_mask_scout,
        n_bots=n_bots,
        n_view_bots=n_view_bots,
    )


def _collect_with_ranges(p, collect_obs, own_state, own_idx, world_state):
    obs, infos = collect_obs(own_state, own_idx, world_state)
    is_scout = own_idx == 0
    vis_px = jnp.where(is_scout, p.vis_px_scout, p.vis_px_base) if p.r_scout > 0 else p.vis_px_base
    grid = obs.grid
    if p.r_scout > 0:
        m_base = p.grid_mask_base if p.grid_mask_base is not None else jnp.ones((p.side, 1, p.side), jnp.float32)
        g_mask = jnp.where(is_scout, p.grid_mask_scout, m_base)
        grid = (grid.reshape(p.side, TERRAIN_FIELDS, p.side) * g_mask).reshape(-1)
    elif p.grid_mask_base is not None:
        grid = (grid.reshape(p.side, TERRAIN_FIELDS, p.side) * p.grid_mask_base).reshape(-1)
    idxs = infos["agent_idxs"]
    raw_dx = (world_state.agent_states.pos_x[idxs] - own_state.pos_x + p.half) % p.world_size - p.half
    raw_dy = (world_state.agent_states.pos_y[idxs] - own_state.pos_y + p.half) % p.world_size - p.half
    dist = jnp.hypot(raw_dx, raw_dy)
    nbr_alive = world_state.agent_states.alive[idxs] & (idxs != own_idx)
    seen = nbr_alive & (dist <= vis_px)
    audible = nbr_alive & (dist <= p.hear_px)
    if p.r_hear > 0.0:
        atten = jnp.where(audible, jnp.clip(1.0 - dist / p.hear_px, 0.0, 1.0), 0.0)
    else:
        atten = audible.astype(jnp.float32)
    nbr_self_msg = obs.agents[:, p.self_msg_off : p.other_msg_off] * atten[:, None]
    has_msg = jnp.max(jnp.abs(nbr_self_msg), axis=-1) > 1e-3
    detectable = seen | (audible & has_msg)
    agents = jnp.where(seen[:, None], obs.agents, 0.0)
    agents = agents.at[:, 0].set(jnp.where(seen, obs.agents[:, 0], jnp.log(1e-4)))
    agents = agents.at[:, 2].set(jnp.where(detectable, raw_dx, 0.0))
    agents = agents.at[:, 3].set(jnp.where(detectable, raw_dy, 0.0))
    agents = agents.at[:, p.self_msg_off : p.other_msg_off].set(nbr_self_msg)
    bots = obs.bots
    if p.n_bots > 0 and p.n_view_bots > 0:
        from world.structs import BotState  # JaxLife

        b_dx = (world_state.bot_states.pos_x - own_state.pos_x + p.half) % p.world_size - p.half
        b_dy = (world_state.bot_states.pos_y - own_state.pos_y + p.half) % p.world_size - p.half
        b_dist = jnp.hypot(b_dx, b_dy)
        b_active = world_state.bot_states.energy > 1e-3
        b_sort = b_dist + jnp.where(b_active, 0.0, 1e6 * p.world_size)
        b_idxs = jnp.argsort(b_sort)[: p.n_view_bots]
        vis_bots = jax.tree.map(lambda x: x[b_idxs], world_state.bot_states)
        bots_raw = jax.vmap(BotState.to_obs)(vis_bots)
        b_seen = b_active[b_idxs] & (b_dist[b_idxs] <= vis_px)
        bots = jnp.where(b_seen[:, None], bots_raw, 0.0)
        bots = bots.at[:, 0].set(jnp.where(b_seen, bots_raw[:, 0], jnp.log(1e-4)))
        bots = bots.at[:, 1].set(jnp.where(b_seen, b_dx[b_idxs], 0.0))
        bots = bots.at[:, 2].set(jnp.where(b_seen, b_dy[b_idxs], 0.0))
        # Keep infos synced so agent.act's hit targets the nearest active predator (0 damage to dead bots).
        eff_diffs = jnp.where(
            b_active[:, None],
            jnp.stack([jnp.abs(b_dx), jnp.abs(b_dy)], axis=-1),
            jnp.full((p.n_bots, 2), 1e4, jnp.float32),
        )
        infos = {**infos, "bot_idxs": b_idxs, "bot_diffs": eff_diffs}
    self_obs = obs.self
    if p.asym_cue:
        pol = world_state.base_terrain.bits[2, 0]
        self_obs = self_obs.at[-2].set(jnp.where(is_scout, pol, 0.0)).at[-1].set(jnp.where(is_scout, 1.0, 0.0))
    return dataclasses.replace(obs, **{"self": self_obs, "grid": grid, "agents": agents, "bots": bots}), infos


def _act_with_hear_range(p, act, own_state, own_idx, world_state):
    diff, hidden, reproduce, action, energy_cost, eat_gain = act(own_state, own_idx, world_state)
    all_dx = (world_state.agent_states.pos_x - own_state.pos_x + p.half) % p.world_size - p.half
    all_dy = (world_state.agent_states.pos_y - own_state.pos_y + p.half) % p.world_size - p.half
    all_dist = jnp.hypot(all_dx, all_dy)
    in_hear = world_state.agent_states.alive & (all_dist <= p.hear_px)
    atten = jnp.where(in_hear, jnp.clip(1.0 - all_dist / p.hear_px, 0.0, 1.0), 0.0)
    a = diff.agent_states
    a = a.replace(other_message=a.other_message * atten[:, None])
    return diff.replace(agent_states=a), hidden, reproduce, action, energy_cost, eat_gain


def sensory_range_rules(agent, config: dict) -> None:
    """Wraps agent.collect_obs (and agent.act when HEAR_RANGE > 0) for ADR 0005 vision/hearing ranges and asymmetry.

    - `VISION_RANGE` (R > 0): zero-masks `obs.grid` cells outside Chebyshev radius R (keeping 9x9 shape) and
      limits visual detection of silent neighbours and predators to `(R + 0.5) * CELL_SIZE`.
    - `SCOUT_VISION_RANGE` (S > 0): gives slot 0 Chebyshev radius S while peers keep `VISION_RANGE`.
    - `ASYM_CUE_POLARITY`: writes `(polarity, 1.0)` for slot 0 and `(0.0, 0.0)` for peers into `obs.self[-2:]`.
    - Signed wrapped `(dx, dy)` in `obs.agents[:, 2:4]` replace JaxLife's unsigned `abs` offsets when
      `GROW_SOCIAL`, `VISION_RANGE > 0`, `SCOUT_VISION_RANGE > 0`, `ASYM_CUE_POLARITY`, or `HEAR_RANGE > 0` is active.
    - `HEAR_RANGE` (H > 0): attenuates neighbour broadcast `self_message` and `message_other` delivery linearly
      to 0 at `H * CELL_SIZE`, and lets an agent detect the direction of an active call beyond `VISION_RANGE`.
    """
    p = _sensory_params(config)
    collect_obs = agent.collect_obs

    def collect_with_ranges(own_state, own_idx, world_state):
        return _collect_with_ranges(p, collect_obs, own_state, own_idx, world_state)

    agent.collect_obs = collect_with_ranges
    if p.r_hear > 0.0:
        act = agent.act

        def act_with_hear_range(own_state, own_idx, world_state):
            return _act_with_hear_range(p, act, own_state, own_idx, world_state)

        agent.act = act_with_hear_range


def _carry_params(config):
    carry_cap = float(config.get("CARRY_CAPACITY", 32.0))
    carry_move_cost = float(config.get("CARRY_MOVE_COST", 0.1))
    eat_rate = float(config["EAT_RATE"])
    cell = float(config["CELL_SIZE"])
    size = int(config["MAP_SIZE"])
    carry_thresh = 0.3
    return SimpleNamespace(
        carry_cap=carry_cap,
        carry_move_cost=carry_move_cost,
        eat_rate=eat_rate,
        cell=cell,
        size=size,
        carry_thresh=carry_thresh,
    )


def _carry_step(p, own_state, own_idx, world_state, action):
    alive = own_state.alive
    gx = (own_state.pos_x // p.cell).astype(jnp.int32) % p.size
    gy = (own_state.pos_y // p.cell).astype(jnp.int32) % p.size
    t_energy = world_state.terrain.energy_amt[gx, gy]
    t_cue = world_state.terrain.energy_gain[gx, gy]
    raw_eat = jnp.where(alive, p.eat_rate * t_energy * action.eat, 0.0)
    all_gx = (world_state.agent_states.pos_x // p.cell).astype(jnp.int32) % p.size
    all_gy = (world_state.agent_states.pos_y // p.cell).astype(jnp.int32) % p.size
    n_cell = jnp.maximum(((all_gx == gx) & (all_gy == gy) & world_state.agent_states.alive).sum(), 1)
    avail = jnp.maximum(t_energy / n_cell.astype(jnp.float32) - raw_eat, 0.0)
    old_type, old_amt, old_cue = own_state.id[-3], own_state.id[-2], own_state.id[-1]
    is_empty = old_amt <= 1e-3
    has_item = ~is_empty
    do_pick = alive & (action.push > p.carry_thresh) & is_empty & (avail > 0.5)
    pick_amt = jnp.where(do_pick, jnp.minimum(avail, p.carry_cap), 0.0)
    do_drop = alive & (action.push < -p.carry_thresh) & has_item
    drop_amt = jnp.where(do_drop, old_amt, 0.0)
    new_type = jnp.where(do_pick, 1.0, jnp.where(do_drop, 0.0, old_type))
    new_amt = jnp.where(do_pick, pick_amt, jnp.where(do_drop, 0.0, old_amt))
    new_cue = jnp.where(do_pick, t_cue, jnp.where(do_drop, 0.0, old_cue))
    slot_delta = jnp.array([new_type - old_type, new_amt - old_amt, new_cue - old_cue], jnp.float32)
    c_move = jnp.where(
        alive & has_item,
        p.carry_move_cost * (jnp.abs(action.x_move) + jnp.abs(action.y_move)),
        0.0,
    )
    return slot_delta, c_move, gx, gy, drop_amt, pick_amt, old_cue, t_energy, do_drop, t_cue


def carry_rules(world, config: dict) -> None:
    """Adds 1 per-agent storage slot in `agent_states.id[-3:]` = (item_type, item_amt, item_cue).

    `action.push > 0.3` picks up food from the current cell into an empty slot (up to `CARRY_CAPACITY`);
    `action.push < -0.3` drops the carried item onto the current cell, preserving its cue colour.
    Newborns and initial agents start empty-handed (`id[-3:] == 0`).
    """
    p = _carry_params(config)
    init_orig = world.initialize

    def init_empty_carry(rng):
        ws = init_orig(rng)
        return ws.replace(agent_states=ws.agent_states.replace(id=ws.agent_states.id.at[:, -3:].set(0.0)))

    world.initialize = init_empty_carry
    rep_orig = world.agent.reproduce

    def reproduce_empty_carry(rng, parent_idxs, world_state):
        children = rep_orig(rng, parent_idxs, world_state)
        return children.replace(id=children.id.at[:, -3:].set(0.0))

    world.agent.reproduce = reproduce_empty_carry
    act_orig = world.agent.act

    def act_with_carry(own_state, own_idx, world_state):
        diff, hidden, reproduce, action, energy_cost, eat_gain = act_orig(own_state, own_idx, world_state)
        slot_delta, c_move, gx, gy, drop_amt, pick_amt, old_cue, t_energy, do_drop, t_cue = _carry_step(
            p, own_state, own_idx, world_state, action
        )
        ag = diff.agent_states
        tr = diff.terrain
        ag = ag.replace(
            id=ag.id.at[own_idx, -3:].add(slot_delta),
            energy=ag.energy.at[own_idx].add(-c_move),
        )
        tr = tr.replace(
            energy_amt=tr.energy_amt.at[gx, gy].add(drop_amt - pick_amt),
            energy_gain=tr.energy_gain.at[gx, gy].add(jnp.where(do_drop & (t_energy <= 0.5), old_cue - t_cue, 0.0)),
        )
        diff = diff.replace(agent_states=ag, terrain=tr)
        return diff, hidden, reproduce, action, energy_cost + c_move, eat_gain

    world.agent.act = act_with_carry
