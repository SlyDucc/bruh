"""Fast arena stepping for food worlds without births."""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp

from evolutionary_neural_networks.world.rules_world import _is_water

_FAST_FIELDS = (
    "k cell size world_size half move_speed move_cost eat_rate age_speed age_cost life_cost "
    "msg_cost hit_cost hit_strength hit_decay hit_steal has_cues cue_random poison_ratio has_flip has_water has_social "
    "r_hear hear_px cost_syn cost_neu cost_hrm n_hrm has_size_cost grow_n_out has_bots bot_ratio death_penalty "
    "max_energy allow_carry carry_cap carry_move_cost carry_thresh idxs_k growing_type_idx "
).split()


def _fast_params(config, growing_type_idx):
    from evolutionary_neural_networks.brains.growing import growing_n_outputs

    k = int(config["ACT_SLOTS"])
    cell = float(config["CELL_SIZE"])
    size = int(config["MAP_SIZE"])
    world_size = float(size) * cell
    half = 0.5 * world_size
    move_speed = float(config["MOVE_SPEED"])
    move_cost = float(config["MOVE_COST"])
    eat_rate = float(config["EAT_RATE"])
    age_speed = float(config["AGE_SPEED"])
    age_cost = float(config["AGE_COST"])
    life_cost = float(config["LIFE_COST"])
    msg_cost = float(config["MESSAGE_COST"])
    hit_cost = float(config["HIT_COST"])
    hit_strength = float(config["HIT_STRENGTH"])
    hit_decay = float(config["HIT_DISTANCE_DECAY"])
    hit_steal = float(config["HIT_STEAL_FRACTION"])
    has_cues = bool(config.get("FOOD_CUES", False))
    cue_random = bool(config.get("FOOD_CUE_RANDOM", False))
    poison_ratio = float(config.get("FOOD_POISON_RATIO", 1.0))
    has_flip = bool(config.get("MOTOR_FLIP", False))
    has_water = int(config.get("WATER_BODIES", 0)) > 0
    has_social = bool(config.get("GROW_SOCIAL", False))
    r_hear = float(config.get("HEAR_RANGE", 0.0))
    hear_px = r_hear * cell if r_hear > 0.0 else jnp.inf
    cost_syn = float(config.get("GROW_COST_SYNAPSE", 0.0))
    cost_neu = float(config.get("GROW_COST_NEURON", 0.0))
    cost_hrm = float(config.get("GROW_COST_HORMONE", 0.0))
    n_hrm = int(config.get("GROW_HORMONES", 0))
    has_size_cost = growing_type_idx is not None and (cost_syn > 0.0 or cost_neu > 0.0 or cost_hrm > 0.0)
    grow_n_out = growing_n_outputs(config) if has_size_cost else 4
    has_bots = int(config.get("NUM_BOTS", 0)) > 0 and int(config.get("AGENT_NUM_VIEW_BOTS", 0)) > 0
    bot_ratio = int(config.get("BOT_STEP_RATIO", 0))
    death_penalty = float(config.get("DEATH_PENALTY", 0.0))
    max_energy = float(config.get("MAX_ENERGY", 0.0))
    allow_carry = bool(config.get("ALLOW_CARRY", False))
    carry_cap = float(config.get("CARRY_CAPACITY", 32.0))
    carry_move_cost = float(config.get("CARRY_MOVE_COST", 0.1))
    carry_thresh = 0.3
    idxs_k = jnp.arange(k)
    values = locals().copy()
    return SimpleNamespace(**{name: values[name] for name in _FAST_FIELDS})


def _one_agent_dxdy(p, config, own_state, action, ws):
    dx = p.move_speed * action.x_move
    dy = p.move_speed * action.y_move
    if p.has_flip:
        sx = ws.base_terrain.bits[2, 1]
        sy = ws.base_terrain.bits[2, 2]
        dx = dx * jnp.where(sx == 0.0, 1.0, sx)
        dy = dy * jnp.where(sy == 0.0, 1.0, sy)
    if p.has_water:
        x0, y0 = own_state.pos_x, own_state.pos_y
        free = _is_water(ws.terrain, x0, y0, config)
        whole = ~_is_water(ws.terrain, x0 + dx, y0 + dy, config)
        only_x = ~_is_water(ws.terrain, x0 + dx, y0, config)
        only_y = ~_is_water(ws.terrain, x0, y0 + dy, config)
        keep_x = free | whole | only_x
        keep_y = free | whole | (~only_x & only_y)
        dx = dx * keep_x
        dy = dy * keep_y
    return dx, dy


def _one_agent_carry(p, alive, own_state, action, ws, raw_eat, gx, gy, t_energy):
    if p.allow_carry:
        t_cue = ws.terrain.energy_gain[gx % p.size, gy % p.size]
        all_gx = (ws.agent_states.pos_x // p.cell).astype(jnp.int32) % p.size
        all_gy = (ws.agent_states.pos_y // p.cell).astype(jnp.int32) % p.size
        n_cell = jnp.maximum(((all_gx == (gx % p.size)) & (all_gy == (gy % p.size)) & ws.agent_states.alive).sum(), 1)
        avail = jnp.maximum(t_energy / n_cell.astype(jnp.float32) - raw_eat, 0.0)
        old_type, old_amt, old_cue = own_state.id[-3], own_state.id[-2], own_state.id[-1]
        is_empty = old_amt <= 1e-3
        has_item = ~is_empty
        do_pick = alive & (action.push > p.carry_thresh) & is_empty & (avail > 0.5)
        pick_amt = jnp.where(do_pick, jnp.minimum(avail, p.carry_cap), 0.0)
        do_drop = alive & (action.push < -p.carry_thresh) & has_item
        drop_amt = jnp.where(do_drop, old_amt, 0.0)
        new_slot = jnp.array(
            [
                jnp.where(do_pick, 1.0, jnp.where(do_drop, 0.0, old_type)),
                jnp.where(do_pick, pick_amt, jnp.where(do_drop, 0.0, old_amt)),
                jnp.where(do_pick, t_cue, jnp.where(do_drop, 0.0, old_cue)),
            ],
            jnp.float32,
        )
        carry_t_de = drop_amt - pick_amt
        carry_t_dcue = jnp.where(do_drop & (t_energy <= 0.5), old_cue - t_cue, 0.0)
        carry_m_cost = jnp.where(
            alive & has_item,
            p.carry_move_cost * (jnp.abs(action.x_move) + jnp.abs(action.y_move)),
            0.0,
        )
    else:
        new_slot = None
        carry_t_de = jnp.asarray(0.0, jnp.float32)
        carry_t_dcue = None
        carry_m_cost = jnp.asarray(0.0, jnp.float32)
    return new_slot, carry_t_de, carry_t_dcue, carry_m_cost


def _one_agent_eat(p, ws, gx, gy, raw_eat):
    if p.has_cues:
        eg = ws.terrain.energy_gain[gx % p.size, gy % p.size]
        if p.cue_random:
            eg_a = ws.base_terrain.bits[2, 4]
            eg_b = ws.base_terrain.bits[2, 5]
            is_a = jnp.abs(eg - eg_a) <= jnp.abs(eg - eg_b)
            p.cell_cue = jnp.where(eg >= 0.25, jnp.where(is_a, 1.0, -1.0), 0.0)
        else:
            p.cell_cue = jnp.where(eg >= 1.5, -1.0, jnp.where(eg >= 0.5, 1.0, 0.0))
        is_poison = (p.cell_cue * ws.base_terrain.bits[2, 0]) < 0.0
        eat_e_delta = jnp.where(is_poison, -p.poison_ratio * raw_eat, raw_eat)
        real_eat = jnp.where(is_poison, 0.0, raw_eat)
    else:
        eat_e_delta = raw_eat
        real_eat = raw_eat
    return eat_e_delta, real_eat


def _one_agent_size_cost(p, genome, hidden_new, alive):
    from evolutionary_neural_networks.brains.growing import hormone_weight_count, synapse_count

    size_cost = jnp.asarray(0.0, jnp.float32)
    if p.has_size_cost:
        is_grow = (genome["type"] == p.growing_type_idx) & alive
        c = hidden_new["growing"]
        h_max = c["node_mask"].shape[0] - p.grow_n_out
        raw_sc = p.cost_syn * synapse_count(c) + p.cost_neu * c["node_mask"][:h_max].sum()
        if p.cost_hrm > 0.0 and p.n_hrm > 0:
            raw_sc = raw_sc + p.cost_hrm * hormone_weight_count(genome["params"]["growing"], c["node_mask"])
        size_cost = jnp.where(is_grow, raw_sc, 0.0)
    return size_cost


def _one_agent_social(p, alive, own_state, action, ws, a_idxs):
    if p.has_social:
        raw_om = (-ws.agent_states.other_message[a_idxs] + action.other_message) * action.message_other
        if p.r_hear > 0.0:
            adx = (ws.agent_states.pos_x[a_idxs] - own_state.pos_x + p.half) % p.world_size - p.half
            ady = (ws.agent_states.pos_y[a_idxs] - own_state.pos_y + p.half) % p.world_size - p.half
            adist = jnp.hypot(adx, ady)
            in_h = ws.agent_states.alive[a_idxs] & (adist <= p.hear_px)
            atten = jnp.where(in_h, jnp.clip(1.0 - adist / p.hear_px, 0.0, 1.0), 0.0)
            raw_om = raw_om * atten[:, None]
        other_msg_delta = jnp.where(alive, raw_om, 0.0)
        self_msg_delta = jnp.where(alive, action.self_message, 0.0)
    else:
        other_msg_delta = None
        self_msg_delta = None
    return other_msg_delta, self_msg_delta


def _one_agent_hits(p, alive, own_state, action, infos, a_idxs, self_de):
    if p.hit_strength != 0.0:
        hit_v = action.hit
        norms_ag = jnp.linalg.norm(infos["agent_diffs"][a_idxs], axis=-1, keepdims=True) + 0.1
        hit_ag = jnp.where(alive, hit_v * p.hit_strength * jnp.exp(-norms_ag * p.hit_decay), 0.0)[:, 0]
        self_de = self_de + hit_ag.sum() * p.hit_steal
        if p.has_bots:
            b_idxs = infos["bot_idxs"]
            norms_b = jnp.linalg.norm(infos["bot_diffs"][b_idxs], axis=-1, keepdims=True) + 0.1
            hit_b = jnp.where(alive, hit_v * p.hit_strength * jnp.exp(-norms_b * p.hit_decay), 0.0)[:, 0]
            self_de = self_de + hit_b.sum() * p.hit_steal
        else:
            b_idxs, hit_b = None, None
    else:
        hit_ag, b_idxs, hit_b = None, None, None
    return self_de, hit_ag, b_idxs, hit_b


def _one_agent(p, world, config, own_state, genome, own_idx, ws):
    obs, infos = world.agent.collect_obs(own_state, own_idx, ws)
    action, hidden_new = world.agent.network.apply(genome, own_state.hidden_state_params, obs)
    alive = own_state.alive
    gx = (own_state.pos_x // p.cell).astype(jnp.int32)
    gy = (own_state.pos_y // p.cell).astype(jnp.int32)
    t_energy = ws.terrain.energy_amt[gx, gy]
    t_move = ws.terrain.move_cost[gx, gy]
    t_msg = ws.terrain.message_cost[gx, gy]
    dx, dy = _one_agent_dxdy(p, config, own_state, action, ws)
    raw_eat = jnp.where(alive, p.eat_rate * t_energy * action.eat, 0.0)
    new_slot, carry_t_de, carry_t_dcue, carry_m_cost = _one_agent_carry(
        p, alive, own_state, action, ws, raw_eat, gx, gy, t_energy
    )
    eat_e_delta, real_eat = _one_agent_eat(p, ws, gx, gy, raw_eat)
    size_cost = _one_agent_size_cost(p, genome, hidden_new, alive)
    e_cost = (
        p.move_cost * t_move * (jnp.abs(action.x_move) + jnp.abs(action.y_move))
        + p.msg_cost * t_msg * action.message_other
        + p.hit_cost * action.hit
        + own_state.age / p.age_cost
        + p.life_cost
        + size_cost
        + carry_m_cost
    )
    self_de = jnp.where(alive, -e_cost + eat_e_delta, 0.0)
    a_idxs = infos["agent_idxs"]
    other_msg_delta, self_msg_delta = _one_agent_social(p, alive, own_state, action, ws, a_idxs)
    self_de, hit_ag, b_idxs, hit_b = _one_agent_hits(p, alive, own_state, action, infos, a_idxs, self_de)
    from world.structs import Action  # JaxLife

    return (
        hidden_new,
        gx,
        gy,
        jnp.where(alive, dx, 0.0),
        jnp.where(alive, dy, 0.0),
        jnp.where(alive, p.age_speed, 0.0),
        self_de,
        raw_eat,
        real_eat,
        jnp.where(alive, Action.to_repr(action), own_state.last_action),
        a_idxs,
        other_msg_delta,
        self_msg_delta,
        hit_ag,
        b_idxs,
        hit_b,
        new_slot,
        carry_t_de,
        carry_t_dcue,
    )


def _step_fast_terrain(p, ws, parts):
    gx_k, gy_k, raw_eat_k = parts[1], parts[2], parts[7]
    carry_t_de_k, carry_t_dcue_k = parts[17], parts[18]
    # Scatter only the k scalar food bites (and optional carry pickup/drop) onto terrain.
    t_e = jnp.clip(ws.terrain.energy_amt.at[gx_k, gy_k].add(-raw_eat_k + carry_t_de_k), 0.0, ws.terrain.max_energy)
    if p.allow_carry:
        t_eg = jnp.clip(ws.terrain.energy_gain.at[gx_k % p.size, gy_k % p.size].add(carry_t_dcue_k), 0.0, 2.0)
        terrain_new = ws.terrain.replace(energy_amt=t_e, energy_gain=t_eg)
    else:
        terrain_new = ws.terrain.replace(energy_amt=t_e)
    return terrain_new


def _step_fast_agents(p, ws, parts):
    a = ws.agent_states
    (
        hidden_k,
        gx_k,
        gy_k,
        dx_k,
        dy_k,
        dage_k,
        de_k,
        raw_eat_k,
        real_eat_k,
        last_act_k,
        a_idxs_k,
        om_delta_k,
        sm_delta_k,
        hit_ag_k,
        b_idxs_k,
        hit_b_k,
        new_slot_k,
        carry_t_de_k,
        carry_t_dcue_k,
    ) = parts
    # Update active agent slots 0..k-1 directly in place.
    energy = a.energy.at[: p.k].add(de_k)
    if hit_ag_k is not None:
        energy = energy.at[a_idxs_k.reshape(-1)].add(-hit_ag_k.reshape(-1))
    alive = jnp.logical_and(a.alive, energy > 0.0)
    energy = jnp.clip(energy, min=0.0)
    if p.max_energy > 0.0:
        energy = jnp.minimum(energy, p.max_energy)
    pos_x = a.pos_x.at[: p.k].add(dx_k) % p.world_size
    pos_y = a.pos_y.at[: p.k].add(dy_k) % p.world_size
    age = a.age.at[: p.k].add(dage_k)
    last_action = a.last_action.at[: p.k].set(last_act_k)
    agent_id = a.id.at[: p.k, -3:].set(new_slot_k) if p.allow_carry else a.id
    hidden_all = jax.tree.map(lambda full, part: full.at[: p.k].set(part), a.hidden_state_params, hidden_k)
    if p.has_social:
        self_msg = jnp.tanh(a.self_message.at[: p.k].add(sm_delta_k))
        other_msg = jnp.tanh(
            a.other_message.at[a_idxs_k.reshape(-1)].add(om_delta_k.reshape(-1, a.other_message.shape[-1]))
        )
    else:
        self_msg = a.self_message
        other_msg = a.other_message
    a_new = a.replace(
        alive=alive,
        energy=energy,
        age=age,
        id=agent_id,
        pos_x=pos_x,
        pos_y=pos_y,
        self_message=self_msg,
        other_message=other_msg,
        last_action=last_action,
        hidden_state_params=hidden_all,
    )
    return a_new


def _step_fast_apply(p, ws, parts):
    terrain_new = _step_fast_terrain(p, ws, parts)
    a_new = _step_fast_agents(p, ws, parts)
    return a_new, terrain_new


def _apply_fast_death_penalty(ws, alive_start, death_penalty):
    al_end = ws.agent_states.alive
    n_died = (alive_start & (~al_end)).sum().astype(jnp.float32)
    pen = death_penalty * n_died
    e_pen = jnp.where(al_end, jnp.maximum(ws.agent_states.energy - pen, 0.0), ws.agent_states.energy)
    al_pen = al_end & (e_pen > 0.0)
    ws = ws.replace(agent_states=ws.agent_states.replace(energy=e_pen, alive=al_pen))
    return ws


def _step_fast(world, config, p, ws, active_genomes):
    a = ws.agent_states
    alive_start = a.alive
    states_k = jax.tree.map(lambda x: x[: p.k], a)
    parts = jax.vmap(lambda s, g, i: _one_agent(p, world, config, s, g, i, ws), in_axes=(0, 0, 0))(
        states_k, active_genomes, p.idxs_k
    )
    a_new, terrain_new = _step_fast_apply(p, ws, parts)
    bots = ws.bot_states
    if parts[14] is not None:
        b_e = jnp.clip(bots.energy.at[parts[14].reshape(-1)].add(-parts[15].reshape(-1)), min=0.0)
        bots = bots.replace(energy=b_e)
    rng, _ = jax.random.split(ws.rng)
    ws = ws.replace(agent_states=a_new, bot_states=bots, terrain=terrain_new, rng=rng)
    metrics = {}
    for _ in range(p.bot_ratio):
        ws = world.bot_update(ws, metrics)
    ws = world.terrain_update(ws, metrics)
    if p.death_penalty > 0.0:
        ws = _apply_fast_death_penalty(ws, alive_start, p.death_penalty)
    ws = ws.replace(t=ws.t + 1)
    return ws, parts[8]


def fast_food_arena_step(world, config: dict, growing_type_idx: int | None):
    """Lightweight `step(ws_no_params, active_genomes)` for NO_BIRTHS food arenas.

    Eliminates JaxLife's per-agent full-world diff allocations (24 full MAP_SIZE x MAP_SIZE terrain/base/noise
    arrays + NUM_AGENTS diffs summed per step) and keeps read-only `active_genomes` out of the `lax.scan` carry.
    Preserves exact physics for food, cues, motor flips, water, sensory ranges, size costs, messages, and predators.
    """
    p = _fast_params(config, growing_type_idx)

    def step_fast(ws, active_genomes):
        return _step_fast(world, config, p, ws, active_genomes)

    return step_fast
