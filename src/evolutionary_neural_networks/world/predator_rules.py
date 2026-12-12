"""Physical predator bot rules for hunt, flee, and static arena modes."""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp


def _predator_params(config):
    behavior = str(config.get("PRED_BEHAVIOR", "hunt"))
    if behavior not in ("hunt", "flee", "static"):
        raise ValueError(f"unknown PRED_BEHAVIOR {behavior!r}; known: 'hunt', 'flee', 'static'")
    n_pred = int(config.get("PREDATORS", 0))
    if n_pred <= 0:
        return
    if int(config["NUM_BOTS"]) != n_pred:
        raise ValueError(f"PREDATORS ({n_pred}) must equal NUM_BOTS ({config['NUM_BOTS']})")
    if int(config["BOT_STEP_RATIO"]) != 1:
        raise ValueError(f"PREDATORS requires BOT_STEP_RATIO == 1, not {config['BOT_STEP_RATIO']}")

    cell = float(config["CELL_SIZE"])
    world_size = float(config["MAP_SIZE"]) * cell
    half = 0.5 * world_size
    speed = float(config.get("PRED_SPEED", 1.4))
    sight_px = float(config.get("PRED_SIGHT_RANGE", 10.0)) * cell
    attack_px = float(config.get("PRED_ATTACK_RANGE", 1.5)) * cell
    damage = float(config.get("PRED_DAMAGE", 5.0))
    init_e = float(config.get("PRED_INITIAL_ENERGY", 24.0))
    retreat_e = float(config.get("PRED_RETREAT_ENERGY", 8.0))
    regen = float(config.get("PRED_REGEN", 1.0))
    respawn_steps = float(config.get("PRED_RESPAWN_STEPS", 120))
    min_spawn_px = float(config.get("PRED_SPAWN_MIN_DIST", 8.0)) * cell
    carcass_food = float(config.get("PRED_CARCASS_FOOD", 0.0))
    map_size = int(config["MAP_SIZE"])
    max_cell = float(config.get("FOOD_MAX_PER_CELL", 128.0))
    init_prey_slots = min(int(config.get("ARENA_NUM_ALIVE", config["NUM_AGENTS"])), int(config["NUM_AGENTS"]))
    return SimpleNamespace(
        behavior=behavior,
        n_pred=n_pred,
        cell=cell,
        world_size=world_size,
        half=half,
        speed=speed,
        sight_px=sight_px,
        attack_px=attack_px,
        damage=damage,
        init_e=init_e,
        retreat_e=retreat_e,
        regen=regen,
        respawn_steps=respawn_steps,
        min_spawn_px=min_spawn_px,
        carcass_food=carcass_food,
        map_size=map_size,
        max_cell=max_cell,
        init_prey_slots=init_prey_slots,
    )


def _pick_safe_pos(p, rng, prey_x, prey_y, prey_alive):
    # Sample 16 candidate positions per predator; pick the first >= p.min_spawn_px from all prey (else farthest).
    k_x, k_y, k_ang = jax.random.split(rng, 3)
    cand_x = jax.random.uniform(k_x, (p.n_pred, 16), minval=0.0, maxval=p.world_size)
    cand_y = jax.random.uniform(k_y, (p.n_pred, 16), minval=0.0, maxval=p.world_size)
    dx = (cand_x[:, :, None] - prey_x[None, None, :] + p.half) % p.world_size - p.half
    dy = (cand_y[:, :, None] - prey_y[None, None, :] + p.half) % p.world_size - p.half
    d = jnp.hypot(dx, dy) + jnp.where(prey_alive[None, None, :], 0.0, 1e6 * p.world_size)
    min_d = d.min(axis=-1)
    ok = min_d >= p.min_spawn_px
    best = jnp.where(ok.any(axis=-1), jnp.argmax(ok, axis=-1), jnp.argmax(min_d, axis=-1))
    rows = jnp.arange(p.n_pred)
    ang = jax.random.uniform(k_ang, (p.n_pred,), minval=0.0, maxval=2.0 * jnp.pi)
    return cand_x[rows, best], cand_y[rows, best], jnp.cos(ang), jnp.sin(ang)


def _init_with_predators(p, init_orig, key):
    ws = init_orig(key)
    rng, k_spawn = jax.random.split(ws.rng)
    a = ws.agent_states
    prey_mask = jnp.arange(a.alive.shape[0]) < p.init_prey_slots
    px, py, hx, hy = _pick_safe_pos(p, k_spawn, a.pos_x, a.pos_y, prey_mask)
    mem = jnp.zeros_like(ws.bot_states.memory)
    mem = mem.at[:, 0].set(0.0).at[:, 2].set(hx).at[:, 3].set(hy)
    bots = ws.bot_states.replace(
        alive=jnp.ones((p.n_pred,), dtype=bool),
        energy=jnp.full((p.n_pred,), p.init_e, jnp.float32),
        pos_x=px,
        pos_y=py,
        memory=mem,
    )
    return ws.replace(bot_states=bots, rng=rng)


def _predator_stats(p, world_state, rng):
    rng, k_turn, k_resp = jax.random.split(world_state.rng, 3)
    b = world_state.bot_states
    a = world_state.agent_states
    # Store respawn countdown normalized in [0, 1] so JaxLife's _clip_state(memory, -1, 1) preserves it.
    timer = b.memory[:, 0]
    step_dec = 1.0 / max(p.respawn_steps, 1.0)
    was_active = timer <= 1e-6
    killed = was_active & (b.energy <= 1e-3)
    new_timer = jnp.where(killed, 1.0, jnp.maximum(timer - step_dec, 0.0))
    respawn_now = (timer > 1e-6) & (new_timer <= 1e-6)
    active_now = was_active & (~killed)

    # Nearest living prey for every predator.
    dx_a = (a.pos_x[None, :] - b.pos_x[:, None] + p.half) % p.world_size - p.half
    dy_a = (a.pos_y[None, :] - b.pos_y[:, None] + p.half) % p.world_size - p.half
    dist_a = jnp.hypot(dx_a, dy_a) + jnp.where(a.alive[None, :], 0.0, 1e6 * p.world_size)
    j_min = jnp.argmin(dist_a, axis=-1)
    rows = jnp.arange(p.n_pred)
    d_min = dist_a[rows, j_min]
    tx = dx_a[rows, j_min]
    ty = dy_a[rows, j_min]
    t_norm = jnp.maximum(d_min, 1e-5)
    ux, uy = tx / t_norm, ty / t_norm

    any_prey = a.alive.any()
    retreating = any_prey & (b.energy < p.retreat_e)
    chasing = any_prey & (~retreating) & (d_min <= p.sight_px)

    # Patrol heading with gentle random drift when no prey is in sight.
    hx, hy = b.memory[:, 2], b.memory[:, 3]
    dtheta = 0.25 * jax.random.normal(k_turn, (p.n_pred,))
    c_t, s_t = jnp.cos(dtheta), jnp.sin(dtheta)
    nhx = hx * c_t - hy * s_t
    nhy = hx * s_t + hy * c_t
    h_norm = jnp.maximum(jnp.hypot(nhx, nhy), 1e-5)
    nhx, nhy = nhx / h_norm, nhy / h_norm
    return SimpleNamespace(
        rng=rng,
        k_resp=k_resp,
        killed=killed,
        new_timer=new_timer,
        respawn_now=respawn_now,
        active_now=active_now,
        j_min=j_min,
        d_min=d_min,
        ux=ux,
        uy=uy,
        any_prey=any_prey,
        retreating=retreating,
        chasing=chasing,
        nhx=nhx,
        nhy=nhy,
    )


def _predator_velocity(p, s):
    if p.behavior == "flee":
        fleeing = s.any_prey & (s.d_min <= p.sight_px)
        # An agent exactly on the prey gives no direction (ux = uy = 0): run along the patrol heading then.
        away = s.d_min > 1e-3
        vx = jnp.where(fleeing, jnp.where(away, -s.ux, s.nhx) * p.speed, s.nhx * 0.5 * p.speed)
        vy = jnp.where(fleeing, jnp.where(away, -s.uy, s.nhy) * p.speed, s.nhy * 0.5 * p.speed)
    elif p.behavior == "static":
        vx = jnp.zeros_like(s.nhx)
        vy = jnp.zeros_like(s.nhy)
    else:
        vx = jnp.where(s.retreating, -s.ux * p.speed, jnp.where(s.chasing, s.ux * p.speed, s.nhx * 0.5 * p.speed))
        vy = jnp.where(s.retreating, -s.uy * p.speed, jnp.where(s.chasing, s.uy * p.speed, s.nhy * 0.5 * p.speed))
    return vx, vy


def _predator_positions(p, s, b, a, k_resp, vx, vy):
    next_x = (b.pos_x + jnp.where(s.active_now, vx, 0.0)) % p.world_size
    next_y = (b.pos_y + jnp.where(s.active_now, vy, 0.0)) % p.world_size

    # Respawn killed predators after cooldown at a safe position.
    rx, ry, rhx, rhy = _pick_safe_pos(p, k_resp, a.pos_x, a.pos_y, a.alive)
    pos_x = jnp.where(s.respawn_now, rx, next_x)
    pos_y = jnp.where(s.respawn_now, ry, next_y)
    out_hx = jnp.where(s.respawn_now, rhx, s.nhx)
    out_hy = jnp.where(s.respawn_now, rhy, s.nhy)
    regened = jnp.minimum(p.init_e, b.energy + p.regen)
    energy = jnp.where(s.respawn_now, p.init_e, jnp.where(s.active_now, regened, 0.0))
    mem = b.memory.at[:, 0].set(s.new_timer).at[:, 2].set(out_hx).at[:, 3].set(out_hy)
    bots_new = b.replace(alive=s.active_now | s.respawn_now, energy=energy, pos_x=pos_x, pos_y=pos_y, memory=mem)
    return bots_new


def _predator_damage(p, s, b, a, world_state, metrics):
    # Apply physical bite damage from active, non-retreating predators within attack range.
    bites = s.active_now & s.chasing & (s.d_min <= p.attack_px) & (p.behavior == "hunt")
    dmg_per_agent = jnp.zeros_like(a.energy).at[s.j_min].add(jnp.where(bites, p.damage, 0.0))
    a_energy = jnp.maximum(a.energy - dmg_per_agent, 0.0)
    a_alive = a.alive & (a_energy > 0.0)
    agents_new = a.replace(energy=a_energy, alive=a_alive)

    if p.carcass_food > 0.0:
        # Physical carcass drop on predator death: 5-cell plus pattern (25% center, 18.75% each cardinal).
        bx = jnp.floor(b.pos_x / p.cell).astype(jnp.int32) % p.map_size
        by = jnp.floor(b.pos_y / p.cell).astype(jnp.int32) % p.map_size
        amt = jnp.where(s.killed, p.carcass_food, 0.0)
        t_e = world_state.terrain.energy_amt.at[bx, by].add(0.25 * amt)
        for ox, oy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            t_e = t_e.at[(bx + ox) % p.map_size, (by + oy) % p.map_size].add(0.1875 * amt)
        terrain_new = world_state.terrain.replace(energy_amt=jnp.minimum(t_e, p.max_cell))
    else:
        terrain_new = world_state.terrain

    metrics["pred_active"] = (s.active_now | s.respawn_now).sum()
    metrics["pred_kills"] = s.killed.sum()
    metrics["pred_damage"] = dmg_per_agent.sum()
    return agents_new, terrain_new


def _bot_update_predators(p, world_state, metrics):
    s = _predator_stats(p, world_state, world_state.rng)
    vx, vy = _predator_velocity(p, s)
    bots_new = _predator_positions(p, s, world_state.bot_states, world_state.agent_states, s.k_resp, vx, vy)
    agents_new, terrain_new = _predator_damage(
        p, s, world_state.bot_states, world_state.agent_states, world_state, metrics
    )
    return world_state.replace(agent_states=agents_new, bot_states=bots_new, terrain=terrain_new, rng=s.rng)


def predator_bot_rules(world, config: dict) -> None:
    """Physical `hit`-based predators on JaxLife's BotState (ADR 0005 Step 3; no magic neighbor-count flee rules).

    Predators stalk the nearest living prey within `PRED_SIGHT_RANGE` at `PRED_SPEED` and deal `PRED_DAMAGE` within
    `PRED_ATTACK_RANGE`. Prey damage predators physically via JaxLife's existing `action.hit` (`HIT_STRENGTH`,
    `HIT_DISTANCE_DECAY`). A predator retreats away from prey only when accumulated hit damage drops its health under
    `PRED_RETREAT_ENERGY`, and dies (respawning after `PRED_RESPAWN_STEPS`) when health hits 0.

    `PRED_BEHAVIOR` picks how a bot acts: "hunt" (the default, described above), "flee" (prey: runs from the nearest
    living agent within `PRED_SIGHT_RANGE`, wanders otherwise, never bites), or "static" (tough food: never moves and
    never bites; agents crack it with `hit`, and `PRED_REGEN` closes it again). Health, death, carcass food, and
    respawn work the same in every mode. No mode adds a random draw, so the draws stay the same as in "hunt".
    """
    p = _predator_params(config)
    if p is None:
        return
    init_orig = world.initialize
    world.initialize = lambda key: _init_with_predators(p, init_orig, key)
    world.bot_update = lambda ws, metrics: _bot_update_predators(p, ws, metrics)
