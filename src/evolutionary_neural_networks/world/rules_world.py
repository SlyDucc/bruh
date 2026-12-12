"""World rule wrappers for water, cues, spawning, growing costs, hits, and energy caps."""

from __future__ import annotations

import jax
import jax.numpy as jnp


def _is_water(terrain, x, y, config: dict) -> jnp.ndarray:
    """Whether the cell at world position (x, y) is water (the map wraps)."""
    from evolutionary_neural_networks.world.config import WATER_MOVE_COST

    cell, size = config["CELL_SIZE"], config["MAP_SIZE"]
    cx = (jnp.floor(x / cell).astype(jnp.int32)) % size
    cy = (jnp.floor(y / cell).astype(jnp.int32)) % size
    return terrain.move_cost[cx, cy] >= WATER_MOVE_COST


def water_blocks_movement(agent, config: dict) -> None:
    """Wraps agent.act so an agent cannot move onto water (WATER_BODIES in world/food.py).

    If the whole move ends on water, the agent keeps the part along x or along y that ends on land (it slides
    along the shore), else it stays. It still pays the energy for the move it asked for. An agent that is on
    water (a new agent placed there) moves freely, so it can get out.
    """
    act = agent.act

    def act_on_land(own_state, own_idx, world_state):
        diff, hidden, reproduce, action, energy_cost, eat_gain = act(own_state, own_idx, world_state)
        a = diff.agent_states
        x, y = own_state.pos_x, own_state.pos_y
        dx, dy = a.pos_x[own_idx], a.pos_y[own_idx]
        t = world_state.terrain
        free = _is_water(t, x, y, config)
        whole = ~_is_water(t, x + dx, y + dy, config)
        only_x = ~_is_water(t, x + dx, y, config)
        only_y = ~_is_water(t, x, y + dy, config)
        keep_x = free | whole | only_x
        keep_y = free | whole | (~only_x & only_y)
        a = a.replace(pos_x=a.pos_x.at[own_idx].set(dx * keep_x), pos_y=a.pos_y.at[own_idx].set(dy * keep_y))
        return diff.replace(agent_states=a), hidden, reproduce, action, energy_cost, eat_gain

    agent.act = act_on_land


def cue_poison_rules(agent, config: dict) -> None:
    """Wraps agent.act for FOOD_CUES worlds: eating a poison cell removes energy instead of adding it.

    With FOOD_CUE_RANDOM False, terrain.energy_gain holds 1.0 (Type A) or 2.0 (Type B). With FOOD_CUE_RANDOM
    True, terrain.energy_gain holds the encoded per-episode colours eg_A, eg_B in [0.5, 1.5] (stored in
    base_terrain.bits[2, 4..5]). Episode polarity lives in base_terrain.bits[2, 0] (+1: Type A is food; -1:
    Type B is food). On a poison cell, +eat_gain becomes -FOOD_POISON_RATIO * eat_gain, and eat_gain is 0.
    """
    poison_ratio = float(config.get("FOOD_POISON_RATIO", 1.0))
    if poison_ratio < 0:
        raise ValueError(f"FOOD_POISON_RATIO must be 0 or more, not {poison_ratio}")
    cue_random = bool(config.get("FOOD_CUE_RANDOM", False))
    cell, size = config["CELL_SIZE"], config["MAP_SIZE"]
    act = agent.act

    def act_with_cues(own_state, own_idx, world_state):
        diff, hidden, reproduce, action, energy_cost, eat_gain = act(own_state, own_idx, world_state)
        gx = (own_state.pos_x // cell).astype(jnp.int32) % size
        gy = (own_state.pos_y // cell).astype(jnp.int32) % size
        eg = world_state.terrain.energy_gain[gx, gy]
        if cue_random:
            eg_a = world_state.base_terrain.bits[2, 4]
            eg_b = world_state.base_terrain.bits[2, 5]
            has_item = eg >= 0.25
            is_a = jnp.abs(eg - eg_a) <= jnp.abs(eg - eg_b)
            cell_cue = jnp.where(has_item, jnp.where(is_a, 1.0, -1.0), 0.0)
        else:
            cell_cue = jnp.where(eg >= 1.5, -1.0, jnp.where(eg >= 0.5, 1.0, 0.0))
        polarity = world_state.base_terrain.bits[2, 0]
        is_poison = (cell_cue * polarity) < 0.0
        delta_e = jnp.where(is_poison & own_state.alive, -(1.0 + poison_ratio) * eat_gain, 0.0)
        agents = diff.agent_states
        diff = diff.replace(agent_states=agents.replace(energy=agents.energy.at[own_idx].add(delta_e)))
        real_food = jnp.where(is_poison, jnp.zeros_like(eat_gain), eat_gain)
        return diff, hidden, reproduce, action, energy_cost, real_food

    agent.act = act_with_cues


def motor_flip_rules(agent, config: dict) -> None:
    """Wraps agent.act for MOTOR_FLIP worlds: multiplies movement (dx, dy) by base_terrain.bits[2, 1..2]."""
    act = agent.act

    def act_flipped(own_state, own_idx, world_state):
        diff, hidden, reproduce, action, energy_cost, eat_gain = act(own_state, own_idx, world_state)
        sx = world_state.base_terrain.bits[2, 1]
        sy = world_state.base_terrain.bits[2, 2]
        sx = jnp.where(sx == 0.0, 1.0, sx)
        sy = jnp.where(sy == 0.0, 1.0, sy)
        a = diff.agent_states
        a = a.replace(pos_x=a.pos_x.at[own_idx].multiply(sx), pos_y=a.pos_y.at[own_idx].multiply(sy))
        return diff.replace(agent_states=a), hidden, reproduce, action, energy_cost, eat_gain

    agent.act = act_flipped


def start_on_land(world, config: dict) -> None:
    """Wraps world.initialize so agents that start on water move to the middle of a random land cell."""
    initialize = world.initialize
    cell, size = config["CELL_SIZE"], config["MAP_SIZE"]

    def initialize_on_land(rng):
        rng, rng_move = jax.random.split(rng)
        ws = initialize(rng)
        a = ws.agent_states
        wet = _is_water(ws.terrain, a.pos_x, a.pos_y, config)
        land = ~_is_water(ws.terrain, (jnp.arange(size * size) // size + 0.5) * cell,
                          (jnp.arange(size * size) % size + 0.5) * cell, config)  # fmt: skip
        picks = jax.random.categorical(rng_move, jnp.where(land, 0.0, -jnp.inf), shape=wet.shape)
        x = jnp.where(wet, (picks // size + 0.5) * cell, a.pos_x)
        y = jnp.where(wet, (picks % size + 0.5) * cell, a.pos_y)
        return ws.replace(agent_states=a.replace(pos_x=x, pos_y=y))

    world.initialize = initialize_on_land


def start_near_food(world, config: dict) -> None:
    """Wraps world.initialize so agents start on an empty land cell within 1..START_NEAR_FOOD cells of a patch.

    Prefers cells near a rich patch cluster (>= 96 energy in its 3x3 neighborhood) so agents do not spawn next
    to an isolated lake-edge crumb, and keeps `still` at 0 food because the starting cell itself is empty.
    """
    max_dist = int(config.get("START_NEAR_FOOD", 0))
    if max_dist < 0:
        raise ValueError(f"START_NEAR_FOOD must be 0 or more, not {max_dist}")
    if max_dist == 0:
        return
    initialize = world.initialize
    cell, size = config["CELL_SIZE"], config["MAP_SIZE"]
    coords = jnp.arange(size * size)
    xs_world = (coords // size + 0.5) * cell
    ys_world = (coords % size + 0.5) * cell

    def initialize_near_food(rng):
        rng, rng_pick = jax.random.split(rng)
        ws = initialize(rng)
        a = ws.agent_states
        land = ~_is_water(ws.terrain, xs_world, ys_world, config).reshape(size, size)
        has_food = ws.terrain.energy_amt > 1.0
        nbr_sum = jnp.zeros((size, size), dtype=jnp.float32)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                nbr_sum = nbr_sum + jnp.roll(jnp.roll(ws.terrain.energy_amt, dx, axis=0), dy, axis=1)
        rich = nbr_sum >= 96.0
        target = jnp.where(rich.any(), rich, has_food)
        near = jnp.zeros((size, size), dtype=bool)
        for dx in range(-max_dist, max_dist + 1):
            for dy in range(-max_dist, max_dist + 1):
                if dx == 0 and dy == 0:
                    continue
                near = near | jnp.roll(jnp.roll(target, dx, axis=0), dy, axis=1)
        cand = land & (~has_food) & near
        fallback = land & near
        valid = jnp.where(cand.any(), cand, jnp.where(fallback.any(), fallback, land)).reshape(-1)
        picks = jax.random.categorical(rng_pick, jnp.where(valid, 0.0, -jnp.inf), shape=a.pos_x.shape)
        x = (picks // size + 0.5) * cell
        y = (picks % size + 0.5) * cell
        return ws.replace(agent_states=a.replace(pos_x=x, pos_y=y))

    world.initialize = initialize_near_food


def spawn_separation_rules(world, config: dict) -> None:
    """Wraps world.initialize so slots 1..N-1 spawn at toroidal distance [SPAWN_MIN_SEP, SPAWN_MAX_SEP] from slot 0."""
    min_sep = float(config.get("SPAWN_MIN_SEP", 0.0))
    max_sep = float(config.get("SPAWN_MAX_SEP", 0.0))
    if min_sep < 0.0 or max_sep < 0.0 or (max_sep > 0.0 and max_sep < min_sep):
        raise ValueError(f"invalid SPAWN_MIN_SEP ({min_sep}) / SPAWN_MAX_SEP ({max_sep})")
    if min_sep == 0.0 and max_sep == 0.0:
        return
    initialize = world.initialize
    cell, size = config["CELL_SIZE"], config["MAP_SIZE"]
    coords = jnp.arange(size * size)
    gx_grid = (coords // size).reshape(size, size)
    gy_grid = (coords % size).reshape(size, size)
    xs_world = (coords // size + 0.5) * cell
    ys_world = (coords % size + 0.5) * cell
    half_c = size // 2

    def initialize_separated(rng):
        rng, rng_pick = jax.random.split(rng)
        ws = initialize(rng)
        a = ws.agent_states
        cx0 = (jnp.floor(a.pos_x[0] / cell).astype(jnp.int32)) % size
        cy0 = (jnp.floor(a.pos_y[0] / cell).astype(jnp.int32)) % size
        dx = ((gx_grid - cx0 + half_c) % size) - half_c
        dy = ((gy_grid - cy0 + half_c) % size) - half_c
        dist = jnp.hypot(dx.astype(jnp.float32), dy.astype(jnp.float32))
        land = ~_is_water(ws.terrain, xs_world, ys_world, config).reshape(size, size)
        has_food = ws.terrain.energy_amt > 1.0
        in_band = dist >= min_sep
        if max_sep > 0.0:
            in_band = in_band & (dist <= max_sep)
        cand = land & (~has_food) & in_band
        fallback = land & in_band
        valid = jnp.where(cand.any(), cand, jnp.where(fallback.any(), fallback, land)).reshape(-1)
        picks = jax.random.categorical(rng_pick, jnp.where(valid, 0.0, -jnp.inf), shape=a.pos_x.shape)
        is_slot0 = jnp.arange(a.pos_x.shape[0]) == 0
        x = jnp.where(is_slot0, a.pos_x, (picks // size + 0.5) * cell)
        y = jnp.where(is_slot0, a.pos_y, (picks % size + 0.5) * cell)
        return ws.replace(agent_states=a.replace(pos_x=x, pos_y=y))

    world.initialize = initialize_separated


def growing_size_cost_rules(agent, config: dict, growing_type_idx: int) -> None:
    """Wraps agent.act so living `growing` agents pay energy per active synapse, hidden neuron, and hormone weight."""
    from evolutionary_neural_networks.brains.growing import growing_n_outputs, hormone_weight_count, synapse_count

    cost_syn = float(config.get("GROW_COST_SYNAPSE", 0.0))
    cost_neu = float(config.get("GROW_COST_NEURON", 0.0))
    cost_hrm = float(config.get("GROW_COST_HORMONE", 0.0))
    if cost_syn < 0 or cost_neu < 0 or cost_hrm < 0:
        raise ValueError("GROW_COST_SYNAPSE, GROW_COST_NEURON, and GROW_COST_HORMONE must be 0 or more")
    if cost_syn == 0.0 and cost_neu == 0.0 and cost_hrm == 0.0:
        return
    n_out = growing_n_outputs(config)
    n_hrm = int(config.get("GROW_HORMONES", 0))
    act = agent.act

    def act_with_size_cost(own_state, own_idx, world_state):
        diff, hidden, reproduce, action, energy_cost, eat_gain = act(own_state, own_idx, world_state)
        is_growing = (own_state.genome_params["type"] == growing_type_idx) & own_state.alive
        c = hidden["growing"]
        h_max = c["node_mask"].shape[0] - n_out
        raw_cost = cost_syn * synapse_count(c) + cost_neu * c["node_mask"][:h_max].sum()
        if cost_hrm > 0.0 and n_hrm > 0:
            raw_cost = raw_cost + cost_hrm * hormone_weight_count(
                own_state.genome_params["params"]["growing"], c["node_mask"]
            )
        size_cost = jnp.where(is_growing, raw_cost, 0.0)
        agents = diff.agent_states
        diff = diff.replace(agent_states=agents.replace(energy=agents.energy.at[own_idx].add(-size_cost)))
        return diff, hidden, reproduce, action, energy_cost + size_cost, eat_gain

    agent.act = act_with_size_cost


def growing_mutation_rules(agent, config: dict) -> None:
    """Wraps agent.mutate so `growing` children mutate via `mutate_growing` (keeping binary masks intact)."""
    from evolutionary_neural_networks.brains.growing import growing_n_outputs, mutate_growing

    std = float(config["MUTATION_STD"])
    p_add_c = float(config.get("GROW_MUT_ADD_CONN", 0.25))
    p_del_c = float(config.get("GROW_MUT_DEL_CONN", 0.15))
    p_add_n = float(config.get("GROW_MUT_ADD_NEURON", 0.08))
    p_del_n = float(config.get("GROW_MUT_DEL_NEURON", 0.04))
    n_out = growing_n_outputs(config)
    mutate = agent.mutate

    def mutate_with_growing(rng, parent_state):
        k_base, k_grow = jax.random.split(rng)
        child = mutate(k_base, parent_state)
        g_parent = parent_state.genome_params["params"]["growing"]
        g_child = mutate_growing(
            k_grow,
            g_parent,
            std,
            p_add_conn=p_add_c,
            p_del_conn=p_del_c,
            p_add_neuron=p_add_n,
            p_del_neuron=p_del_n,
            n_out=n_out,
        )
        params = {**child.genome_params["params"], "growing": g_child}
        return child.replace(genome_params={**child.genome_params, "params": params})

    agent.mutate = mutate_with_growing


def _clamp_nonneg_hit(brain, hit_max: float = 0.0):
    """Wraps brain.apply so action.hit >= 0 (prevents JaxLife's signed hit from inverting HIT_COST).

    `hit_max > 0` also caps the hit at `hit_max`, so no brain can hit harder than the arena allows.
    """
    orig_apply = brain.apply

    def apply_nonneg_hit(genome, carry, obs):
        action, new_carry = orig_apply(genome, carry, obs)
        hit = jnp.maximum(action.hit, 0.0)
        if hit_max > 0.0:
            hit = jnp.minimum(hit, hit_max)
        return action.replace(hit=hit), new_carry

    brain.apply = apply_nonneg_hit


def no_agent_hits_rules(agent, config: dict) -> None:
    """With `HIT_AGENTS` False, a hit never hurts an agent (it still hurts bots), on the slow and the fast path.

    JaxLife and the fast step both take the hit damage to an agent from `infos["agent_diffs"]`, so a huge
    distance there makes `exp(-d * HIT_DISTANCE_DECAY)` zero. The observations are built before and do not change.
    """
    if bool(config.get("HIT_AGENTS", True)):
        return
    if float(config.get("HIT_DISTANCE_DECAY", 0.0)) <= 0.0:
        raise ValueError("HIT_AGENTS False needs HIT_DISTANCE_DECAY > 0 (the huge distance only zeroes a decaying hit)")
    if float(config.get("PUSH_SPEED", 0.0)) > 0.0:
        raise ValueError("HIT_AGENTS False needs PUSH_SPEED 0 (JaxLife's agent push also reads agent_diffs)")
    collect_orig = agent.collect_obs

    def collect_without_agent_hits(own_state, own_idx, world_state):
        obs, infos = collect_orig(own_state, own_idx, world_state)
        return obs, {**infos, "agent_diffs": jnp.full_like(infos["agent_diffs"], 1e6)}

    agent.collect_obs = collect_without_agent_hits


def death_penalty_rules(world, config: dict) -> None:
    """Subtracts DEATH_PENALTY * n_died energy from every surviving agent whenever any agent dies on a step."""
    death_penalty = float(config.get("DEATH_PENALTY", 0.0))
    if death_penalty <= 0.0:
        return
    step_orig = world.step

    def step_with_death_penalty(world_state, action):
        n_alive_before = world_state.agent_states.alive.sum()
        ws, metrics = step_orig(world_state, action)
        n_new = metrics.get("num_new", jnp.int32(0))
        al_end = ws.agent_states.alive
        n_died = jnp.maximum(n_alive_before + n_new - al_end.sum(), 0).astype(jnp.float32)
        pen = death_penalty * n_died
        e_pen = jnp.where(al_end, jnp.maximum(ws.agent_states.energy - pen, 0.0), ws.agent_states.energy)
        al_pen = al_end & (e_pen > 0.0)
        ws = ws.replace(agent_states=ws.agent_states.replace(energy=e_pen, alive=al_pen))
        return ws, metrics

    world.step = step_with_death_penalty


def max_energy_rules(world, config: dict) -> None:
    """Caps every agent's energy at MAX_ENERGY after agent_update (making internal hoarding bounded)."""
    max_e = float(config.get("MAX_ENERGY", 0.0))
    if max_e <= 0.0:
        return
    au_orig = world.agent_update

    def agent_update_capped(world_state, metrics):
        ws = au_orig(world_state, metrics)
        e_cap = jnp.minimum(ws.agent_states.energy, max_e)
        return ws.replace(agent_states=ws.agent_states.replace(energy=e_cap))

    world.agent_update = agent_update_capped
