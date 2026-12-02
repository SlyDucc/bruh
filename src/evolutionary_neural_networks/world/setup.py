"""Builds a JaxLife World with this project's map and brains swapped in."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from evolutionary_neural_networks.brains.actions import FOOD_ONLY_ACTIONS, SOCIAL_FOOD_ACTIONS
from evolutionary_neural_networks.brains.mixed import MixedBrain, keep_type_on_mutation


def brain_factories() -> dict:
    from agent_brains.lstm_brain import LSTMBrain  # JaxLife

    from evolutionary_neural_networks.brains.growing import GrowingBrain
    from evolutionary_neural_networks.brains.hebbian import HebbianBrain
    from evolutionary_neural_networks.brains.mlp import MLPBrain
    from evolutionary_neural_networks.brains.reference import ForagerBrain, GreedyBrain, RandomBrain, StillBrain

    return {
        "lstm": LSTMBrain,
        "mlp": MLPBrain,
        "hebbian": HebbianBrain,
        "growing": GrowingBrain,
        "random": RandomBrain,
        "still": StillBrain,
        "greedy": GreedyBrain,
        "forager": ForagerBrain,
    }


def parse_shares(text: str) -> dict[str, float]:
    """Parses "lstm=0.5,mlp=0.5" (or "lstm") into {name: share}."""
    shares = {}
    for part in text.split(","):
        name, _, value = part.strip().partition("=")
        shares[name] = float(value) if value else 1.0
    known = brain_factories()
    unknown = set(shares) - set(known)
    if unknown:
        raise ValueError(f"unknown brain types {sorted(unknown)}; known: {sorted(known)}")
    return shares


def reseed_from_longest_lived(agent, config: dict):
    """A replacement for JaxLife's random agents after an extinction: children of the longest-lived dead agents.

    A dead agent keeps its genome and its age at death in its slot until a new agent takes the slot, so at an
    extinction the slots hold the last agents' genomes. The RESEED_PARENTS slots with the highest age (at most
    MIN_AGENTS) are the parents, and each gives mutated children (the same mutation as a birth) at random places
    with INITIAL_ENERGY. Evolution then goes on from the best recent survivors, not from scratch. Same signature
    as Agent.reproduce; slot i of the result is a child of the (i mod parents)-th longest-lived agent.

    The parents must be fewer than the agents of one generation. In a world with no births, a generation is the
    MIN_AGENTS refilled agents, and picking all of them would be no selection: the genomes only drift.
    """
    k = max(min(int(config.get("RESEED_PARENTS", 4)), int(config["MIN_AGENTS"])), 1)
    size = config["MAP_SIZE"] * config["CELL_SIZE"]

    def reseed(rng, parent_idxs, world_state):
        a = world_state.agent_states
        n = parent_idxs.shape[0]
        picks = jnp.argsort(-a.age)[jnp.arange(n) % k]
        rng_m, rng_x, rng_y = jax.random.split(rng, 3)
        parents = jax.tree.map(lambda x: x[picks], a)
        kids = jax.vmap(agent.mutate)(jax.random.split(rng_m, n), parents)
        return kids.replace(
            pos_x=jax.random.uniform(rng_x, (n,), minval=0, maxval=size),
            pos_y=jax.random.uniform(rng_y, (n,), minval=0, maxval=size),
        )

    return reseed


def forget_older_dead_after_reseed(world) -> None:
    """Wraps world.agent_update so that after each extinction refill, dead slots have age 0.

    reseed_from_longest_lived ranks the dead slots by age. A slot keeps its dead agent until a new agent takes it,
    so without this the ranking would also hold agents from long ago. A few agents that lived long by luck then
    stay at the top, every refill copies them again, and evolution stops. With the ages of the other dead slots
    at 0 after a refill, the next refill picks only from agents born since this one.
    """
    agent_update = world.agent_update

    def agent_update_then_forget(world_state, metrics):
        world_state = agent_update(world_state, metrics)
        a = world_state.agent_states
        refilled = metrics["num_new_random"] > 0
        age = jnp.where(refilled & ~a.alive, 0.0, a.age)
        return world_state.replace(agent_states=a.replace(age=age))

    world.agent_update = agent_update_then_forget


def random_agents_only_when_used(agent, config: dict) -> None:
    """Wraps agent.reproduce so it builds random genomes only on steps that add random agents.

    JaxLife's reproduce makes a child for every slot, and a fresh random agent (a full network init) for
    every slot, then keeps the random ones only where no parent reproduced. World.agent_update uses those
    random agents only when the population is below MIN_AGENTS (or empty, with ONLY_RESET_WHEN_NO_AGENTS),
    which is rare, but the network init took about 95% of each step. On other steps this runs only the
    children part. The slots that agent_update uses get the same values, with the same random keys.

    With config RESEED "evolved" (the food world default), the agents added after an extinction are children of
    the longest-lived dead agents (reseed_from_longest_lived), not random agents.

    Under jax.vmap the cond runs both branches, so this saves nothing in vmapped worlds. With MIN_AGENTS 0
    (the benchmark arena, which runs under vmap) no random agent is ever added, so only the children part
    is built.
    """
    reproduce = agent.reproduce

    def children_only(rng, parent_idxs, world_state):
        rng, rng_child, _ = jax.random.split(rng, 3)  # the same keys as JaxLife's reproduce
        rng_childs = jax.random.split(rng_child, parent_idxs.shape[0])
        parent_states = jax.tree.map(lambda x: x[parent_idxs], world_state.agent_states)
        return jax.vmap(agent.mutate)(rng_childs, parent_states)

    if config["MIN_AGENTS"] == 0:
        agent.reproduce = children_only
        return

    reseed = config.get("RESEED", "random")
    if reseed not in ("random", "evolved"):
        raise ValueError(f"RESEED must be random or evolved, not {reseed!r}")
    if reseed == "evolved" and not config["ONLY_RESET_WHEN_NO_AGENTS"]:
        raise ValueError("RESEED 'evolved' requires ONLY_RESET_WHEN_NO_AGENTS=True (partial refills are unsupported)")
    refill = reseed_from_longest_lived(agent, config) if reseed == "evolved" else reproduce

    def reproduce_lazy(rng, parent_idxs, world_state):
        # The same count as World.agent_update, which passes the agent states it then counts.
        num_agents = jnp.sum(world_state.agent_states.alive) + jnp.sum(parent_idxs != -1)
        if config["ONLY_RESET_WHEN_NO_AGENTS"]:
            needs_random = num_agents == 0
        else:
            needs_random = num_agents < config["MIN_AGENTS"]
        return jax.lax.cond(needs_random, refill, children_only, rng, parent_idxs, world_state)

    agent.reproduce = reproduce_lazy


def reproduction_rules(agent, config: dict) -> None:
    """Wraps agent.act so reproduction needs REPRODUCE_THRESHOLD energy and costs the parent REPRODUCE_COST.

    JaxLife's own cost and threshold are off in the food world (MAX_REPRODUCE_COST 0), so its act lets every
    living agent that asks reproduce, for free. This keeps a request only when the parent's energy at the
    start of the step is at least the threshold, and takes the cost from the parent. The child starts with
    INITIAL_ENERGY, which must be less than the cost, so a birth never adds energy to the world.

    The parent pays even if no free slot is left for the child (as in JaxLife).
    """
    threshold, cost, child = config["REPRODUCE_THRESHOLD"], config["REPRODUCE_COST"], config["INITIAL_ENERGY"]
    if not cost > child:
        raise ValueError(f"REPRODUCE_COST ({cost}) must be more than the child's INITIAL_ENERGY ({child})")
    if not threshold >= cost:
        raise ValueError(f"REPRODUCE_THRESHOLD ({threshold}) must be at least REPRODUCE_COST ({cost})")
    if config.get("MAX_REPRODUCE_COST", 0.0) != 0.0:
        raise ValueError("set MAX_REPRODUCE_COST to 0: JaxLife's own reproduction cost would be charged too")
    act = agent.act

    def act_with_rules(own_state, own_idx, world_state):
        diff, hidden, reproduce, action, energy_cost, eat_gain = act(own_state, own_idx, world_state)
        born = jnp.logical_and(jnp.asarray(reproduce) > 0, own_state.energy >= threshold)
        agents = diff.agent_states
        diff = diff.replace(agent_states=agents.replace(energy=agents.energy.at[own_idx].add(-cost * born)))
        born = born.astype(jnp.asarray(reproduce).dtype)
        return diff, hidden, born, action, energy_cost + cost * born, eat_gain

    agent.act = act_with_rules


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


def sensory_range_rules(agent, config: dict) -> None:
    """Wraps agent.collect_obs (and agent.act when HEAR_RANGE > 0) for ADR 0005 vision/hearing ranges.

    - `VISION_RANGE` (R > 0): zero-masks `obs.grid` cells outside Chebyshev radius R (keeping 9x9 shape) and
      limits visual detection of silent neighbours to `(R + 0.5) * CELL_SIZE`.
    - Signed wrapped `(dx, dy)` in `obs.agents[:, 2:4]` replace JaxLife's unsigned `abs` offsets when
      `GROW_SOCIAL`, `VISION_RANGE > 0`, or `HEAR_RANGE > 0` is active.
    - `HEAR_RANGE` (H > 0): attenuates neighbour broadcast `self_message` and `message_other` delivery linearly
      to 0 at `H * CELL_SIZE`, and lets an agent detect the direction of an active call beyond `VISION_RANGE`.
    """
    from evolutionary_neural_networks.brains.reference import TERRAIN_FIELDS

    r_max = int(config["TERRAIN_VIEW_RANGE"])
    r_vis = int(config.get("VISION_RANGE", 0))
    r_hear = float(config.get("HEAR_RANGE", 0.0))
    if r_vis < 0 or r_vis > r_max:
        raise ValueError(f"VISION_RANGE must be from 0 to TERRAIN_VIEW_RANGE ({r_max}), not {r_vis}")
    if r_hear < 0.0:
        raise ValueError(f"HEAR_RANGE must be 0 or more, not {r_hear}")
    cell = float(config["CELL_SIZE"])
    world_size = float(config["MAP_SIZE"]) * cell
    half = 0.5 * world_size
    side = 2 * r_max + 1
    self_msg_off = 4 + int(config["ACTION_REP_SIZE"]) + int(config["ID_SIZE"])
    other_msg_off = self_msg_off + int(config["MESSAGE_SIZE"])
    vis_px = (float(r_vis) + 0.5) * cell if r_vis > 0 else jnp.inf
    hear_px = r_hear * cell if r_hear > 0.0 else jnp.inf

    if r_vis > 0:
        offsets = jnp.arange(-r_max, r_max + 1)
        dy_g, dx_g = jnp.meshgrid(offsets, offsets, indexing="ij")
        grid_mask = ((jnp.abs(dx_g) <= r_vis) & (jnp.abs(dy_g) <= r_vis)).astype(jnp.float32)[:, None, :]
    else:
        grid_mask = None

    collect_obs = agent.collect_obs

    def collect_with_ranges(own_state, own_idx, world_state):
        obs, infos = collect_obs(own_state, own_idx, world_state)
        grid = obs.grid
        if grid_mask is not None:
            grid = (grid.reshape(side, TERRAIN_FIELDS, side) * grid_mask).reshape(-1)
        idxs = infos["agent_idxs"]
        raw_dx = (world_state.agent_states.pos_x[idxs] - own_state.pos_x + half) % world_size - half
        raw_dy = (world_state.agent_states.pos_y[idxs] - own_state.pos_y + half) % world_size - half
        dist = jnp.hypot(raw_dx, raw_dy)
        nbr_alive = world_state.agent_states.alive[idxs] & (idxs != own_idx)
        seen = nbr_alive & (dist <= vis_px)
        audible = nbr_alive & (dist <= hear_px)
        if r_hear > 0.0:
            atten = jnp.where(audible, jnp.clip(1.0 - dist / hear_px, 0.0, 1.0), 0.0)
        else:
            atten = audible.astype(jnp.float32)
        nbr_self_msg = obs.agents[:, self_msg_off:other_msg_off] * atten[:, None]
        has_msg = jnp.max(jnp.abs(nbr_self_msg), axis=-1) > 1e-3
        detectable = seen | (audible & has_msg)
        agents = jnp.where(seen[:, None], obs.agents, 0.0)
        agents = agents.at[:, 0].set(jnp.where(seen, obs.agents[:, 0], jnp.log(1e-4)))
        agents = agents.at[:, 2].set(jnp.where(detectable, raw_dx, 0.0))
        agents = agents.at[:, 3].set(jnp.where(detectable, raw_dy, 0.0))
        agents = agents.at[:, self_msg_off:other_msg_off].set(nbr_self_msg)
        return obs.replace(grid=grid, agents=agents), infos

    agent.collect_obs = collect_with_ranges

    if r_hear > 0.0:
        act = agent.act

        def act_with_hear_range(own_state, own_idx, world_state):
            diff, hidden, reproduce, action, energy_cost, eat_gain = act(own_state, own_idx, world_state)
            all_dx = (world_state.agent_states.pos_x - own_state.pos_x + half) % world_size - half
            all_dy = (world_state.agent_states.pos_y - own_state.pos_y + half) % world_size - half
            all_dist = jnp.hypot(all_dx, all_dy)
            in_hear = world_state.agent_states.alive & (all_dist <= hear_px)
            atten = jnp.where(in_hear, jnp.clip(1.0 - all_dist / hear_px, 0.0, 1.0), 0.0)
            a = diff.agent_states
            a = a.replace(other_message=a.other_message * atten[:, None])
            return diff.replace(agent_states=a), hidden, reproduce, action, energy_cost, eat_gain

        agent.act = act_with_hear_range


def growing_size_cost_rules(agent, config: dict, growing_type_idx: int) -> None:
    """Wraps agent.act so living `growing` agents pay energy per active synapse and hidden neuron each step."""
    from evolutionary_neural_networks.brains.growing import growing_n_outputs

    cost_syn = float(config.get("GROW_COST_SYNAPSE", 0.0))
    cost_neu = float(config.get("GROW_COST_NEURON", 0.0))
    if cost_syn < 0 or cost_neu < 0:
        raise ValueError("GROW_COST_SYNAPSE and GROW_COST_NEURON must be 0 or more")
    if cost_syn == 0.0 and cost_neu == 0.0:
        return
    n_out = growing_n_outputs(config)
    act = agent.act

    def act_with_size_cost(own_state, own_idx, world_state):
        diff, hidden, reproduce, action, energy_cost, eat_gain = act(own_state, own_idx, world_state)
        is_growing = (own_state.genome_params["type"] == growing_type_idx) & own_state.alive
        c = hidden["growing"]
        h_max = c["node_mask"].shape[0] - n_out
        size_cost = jnp.where(
            is_growing, cost_syn * c["conn_mask"].sum() + cost_neu * c["node_mask"][:h_max].sum(), 0.0
        )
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


def build_world(
    config: dict,
    *,
    food: bool,
    shares: dict[str, float] | None = None,
    allowed_actions: tuple[str, ...] | None = None,
):
    """A JaxLife World. With `food`, the RandomFood map and food-only actions; with `shares`, a MixedBrain.

    `allowed_actions` replaces the action mask (default: FOOD_ONLY_ACTIONS in the food world, none otherwise).
    """
    from world.world import World  # JaxLife

    from evolutionary_neural_networks.world.food import RandomFood

    world = World(config)
    random_agents_only_when_used(world.agent, config)
    if config.get("RESEED") == "evolved" and config["MIN_AGENTS"] > 0:
        forget_older_dead_after_reseed(world)
    if "REPRODUCE_THRESHOLD" in config:  # the food world; older snapshots keep JaxLife's rules
        reproduction_rules(world.agent, config)
    if food:
        world.terrain.terrain = RandomFood(config)
        if config.get("FOOD_CUES"):
            cue_poison_rules(world.agent, config)
        if config.get("MOTOR_FLIP"):
            motor_flip_rules(world.agent, config)
        if config.get("WATER_BODIES", 0) > 0:
            water_blocks_movement(world.agent, config)
            start_on_land(world, config)
        if int(config.get("START_NEAR_FOOD", 0)) > 0:
            start_near_food(world, config)
        if (
            config.get("GROW_SOCIAL")
            or int(config.get("VISION_RANGE", 0)) > 0
            or float(config.get("HEAR_RANGE", 0.0)) > 0.0
        ):
            sensory_range_rules(world.agent, config)
        shares = shares or {"lstm": 1.0}  # the food-only action mask lives in MixedBrain
    if shares:
        factories = brain_factories()
        brains = {name: factories[name](config) for name in shares}
        if allowed_actions is None and food:
            allowed_actions = SOCIAL_FOOD_ACTIONS if config.get("GROW_SOCIAL") else FOOD_ONLY_ACTIONS
        world.agent.network = MixedBrain(brains, shares, allowed_actions)
        keep_type_on_mutation(world.agent)
        if "growing" in shares:
            growing_mutation_rules(world.agent, config)
            if config.get("GROW_COST_SYNAPSE", 0.0) > 0.0 or config.get("GROW_COST_NEURON", 0.0) > 0.0:
                growing_size_cost_rules(world.agent, config, tuple(brains).index("growing"))
    return world
