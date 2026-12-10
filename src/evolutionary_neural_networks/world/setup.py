"""Builds a JaxLife World with this project's map and brains swapped in."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from evolutionary_neural_networks.brains.actions import food_world_actions
from evolutionary_neural_networks.brains.mixed import MixedBrain, keep_type_on_mutation


def brain_factories() -> dict:
    from agent_brains.lstm_brain import LSTMBrain  # JaxLife

    from evolutionary_neural_networks.brains.growing import GrowingBrain
    from evolutionary_neural_networks.brains.hebbian import HebbianBrain
    from evolutionary_neural_networks.brains.mlp import MLPBrain
    from evolutionary_neural_networks.brains.reference import (
        ForagerBrain,
        GreedyBrain,
        HunterBrain,
        RandomBrain,
        StillBrain,
    )

    return {
        "lstm": LSTMBrain,
        "mlp": MLPBrain,
        "hebbian": HebbianBrain,
        "growing": GrowingBrain,
        "random": RandomBrain,
        "still": StillBrain,
        "greedy": GreedyBrain,
        "forager": ForagerBrain,
        "hunter": HunterBrain,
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
    max_e = float(config.get("MAX_ENERGY", 0.0))
    if max_e > 0.0 and max_e < threshold:
        raise ValueError(f"MAX_ENERGY ({max_e}) must be at least REPRODUCE_THRESHOLD ({threshold})")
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


def eat_share_rules(world, config: dict) -> None:
    """Shares each cell's bite among the alive agents eating on that cell, on the slow path.

    JaxLife's act gives every eating agent `EAT_RATE` x cell energy, so n eaters take n times the bite and
    food is created once n x EAT_RATE > 1. This wraps `World._act_all`: after the vmapped acts return, each
    eater's bite becomes min(EAT_RATE, 1) x cell energy / n_eaters on its cell (dead agents and agents with
    eat off do not count), and the agent-energy diff, terrain diff, and reported eat_gain are corrected to
    match. The fast arena step applies the same share. Nothing changes when a cell has at most
    1 / EAT_RATE eaters. A poison bite keeps its sign: a shared poison bite still costs FOOD_POISON_RATIO x
    the bite. Carry pickup is corrected here to the shared bite (`carry_rules` only sees the unshared one).
    """
    eat_rate = float(config["EAT_RATE"])
    eff_rate = min(eat_rate, 1.0)
    cell = float(config["CELL_SIZE"])
    size = int(config["MAP_SIZE"])
    n_agents = int(config["NUM_AGENTS"])
    act_slots = int(config.get("ACT_SLOTS", 0))
    has_cues = bool(config.get("FOOD_CUES", False))
    cue_random = bool(config.get("FOOD_CUE_RANDOM", False))
    poison_ratio = float(config.get("FOOD_POISON_RATIO", 1.0))
    allow_carry = bool(config.get("ALLOW_CARRY", False))
    carry_cap = float(config.get("CARRY_CAPACITY", 32.0))
    act_all = world._act_all

    def act_all_shared(world_state, world_state_no_params):
        diff, hidden, reproduce, actions, energy_cost, eat_gain = act_all(world_state, world_state_no_params)
        a = world_state.agent_states
        alive = a.alive
        gx = (a.pos_x // cell).astype(jnp.int32) % size
        gy = (a.pos_y // cell).astype(jnp.int32) % size
        t_energy = world_state.terrain.energy_amt[gx, gy]
        eat_val = actions.eat.astype(jnp.float32)
        eaters = alive & (eat_val != 0.0)
        same = (gx[:, None] == gx[None, :]) & (gy[:, None] == gy[None, :])
        n_eaters = jnp.maximum((same & eaters[None, :]).sum(axis=1), 1)
        orig_bite = jnp.where(alive, eat_rate * t_energy * eat_val, 0.0)
        shared_bite = jnp.where(eaters, eff_rate * t_energy * eat_val / n_eaters.astype(jnp.float32), 0.0)
        if has_cues:
            eg = world_state.terrain.energy_gain[gx, gy]
            if cue_random:
                eg_a = world_state.base_terrain.bits[2, 4]
                eg_b = world_state.base_terrain.bits[2, 5]
                cell_cue = jnp.where(eg >= 0.25, jnp.where(jnp.abs(eg - eg_a) <= jnp.abs(eg - eg_b), 1.0, -1.0), 0.0)
            else:
                cell_cue = jnp.where(eg >= 1.5, -1.0, jnp.where(eg >= 0.5, 1.0, 0.0))
            is_poison = (cell_cue * world_state.base_terrain.bits[2, 0]) < 0.0
        else:
            is_poison = jnp.zeros_like(alive)
        # Actor rows of the diff: every slot, or the ACT_SLOTS living slots JaxLife acted on.
        if not act_slots or act_slots >= n_agents:
            actors = jnp.arange(n_agents)
        else:
            actors = jnp.argsort(~alive, stable=True)[:act_slots]
        rows = jnp.arange(actors.shape[0])
        energy_corr = jnp.where(is_poison, -poison_ratio * (shared_bite - orig_bite), shared_bite - orig_bite)
        agents = diff.agent_states.replace(energy=diff.agent_states.energy.at[rows, actors].add(energy_corr[actors]))
        terrain = diff.terrain.replace(
            energy_amt=diff.terrain.energy_amt.at[rows, gx[actors], gy[actors]].add((orig_bite - shared_bite)[actors])
        )
        if allow_carry:
            n_alive = jnp.maximum((same & alive[None, :]).sum(axis=1), 1)
            share = t_energy / n_alive.astype(jnp.float32)
            avail_old = jnp.maximum(share - orig_bite, 0.0)
            avail_new = jnp.maximum(share - shared_bite, 0.0)
            is_empty = a.id[:, -2] <= 1e-3
            can_pick = alive & (actions.push > 0.3) & is_empty
            pick_old = jnp.where(can_pick & (avail_old > 0.5), jnp.minimum(avail_old, carry_cap), 0.0)
            pick_new = jnp.where(can_pick & (avail_new > 0.5), jnp.minimum(avail_new, carry_cap), 0.0)
            pick_corr = pick_new - pick_old
            type_corr = (pick_new > 0.0).astype(jnp.float32) - (pick_old > 0.0).astype(jnp.float32)
            slot_corr = jnp.stack([type_corr, pick_corr, type_corr * world_state.terrain.energy_gain[gx, gy]], axis=-1)
            agents = agents.replace(id=agents.id.at[rows, actors, -3:].add(slot_corr[actors]))
            terrain = terrain.replace(
                energy_amt=terrain.energy_amt.at[rows, gx[actors], gy[actors]].add(-pick_corr[actors])
            )
            # Simultaneous drops: carry_rules caps each drop at the start-of-step room, so several droppers on
            # one cell can overfill it (the terrain clip then discards the overflow). Reallocate against the
            # evolving room (start room + this step's shared bites and pickups on the cell), proportional to
            # each carried amount. Desired drops count only droppers who actually acted (the actor rows);
            # shared_bite/pick_new are already zero for non-actors (their actions are zero-scattered).
            old_type, old_amt, old_cue = a.id[:, -3], a.id[:, -2], a.id[:, -1]
            acted = jnp.zeros_like(alive).at[actors].set(True)
            do_drop = acted & alive & (actions.push < -0.3) & (old_amt > 1e-3)
            room_start = jnp.maximum(world_state.terrain.max_energy[gx, gy] - t_energy, 0.0)
            drop_old = jnp.where(do_drop, jnp.minimum(old_amt, room_start), 0.0)
            desired = jnp.where(do_drop, old_amt, 0.0)
            freed = (same * (shared_bite + pick_new)[None, :]).sum(axis=1)
            room_evol = jnp.maximum(room_start + freed, 0.0)
            sum_desired = (same * desired[None, :]).sum(axis=1)
            scale = jnp.where(sum_desired > 0.0, jnp.minimum(1.0, room_evol / jnp.maximum(sum_desired, 1e-9)), 0.0)
            drop_new = desired * scale
            delta = drop_new - drop_old
            type_path = jnp.where(do_drop, jnp.where(drop_old >= old_amt, 0.0, old_type), old_type)
            type_new = jnp.where(do_drop, jnp.where(drop_new >= old_amt, 0.0, old_type), old_type)
            cue_path = jnp.where(do_drop & (drop_old >= old_amt), 0.0, old_cue)
            cue_new = jnp.where(do_drop & (drop_new >= old_amt), 0.0, old_cue)
            drop_slot_corr = jnp.stack([type_new - type_path, -delta, cue_new - cue_path], axis=-1)
            agents = agents.replace(id=agents.id.at[rows, actors, -3:].add(drop_slot_corr[actors]))
            t_cue = world_state.terrain.energy_gain[gx, gy]
            dcue_old = jnp.where(do_drop & (drop_old > 0.0) & (t_energy <= 0.5), old_cue - t_cue, 0.0)
            dcue_new = jnp.where(do_drop & (drop_new > 0.0) & (t_energy <= 0.5), old_cue - t_cue, 0.0)
            terrain = terrain.replace(
                energy_amt=terrain.energy_amt.at[rows, gx[actors], gy[actors]].add(delta[actors]),
                energy_gain=terrain.energy_gain.at[rows, gx[actors], gy[actors]].add((dcue_new - dcue_old)[actors]),
            )
        diff = diff.replace(agent_states=agents, terrain=terrain)
        eat_gain = jnp.where(alive, jnp.where(is_poison, 0.0, shared_bite), 0.0)
        return diff, hidden, reproduce, actions, energy_cost, eat_gain

    world._act_all = act_all_shared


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
    import dataclasses

    from evolutionary_neural_networks.brains.reference import TERRAIN_FIELDS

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

    collect_obs = agent.collect_obs
    n_bots = int(config.get("NUM_BOTS", 0))
    n_view_bots = int(config.get("AGENT_NUM_VIEW_BOTS", 0))

    def collect_with_ranges(own_state, own_idx, world_state):
        obs, infos = collect_obs(own_state, own_idx, world_state)
        is_scout = own_idx == 0
        vis_px = jnp.where(is_scout, vis_px_scout, vis_px_base) if r_scout > 0 else vis_px_base
        grid = obs.grid
        if r_scout > 0:
            m_base = grid_mask_base if grid_mask_base is not None else jnp.ones((side, 1, side), jnp.float32)
            g_mask = jnp.where(is_scout, grid_mask_scout, m_base)
            grid = (grid.reshape(side, TERRAIN_FIELDS, side) * g_mask).reshape(-1)
        elif grid_mask_base is not None:
            grid = (grid.reshape(side, TERRAIN_FIELDS, side) * grid_mask_base).reshape(-1)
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
        bots = obs.bots
        if n_bots > 0 and n_view_bots > 0:
            from world.structs import BotState  # JaxLife

            b_dx = (world_state.bot_states.pos_x - own_state.pos_x + half) % world_size - half
            b_dy = (world_state.bot_states.pos_y - own_state.pos_y + half) % world_size - half
            b_dist = jnp.hypot(b_dx, b_dy)
            b_active = world_state.bot_states.energy > 1e-3
            b_sort = b_dist + jnp.where(b_active, 0.0, 1e6 * world_size)
            b_idxs = jnp.argsort(b_sort)[:n_view_bots]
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
                jnp.full((n_bots, 2), 1e4, jnp.float32),
            )
            infos = {**infos, "bot_idxs": b_idxs, "bot_diffs": eff_diffs}
        self_obs = obs.self
        if asym_cue:
            pol = world_state.base_terrain.bits[2, 0]
            self_obs = self_obs.at[-2].set(jnp.where(is_scout, pol, 0.0)).at[-1].set(jnp.where(is_scout, 1.0, 0.0))
        return dataclasses.replace(obs, **{"self": self_obs, "grid": grid, "agents": agents, "bots": bots}), infos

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

    def _pick_safe_pos(rng, prey_x, prey_y, prey_alive):
        # Sample 16 candidate positions per predator; pick the first >= min_spawn_px from all prey (else farthest).
        k_x, k_y, k_ang = jax.random.split(rng, 3)
        cand_x = jax.random.uniform(k_x, (n_pred, 16), minval=0.0, maxval=world_size)
        cand_y = jax.random.uniform(k_y, (n_pred, 16), minval=0.0, maxval=world_size)
        dx = (cand_x[:, :, None] - prey_x[None, None, :] + half) % world_size - half
        dy = (cand_y[:, :, None] - prey_y[None, None, :] + half) % world_size - half
        d = jnp.hypot(dx, dy) + jnp.where(prey_alive[None, None, :], 0.0, 1e6 * world_size)
        min_d = d.min(axis=-1)
        ok = min_d >= min_spawn_px
        best = jnp.where(ok.any(axis=-1), jnp.argmax(ok, axis=-1), jnp.argmax(min_d, axis=-1))
        rows = jnp.arange(n_pred)
        ang = jax.random.uniform(k_ang, (n_pred,), minval=0.0, maxval=2.0 * jnp.pi)
        return cand_x[rows, best], cand_y[rows, best], jnp.cos(ang), jnp.sin(ang)

    init_orig = world.initialize

    def init_with_predators(key):
        ws = init_orig(key)
        rng, k_spawn = jax.random.split(ws.rng)
        a = ws.agent_states
        prey_mask = jnp.arange(a.alive.shape[0]) < init_prey_slots
        px, py, hx, hy = _pick_safe_pos(k_spawn, a.pos_x, a.pos_y, prey_mask)
        mem = jnp.zeros_like(ws.bot_states.memory)
        mem = mem.at[:, 0].set(0.0).at[:, 2].set(hx).at[:, 3].set(hy)
        bots = ws.bot_states.replace(
            alive=jnp.ones((n_pred,), dtype=bool),
            energy=jnp.full((n_pred,), init_e, jnp.float32),
            pos_x=px,
            pos_y=py,
            memory=mem,
        )
        return ws.replace(bot_states=bots, rng=rng)

    def bot_update_predators(world_state, metrics):
        rng, k_turn, k_resp = jax.random.split(world_state.rng, 3)
        b = world_state.bot_states
        a = world_state.agent_states
        # Store respawn countdown normalized in [0, 1] so JaxLife's _clip_state(memory, -1, 1) preserves it.
        timer = b.memory[:, 0]
        step_dec = 1.0 / max(respawn_steps, 1.0)
        was_active = timer <= 1e-6
        killed = was_active & (b.energy <= 1e-3)
        new_timer = jnp.where(killed, 1.0, jnp.maximum(timer - step_dec, 0.0))
        respawn_now = (timer > 1e-6) & (new_timer <= 1e-6)
        active_now = was_active & (~killed)

        # Nearest living prey for every predator.
        dx_a = (a.pos_x[None, :] - b.pos_x[:, None] + half) % world_size - half
        dy_a = (a.pos_y[None, :] - b.pos_y[:, None] + half) % world_size - half
        dist_a = jnp.hypot(dx_a, dy_a) + jnp.where(a.alive[None, :], 0.0, 1e6 * world_size)
        j_min = jnp.argmin(dist_a, axis=-1)
        rows = jnp.arange(n_pred)
        d_min = dist_a[rows, j_min]
        tx = dx_a[rows, j_min]
        ty = dy_a[rows, j_min]
        t_norm = jnp.maximum(d_min, 1e-5)
        ux, uy = tx / t_norm, ty / t_norm

        any_prey = a.alive.any()
        retreating = any_prey & (b.energy < retreat_e)
        chasing = any_prey & (~retreating) & (d_min <= sight_px)

        # Patrol heading with gentle random drift when no prey is in sight.
        hx, hy = b.memory[:, 2], b.memory[:, 3]
        dtheta = 0.25 * jax.random.normal(k_turn, (n_pred,))
        c_t, s_t = jnp.cos(dtheta), jnp.sin(dtheta)
        nhx = hx * c_t - hy * s_t
        nhy = hx * s_t + hy * c_t
        h_norm = jnp.maximum(jnp.hypot(nhx, nhy), 1e-5)
        nhx, nhy = nhx / h_norm, nhy / h_norm

        if behavior == "flee":
            fleeing = any_prey & (d_min <= sight_px)
            # An agent exactly on the prey gives no direction (ux = uy = 0): run along the patrol heading then.
            away = d_min > 1e-3
            vx = jnp.where(fleeing, jnp.where(away, -ux, nhx) * speed, nhx * 0.5 * speed)
            vy = jnp.where(fleeing, jnp.where(away, -uy, nhy) * speed, nhy * 0.5 * speed)
        elif behavior == "static":
            vx = jnp.zeros_like(nhx)
            vy = jnp.zeros_like(nhy)
        else:
            vx = jnp.where(retreating, -ux * speed, jnp.where(chasing, ux * speed, nhx * 0.5 * speed))
            vy = jnp.where(retreating, -uy * speed, jnp.where(chasing, uy * speed, nhy * 0.5 * speed))
        next_x = (b.pos_x + jnp.where(active_now, vx, 0.0)) % world_size
        next_y = (b.pos_y + jnp.where(active_now, vy, 0.0)) % world_size

        # Respawn killed predators after cooldown at a safe position.
        rx, ry, rhx, rhy = _pick_safe_pos(k_resp, a.pos_x, a.pos_y, a.alive)
        pos_x = jnp.where(respawn_now, rx, next_x)
        pos_y = jnp.where(respawn_now, ry, next_y)
        out_hx = jnp.where(respawn_now, rhx, nhx)
        out_hy = jnp.where(respawn_now, rhy, nhy)
        regened = jnp.minimum(init_e, b.energy + regen)
        energy = jnp.where(respawn_now, init_e, jnp.where(active_now, regened, 0.0))
        mem = b.memory.at[:, 0].set(new_timer).at[:, 2].set(out_hx).at[:, 3].set(out_hy)
        bots_new = b.replace(alive=active_now | respawn_now, energy=energy, pos_x=pos_x, pos_y=pos_y, memory=mem)

        # Apply physical bite damage from active, non-retreating predators within attack range.
        bites = active_now & chasing & (d_min <= attack_px) & (behavior == "hunt")
        dmg_per_agent = jnp.zeros_like(a.energy).at[j_min].add(jnp.where(bites, damage, 0.0))
        a_energy = jnp.maximum(a.energy - dmg_per_agent, 0.0)
        a_alive = a.alive & (a_energy > 0.0)
        agents_new = a.replace(energy=a_energy, alive=a_alive)

        if carcass_food > 0.0:
            # Physical carcass drop on predator death: 5-cell plus pattern (25% center, 18.75% each cardinal).
            bx = jnp.floor(b.pos_x / cell).astype(jnp.int32) % map_size
            by = jnp.floor(b.pos_y / cell).astype(jnp.int32) % map_size
            amt = jnp.where(killed, carcass_food, 0.0)
            t_e = world_state.terrain.energy_amt.at[bx, by].add(0.25 * amt)
            for ox, oy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                t_e = t_e.at[(bx + ox) % map_size, (by + oy) % map_size].add(0.1875 * amt)
            terrain_new = world_state.terrain.replace(energy_amt=jnp.minimum(t_e, max_cell))
        else:
            terrain_new = world_state.terrain

        metrics["pred_active"] = (active_now | respawn_now).sum()
        metrics["pred_kills"] = killed.sum()
        metrics["pred_damage"] = dmg_per_agent.sum()
        return world_state.replace(agent_states=agents_new, bot_states=bots_new, terrain=terrain_new, rng=rng)

    world.initialize = init_with_predators
    world.bot_update = bot_update_predators


def fast_food_arena_step(world, config: dict, growing_type_idx: int | None):
    """Lightweight `step(ws_no_params, active_genomes)` for NO_BIRTHS food arenas.

    Eliminates JaxLife's per-agent full-world diff allocations (24 full MAP_SIZE x MAP_SIZE terrain/base/noise
    arrays + NUM_AGENTS diffs summed per step) and keeps read-only `active_genomes` out of the `lax.scan` carry.
    Preserves exact physics for food, cues, motor flips, water, sensory ranges, size costs, messages, and predators.
    """
    from world.structs import Action  # JaxLife

    from evolutionary_neural_networks.brains.growing import growing_n_outputs, hormone_weight_count, synapse_count

    k = int(config["ACT_SLOTS"])
    cell = float(config["CELL_SIZE"])
    size = int(config["MAP_SIZE"])
    world_size = float(size) * cell
    half = 0.5 * world_size
    move_speed = float(config["MOVE_SPEED"])
    move_cost = float(config["MOVE_COST"])
    eat_rate = float(config["EAT_RATE"])
    eff_eat_rate = min(eat_rate, 1.0)  # shared bite is capped at the cell energy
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

    def brain_pass(own_state, genome, own_idx, ws):
        obs, infos = world.agent.collect_obs(own_state, own_idx, ws)
        action, hidden_new = world.agent.network.apply(genome, own_state.hidden_state_params, obs)
        return action, hidden_new, infos["agent_idxs"], infos["agent_diffs"], infos["bot_idxs"], infos["bot_diffs"]

    def one_agent(
        own_state, genome, own_idx, action, hidden_new, a_idxs, agent_diffs, b_idxs, bot_diffs, ws, eat_share
    ):
        alive = own_state.alive
        gx = (own_state.pos_x // cell).astype(jnp.int32)
        gy = (own_state.pos_y // cell).astype(jnp.int32)
        t_energy = ws.terrain.energy_amt[gx, gy]
        t_move = ws.terrain.move_cost[gx, gy]
        t_msg = ws.terrain.message_cost[gx, gy]

        dx = move_speed * action.x_move
        dy = move_speed * action.y_move
        if has_flip:
            sx = ws.base_terrain.bits[2, 1]
            sy = ws.base_terrain.bits[2, 2]
            dx = dx * jnp.where(sx == 0.0, 1.0, sx)
            dy = dy * jnp.where(sy == 0.0, 1.0, sy)
        if has_water:
            x0, y0 = own_state.pos_x, own_state.pos_y
            free = _is_water(ws.terrain, x0, y0, config)
            whole = ~_is_water(ws.terrain, x0 + dx, y0 + dy, config)
            only_x = ~_is_water(ws.terrain, x0 + dx, y0, config)
            only_y = ~_is_water(ws.terrain, x0, y0 + dy, config)
            keep_x = free | whole | only_x
            keep_y = free | whole | (~only_x & only_y)
            dx = dx * keep_x
            dy = dy * keep_y

        raw_eat = jnp.where(alive, eff_eat_rate * t_energy * action.eat * eat_share, 0.0)
        if allow_carry:
            t_cue = ws.terrain.energy_gain[gx % size, gy % size]
            all_gx = (ws.agent_states.pos_x // cell).astype(jnp.int32) % size
            all_gy = (ws.agent_states.pos_y // cell).astype(jnp.int32) % size
            n_cell = jnp.maximum(((all_gx == (gx % size)) & (all_gy == (gy % size)) & ws.agent_states.alive).sum(), 1)
            avail = jnp.maximum(t_energy / n_cell.astype(jnp.float32) - raw_eat, 0.0)
            old_type, old_amt, old_cue = own_state.id[-3], own_state.id[-2], own_state.id[-1]
            is_empty = old_amt <= 1e-3
            has_item = ~is_empty
            do_pick = alive & (action.push > carry_thresh) & is_empty & (avail > 0.5)
            pick_amt = jnp.where(do_pick, jnp.minimum(avail, carry_cap), 0.0)
            do_drop = alive & (action.push < -carry_thresh) & has_item
            room = jnp.maximum(ws.terrain.max_energy[gx, gy] - t_energy, 0.0)
            drop_amt = jnp.where(do_drop, jnp.minimum(old_amt, room), 0.0)
            fully_dropped = do_drop & (drop_amt >= old_amt)
            new_slot = jnp.array(
                [
                    jnp.where(do_pick, 1.0, jnp.where(fully_dropped, 0.0, old_type)),
                    jnp.where(do_pick, pick_amt, jnp.where(do_drop, old_amt - drop_amt, old_amt)),
                    jnp.where(do_pick, t_cue, jnp.where(fully_dropped, 0.0, old_cue)),
                ],
                jnp.float32,
            )
            carry_t_de = drop_amt - pick_amt
            carry_t_dcue = jnp.where(do_drop & (drop_amt > 0.0) & (t_energy <= 0.5), old_cue - t_cue, 0.0)
            carry_m_cost = jnp.where(
                alive & has_item,
                carry_move_cost * (jnp.abs(action.x_move) + jnp.abs(action.y_move)),
                0.0,
            )
        else:
            new_slot = None
            carry_t_de = jnp.asarray(0.0, jnp.float32)
            carry_t_dcue = None
            carry_m_cost = jnp.asarray(0.0, jnp.float32)
        if has_cues:
            eg = ws.terrain.energy_gain[gx % size, gy % size]
            if cue_random:
                eg_a = ws.base_terrain.bits[2, 4]
                eg_b = ws.base_terrain.bits[2, 5]
                is_a = jnp.abs(eg - eg_a) <= jnp.abs(eg - eg_b)
                cell_cue = jnp.where(eg >= 0.25, jnp.where(is_a, 1.0, -1.0), 0.0)
            else:
                cell_cue = jnp.where(eg >= 1.5, -1.0, jnp.where(eg >= 0.5, 1.0, 0.0))
            is_poison = (cell_cue * ws.base_terrain.bits[2, 0]) < 0.0
            eat_e_delta = jnp.where(is_poison, -poison_ratio * raw_eat, raw_eat)
            real_eat = jnp.where(is_poison, 0.0, raw_eat)
        else:
            eat_e_delta = raw_eat
            real_eat = raw_eat

        size_cost = jnp.asarray(0.0, jnp.float32)
        if has_size_cost:
            is_grow = (genome["type"] == growing_type_idx) & alive
            c = hidden_new["growing"]
            h_max = c["node_mask"].shape[0] - grow_n_out
            raw_sc = cost_syn * synapse_count(c) + cost_neu * c["node_mask"][:h_max].sum()
            if cost_hrm > 0.0 and n_hrm > 0:
                raw_sc = raw_sc + cost_hrm * hormone_weight_count(genome["params"]["growing"], c["node_mask"])
            size_cost = jnp.where(is_grow, raw_sc, 0.0)

        e_cost = (
            move_cost * t_move * (jnp.abs(action.x_move) + jnp.abs(action.y_move))
            + msg_cost * t_msg * action.message_other
            + hit_cost * action.hit
            + own_state.age / age_cost
            + life_cost
            + size_cost
            + carry_m_cost
        )
        self_de = jnp.where(alive, -e_cost + eat_e_delta, 0.0)

        if has_social:
            raw_om = (-ws.agent_states.other_message[a_idxs] + action.other_message) * action.message_other
            if r_hear > 0.0:
                adx = (ws.agent_states.pos_x[a_idxs] - own_state.pos_x + half) % world_size - half
                ady = (ws.agent_states.pos_y[a_idxs] - own_state.pos_y + half) % world_size - half
                adist = jnp.hypot(adx, ady)
                in_h = ws.agent_states.alive[a_idxs] & (adist <= hear_px)
                atten = jnp.where(in_h, jnp.clip(1.0 - adist / hear_px, 0.0, 1.0), 0.0)
                raw_om = raw_om * atten[:, None]
            other_msg_delta = jnp.where(alive, raw_om, 0.0)
            self_msg_delta = jnp.where(alive, action.self_message, 0.0)
        else:
            other_msg_delta = None
            self_msg_delta = None

        if hit_strength != 0.0:
            hit_v = action.hit
            norms_ag = jnp.linalg.norm(agent_diffs[a_idxs], axis=-1, keepdims=True) + 0.1
            hit_ag = jnp.where(alive, hit_v * hit_strength * jnp.exp(-norms_ag * hit_decay), 0.0)[:, 0]
            self_de = self_de + hit_ag.sum() * hit_steal
            if has_bots:
                norms_b = jnp.linalg.norm(bot_diffs[b_idxs], axis=-1, keepdims=True) + 0.1
                hit_b = jnp.where(alive, hit_v * hit_strength * jnp.exp(-norms_b * hit_decay), 0.0)[:, 0]
                self_de = self_de + hit_b.sum() * hit_steal
            else:
                b_idxs, hit_b = None, None
        else:
            hit_ag, b_idxs, hit_b = None, None, None

        return (
            gx,
            gy,
            jnp.where(alive, dx, 0.0),
            jnp.where(alive, dy, 0.0),
            jnp.where(alive, age_speed, 0.0),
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

    def step_fast(ws, active_genomes):
        a = ws.agent_states
        alive_start = a.alive
        states_k = jax.tree.map(lambda x: x[:k], a)
        act_k, hidden_k, a_idxs_k, agent_diffs_k, b_idxs_k, bot_diffs_k = jax.vmap(brain_pass, in_axes=(0, 0, 0, None))(
            states_k, active_genomes, idxs_k, ws
        )
        # Share each cell's bite among its alive eaters; dead agents and eat-off agents do not count.
        eat_vals_k = act_k.eat.astype(jnp.float32)
        eaters_k = states_k.alive & (eat_vals_k != 0.0)
        gx_all = (states_k.pos_x // cell).astype(jnp.int32) % size
        gy_all = (states_k.pos_y // cell).astype(jnp.int32) % size
        same_cell = (gx_all[:, None] == gx_all[None, :]) & (gy_all[:, None] == gy_all[None, :])
        n_eaters = jnp.maximum((same_cell & eaters_k[None, :]).sum(axis=1), 1)
        eat_share_k = jnp.where(eaters_k, 1.0 / n_eaters.astype(jnp.float32), 0.0)
        (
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
        ) = jax.vmap(one_agent, in_axes=(0, 0, 0, 0, 0, 0, 0, 0, 0, None, 0))(
            states_k,
            active_genomes,
            idxs_k,
            act_k,
            hidden_k,
            a_idxs_k,
            agent_diffs_k,
            b_idxs_k,
            bot_diffs_k,
            ws,
            eat_share_k,
        )

        if allow_carry:
            # Simultaneous drops: one_agent caps each drop at the start-of-step room, so several droppers on
            # one cell can overfill it (the scatter clip below would discard the overflow). Reallocate against
            # the evolving room (start room + this step's shared bites and pickups on the cell), proportional
            # to each carried amount, before scattering. pick_old is recovered from carry_t_de = drop - pick.
            old_amt_k = states_k.id[:, -2]
            old_cue_k = states_k.id[:, -1]
            do_drop_k = states_k.alive & (act_k.push < -0.3) & (old_amt_k > 1e-3)
            t_energy_k = ws.terrain.energy_amt[gx_k, gy_k]
            room_start_k = jnp.maximum(ws.terrain.max_energy[gx_k, gy_k] - t_energy_k, 0.0)
            drop_old_k = jnp.where(do_drop_k, jnp.minimum(old_amt_k, room_start_k), 0.0)
            pick_old_k = drop_old_k - carry_t_de_k
            desired_k = jnp.where(do_drop_k, old_amt_k, 0.0)
            freed_k = (same_cell * (raw_eat_k + pick_old_k)[None, :]).sum(axis=1)
            room_evol_k = jnp.maximum(room_start_k + freed_k, 0.0)
            sum_desired_k = (same_cell * desired_k[None, :]).sum(axis=1)
            scale_k = jnp.where(
                sum_desired_k > 0.0, jnp.minimum(1.0, room_evol_k / jnp.maximum(sum_desired_k, 1e-9)), 0.0
            )
            drop_new_k = desired_k * scale_k
            delta_k = drop_new_k - drop_old_k
            carry_t_de_k = carry_t_de_k + delta_k
            fully_new_k = do_drop_k & (drop_new_k >= old_amt_k)
            new_slot_k = new_slot_k.at[:, 0].set(
                jnp.where(do_drop_k, jnp.where(fully_new_k, 0.0, states_k.id[:, -3]), new_slot_k[:, 0])
            )
            new_slot_k = new_slot_k.at[:, 1].add(-delta_k)
            new_slot_k = new_slot_k.at[:, 2].set(
                jnp.where(do_drop_k, jnp.where(fully_new_k, 0.0, old_cue_k), new_slot_k[:, 2])
            )
            t_cue_k = ws.terrain.energy_gain[gx_k % size, gy_k % size]
            dcue_old_k = jnp.where(do_drop_k & (drop_old_k > 0.0) & (t_energy_k <= 0.5), old_cue_k - t_cue_k, 0.0)
            dcue_new_k = jnp.where(do_drop_k & (drop_new_k > 0.0) & (t_energy_k <= 0.5), old_cue_k - t_cue_k, 0.0)
            carry_t_dcue_k = carry_t_dcue_k + (dcue_new_k - dcue_old_k)

        # Scatter only the k scalar food bites (and optional carry pickup/drop) onto terrain.
        t_e = jnp.clip(ws.terrain.energy_amt.at[gx_k, gy_k].add(-raw_eat_k + carry_t_de_k), 0.0, ws.terrain.max_energy)
        if allow_carry:
            t_eg = jnp.clip(ws.terrain.energy_gain.at[gx_k % size, gy_k % size].add(carry_t_dcue_k), 0.0, 2.0)
            terrain_new = ws.terrain.replace(energy_amt=t_e, energy_gain=t_eg)
        else:
            terrain_new = ws.terrain.replace(energy_amt=t_e)

        # Update active agent slots 0..k-1 directly in place.
        energy = a.energy.at[:k].add(de_k)
        if hit_ag_k is not None:
            energy = energy.at[a_idxs_k.reshape(-1)].add(-hit_ag_k.reshape(-1))
        alive = jnp.logical_and(a.alive, energy > 0.0)
        energy = jnp.clip(energy, min=0.0)
        if max_energy > 0.0:
            energy = jnp.minimum(energy, max_energy)
        pos_x = a.pos_x.at[:k].add(dx_k) % world_size
        pos_y = a.pos_y.at[:k].add(dy_k) % world_size
        age = a.age.at[:k].add(dage_k)
        last_action = a.last_action.at[:k].set(last_act_k)
        agent_id = a.id.at[:k, -3:].set(new_slot_k) if allow_carry else a.id
        hidden_all = jax.tree.map(lambda full, part: full.at[:k].set(part), a.hidden_state_params, hidden_k)
        if has_social:
            self_msg = jnp.tanh(a.self_message.at[:k].add(sm_delta_k))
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

        bots = ws.bot_states
        if hit_b_k is not None:
            b_e = jnp.clip(bots.energy.at[b_idxs_k.reshape(-1)].add(-hit_b_k.reshape(-1)), min=0.0)
            bots = bots.replace(energy=b_e)
        # Advance rng identically to World.agent_update (vendor/jaxlife/src/world/world.py:269).
        rng, _ = jax.random.split(ws.rng)
        ws = ws.replace(agent_states=a_new, bot_states=bots, terrain=terrain_new, rng=rng)

        metrics = {}
        for _ in range(bot_ratio):
            ws = world.bot_update(ws, metrics)
        ws = world.terrain_update(ws, metrics)
        if death_penalty > 0.0:
            al_end = ws.agent_states.alive
            n_died = (alive_start & (~al_end)).sum().astype(jnp.float32)
            pen = death_penalty * n_died
            e_pen = jnp.where(al_end, jnp.maximum(ws.agent_states.energy - pen, 0.0), ws.agent_states.energy)
            al_pen = al_end & (e_pen > 0.0)
            ws = ws.replace(agent_states=ws.agent_states.replace(energy=e_pen, alive=al_pen))
        ws = ws.replace(t=ws.t + 1)
        return ws, real_eat_k

    return step_fast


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


def carry_rules(world, config: dict) -> None:
    """Adds 1 per-agent storage slot in `agent_states.id[-3:]` = (item_type, item_amt, item_cue).

    `action.push > 0.3` picks up food from the current cell into an empty slot (up to `CARRY_CAPACITY`);
    `action.push < -0.3` drops the carried item onto the current cell, preserving its cue colour, capped at
    the room left in the cell (the remainder stays carried).
    Newborns and initial agents start empty-handed (`id[-3:] == 0`).
    """
    carry_cap = float(config.get("CARRY_CAPACITY", 32.0))
    carry_move_cost = float(config.get("CARRY_MOVE_COST", 0.1))
    eat_rate = float(config["EAT_RATE"])
    cell = float(config["CELL_SIZE"])
    size = int(config["MAP_SIZE"])
    carry_thresh = 0.3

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
        alive = own_state.alive
        gx = (own_state.pos_x // cell).astype(jnp.int32) % size
        gy = (own_state.pos_y // cell).astype(jnp.int32) % size
        t_energy = world_state.terrain.energy_amt[gx, gy]
        t_cue = world_state.terrain.energy_gain[gx, gy]
        raw_eat = jnp.where(alive, eat_rate * t_energy * action.eat, 0.0)  # unshared; eat_share_rules fixes pickup
        all_gx = (world_state.agent_states.pos_x // cell).astype(jnp.int32) % size
        all_gy = (world_state.agent_states.pos_y // cell).astype(jnp.int32) % size
        n_cell = jnp.maximum(((all_gx == gx) & (all_gy == gy) & world_state.agent_states.alive).sum(), 1)
        avail = jnp.maximum(t_energy / n_cell.astype(jnp.float32) - raw_eat, 0.0)
        old_type, old_amt, old_cue = own_state.id[-3], own_state.id[-2], own_state.id[-1]
        is_empty = old_amt <= 1e-3
        has_item = ~is_empty
        do_pick = alive & (action.push > carry_thresh) & is_empty & (avail > 0.5)
        pick_amt = jnp.where(do_pick, jnp.minimum(avail, carry_cap), 0.0)
        do_drop = alive & (action.push < -carry_thresh) & has_item
        room = jnp.maximum(world_state.terrain.max_energy[gx, gy] - t_energy, 0.0)
        drop_amt = jnp.where(do_drop, jnp.minimum(old_amt, room), 0.0)
        fully_dropped = do_drop & (drop_amt >= old_amt)
        new_type = jnp.where(do_pick, 1.0, jnp.where(fully_dropped, 0.0, old_type))
        new_amt = jnp.where(do_pick, pick_amt, jnp.where(do_drop, old_amt - drop_amt, old_amt))
        new_cue = jnp.where(do_pick, t_cue, jnp.where(fully_dropped, 0.0, old_cue))
        slot_delta = jnp.array([new_type - old_type, new_amt - old_amt, new_cue - old_cue], jnp.float32)
        c_move = jnp.where(
            alive & has_item,
            carry_move_cost * (jnp.abs(action.x_move) + jnp.abs(action.y_move)),
            0.0,
        )
        ag = diff.agent_states
        tr = diff.terrain
        ag = ag.replace(
            id=ag.id.at[own_idx, -3:].add(slot_delta),
            energy=ag.energy.at[own_idx].add(-c_move),
        )
        tr = tr.replace(
            energy_amt=tr.energy_amt.at[gx, gy].add(drop_amt - pick_amt),
            energy_gain=tr.energy_gain.at[gx, gy].add(
                jnp.where(do_drop & (drop_amt > 0.0) & (t_energy <= 0.5), old_cue - t_cue, 0.0)
            ),
        )
        diff = diff.replace(agent_states=ag, terrain=tr)
        return diff, hidden, reproduce, action, energy_cost + c_move, eat_gain

    world.agent.act = act_with_carry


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
    has_predators = int(config.get("PREDATORS", 0)) > 0
    if food:
        world.terrain.terrain = RandomFood(config)
        eat_share_rules(world, config)
        if config.get("FOOD_CUES"):
            cue_poison_rules(world.agent, config)
        if config.get("MOTOR_FLIP"):
            motor_flip_rules(world.agent, config)
        if config.get("WATER_BODIES", 0) > 0:
            water_blocks_movement(world.agent, config)
            start_on_land(world, config)
        if int(config.get("START_NEAR_FOOD", 0)) > 0:
            start_near_food(world, config)
        if float(config.get("SPAWN_MIN_SEP", 0.0)) > 0.0 or float(config.get("SPAWN_MAX_SEP", 0.0)) > 0.0:
            spawn_separation_rules(world, config)
        if (
            config.get("GROW_SOCIAL")
            or int(config.get("VISION_RANGE", 0)) > 0
            or int(config.get("SCOUT_VISION_RANGE", 0)) > 0
            or bool(config.get("ASYM_CUE_POLARITY", False))
            or float(config.get("HEAR_RANGE", 0.0)) > 0.0
            or has_predators
        ):
            sensory_range_rules(world.agent, config)
        if has_predators:
            predator_bot_rules(world, config)
        no_agent_hits_rules(world.agent, config)
        if float(config.get("MAX_ENERGY", 0.0)) > 0.0:
            max_energy_rules(world, config)
        if float(config.get("DEATH_PENALTY", 0.0)) > 0.0:
            death_penalty_rules(world, config)
        shares = shares or {"lstm": 1.0}  # the food-only action mask lives in MixedBrain
    if shares:
        factories = brain_factories()
        brains = {name: factories[name](config) for name in shares}
        if has_predators:
            for b in brains.values():
                _clamp_nonneg_hit(b, float(config.get("HIT_MAX", 0.0)))
        if allowed_actions is None and food:
            allowed_actions = food_world_actions(config, allow_reproduce=True)
        world.agent.network = MixedBrain(brains, shares, allowed_actions)
        keep_type_on_mutation(world.agent)
        if "growing" in shares:
            growing_mutation_rules(world.agent, config)
            if (
                config.get("GROW_COST_SYNAPSE", 0.0) > 0.0
                or config.get("GROW_COST_NEURON", 0.0) > 0.0
                or config.get("GROW_COST_HORMONE", 0.0) > 0.0
            ):
                growing_size_cost_rules(world.agent, config, tuple(brains).index("growing"))
    if food and bool(config.get("ALLOW_CARRY", False)):
        carry_rules(world, config)
    return world
