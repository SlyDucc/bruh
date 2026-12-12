"""Builds a JaxLife World with this project's map and brains swapped in."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from evolutionary_neural_networks.brains.actions import food_world_actions
from evolutionary_neural_networks.brains.mixed import MixedBrain, keep_type_on_mutation
from evolutionary_neural_networks.world.fast_step import fast_food_arena_step as fast_food_arena_step
from evolutionary_neural_networks.world.predator_rules import predator_bot_rules as predator_bot_rules
from evolutionary_neural_networks.world.rules_arena import carry_rules as carry_rules
from evolutionary_neural_networks.world.rules_arena import sensory_range_rules as sensory_range_rules
from evolutionary_neural_networks.world.rules_world import _clamp_nonneg_hit as _clamp_nonneg_hit
from evolutionary_neural_networks.world.rules_world import _is_water as _is_water
from evolutionary_neural_networks.world.rules_world import cue_poison_rules as cue_poison_rules
from evolutionary_neural_networks.world.rules_world import death_penalty_rules as death_penalty_rules
from evolutionary_neural_networks.world.rules_world import growing_mutation_rules as growing_mutation_rules
from evolutionary_neural_networks.world.rules_world import growing_size_cost_rules as growing_size_cost_rules
from evolutionary_neural_networks.world.rules_world import max_energy_rules as max_energy_rules
from evolutionary_neural_networks.world.rules_world import motor_flip_rules as motor_flip_rules
from evolutionary_neural_networks.world.rules_world import no_agent_hits_rules as no_agent_hits_rules
from evolutionary_neural_networks.world.rules_world import spawn_separation_rules as spawn_separation_rules
from evolutionary_neural_networks.world.rules_world import start_near_food as start_near_food
from evolutionary_neural_networks.world.rules_world import start_on_land as start_on_land
from evolutionary_neural_networks.world.rules_world import water_blocks_movement as water_blocks_movement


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


def _needs_sensory(config, has_predators) -> bool:
    return (
        config.get("GROW_SOCIAL")
        or int(config.get("VISION_RANGE", 0)) > 0
        or int(config.get("SCOUT_VISION_RANGE", 0)) > 0
        or bool(config.get("ASYM_CUE_POLARITY", False))
        or float(config.get("HEAR_RANGE", 0.0)) > 0.0
        or has_predators
    )


def _build_food_rules(world, config, has_predators) -> None:
    from evolutionary_neural_networks.world.food import RandomFood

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
    if float(config.get("SPAWN_MIN_SEP", 0.0)) > 0.0 or float(config.get("SPAWN_MAX_SEP", 0.0)) > 0.0:
        spawn_separation_rules(world, config)
    if _needs_sensory(config, has_predators):
        sensory_range_rules(world.agent, config)
    if has_predators:
        predator_bot_rules(world, config)
    no_agent_hits_rules(world.agent, config)
    if float(config.get("MAX_ENERGY", 0.0)) > 0.0:
        max_energy_rules(world, config)
    if float(config.get("DEATH_PENALTY", 0.0)) > 0.0:
        death_penalty_rules(world, config)


def _apply_shares(world, config, shares, food, allowed_actions, has_predators) -> None:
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


def build_world(
    config: dict, *, food: bool, shares: dict[str, float] | None = None, allowed_actions: tuple[str, ...] | None = None
):
    """A JaxLife World. With `food`, the RandomFood map and food-only actions; with `shares`, a MixedBrain.

    `allowed_actions` replaces the action mask (default: FOOD_ONLY_ACTIONS in the food world, none otherwise).
    """
    from world.world import World  # JaxLife

    world = World(config)
    random_agents_only_when_used(world.agent, config)
    if config.get("RESEED") == "evolved" and config["MIN_AGENTS"] > 0:
        forget_older_dead_after_reseed(world)
    if "REPRODUCE_THRESHOLD" in config:  # the food world; older snapshots keep JaxLife's rules
        reproduction_rules(world.agent, config)
    has_predators = int(config.get("PREDATORS", 0)) > 0
    if food:
        _build_food_rules(world, config, has_predators)
        shares = shares or {"lstm": 1.0}  # the food-only action mask lives in MixedBrain
    if shares:
        _apply_shares(world, config, shares, food, allowed_actions, has_predators)
    if food and bool(config.get("ALLOW_CARRY", False)):
        carry_rules(world, config)
    return world
