"""Follow one living agent through changing food colors without resetting its world or brain."""

import math
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.agents import is_passable
from evolutionary_neural_networks.matter.step import pass_rates_for_ticks, rate_cycle_period
from evolutionary_neural_networks.matter.world import WorldState, advance_world
from evolutionary_neural_networks.matter.world.rollout import MAX_STATIC_SUPER_STEPS
from evolutionary_neural_networks.scenarios.tasks.stage2 import stage2_chems


class RestingState(WorldState):
    """A world state that also counts the steps each agent still has to rest, with shape `(A,)`."""

    rest: jax.Array


def schedule(seed, periods, steps):
    """Draw distinct colors and an independent safe cue for each variable-length interval."""
    rng = np.random.default_rng([seed, 723])
    minimum = max(2, steps // (2 * periods))
    lengths = minimum + rng.multinomial(steps - minimum * periods, np.full(periods, 1 / periods))
    starts = np.cumsum(lengths) - lengths
    rules = rng.integers(2, size=periods).astype(bool)
    first = rng.integers(32, 224, (periods, 3))
    second = (first + rng.integers(80, 176, (periods, 3))) % 256
    return starts.astype(np.int32), rules, np.stack([first, second], axis=1).astype(np.uint8)


def cue_ids(chem):
    return jnp.array([chem.names.index(n) for n in ("fruit", "seed")])


def chemistry(chem):
    """Give the two cues matching physical and sensory properties except for color."""
    fruit, seed = cue_ids(chem)
    fields = ("state", "density", "mass", "hardness", "carryable", "odor", "transparency", "dig_steps", "dig_cost")
    shared = {k: getattr(chem, k).at[seed].set(getattr(chem, k)[fruit]) for k in fields}
    ids = cue_ids(chem)
    return stage2_chems(
        chem.replace(**shared, max_age=chem.max_age.at[ids].set(0), emit_chance=chem.emit_chance.at[ids].set(0))
    )


def active_chemistry(pair, plan, step):
    starts, rules, colors = plan
    index = jnp.sum(starts <= step) - 1
    a, b = pair
    return a.replace(
        color=a.color.at[cue_ids(a)].set(colors[index]),
        energy=jnp.where(rules[index], b.energy, a.energy),
        toxicity=jnp.where(rules[index], b.toxicity, a.toxicity),
    )


def meals_only(pair, cfg):
    """Return the chemistry pair and config of a world that agents can change only by eating.

    A carried cue or a hole in the floor could otherwise keep the answer for the agent.
    """
    fixed = replace(cfg.body, dig_strength=-1.0, push_strength=-1.0)
    return tuple(c.replace(carryable=jnp.zeros_like(c.carryable)) for c in pair), replace(cfg, body=fixed)


def start_awake(state):
    """Return `state` as a `RestingState` in which no agent rests."""
    return RestingState(**vars(state), rest=jnp.zeros_like(state.last_reward_delta, jnp.int32))


def move_eaters(state, chem, ate):
    """Put each agent that ate on a random free floor cell with a random facing.

    The place and the facing of the meal could otherwise show which color it had.
    """
    row = state.cells.material[:, 3, :]
    pos = state.bodies.pos
    inside = jnp.zeros_like(row, dtype=bool).at[1:-1, 1:-1].set(True)
    free = (inside & is_passable(row, chem)).at[pos[:, 0], pos[:, 2]].set(False)
    place_key, facing_key = jax.random.split(jax.random.fold_in(state.key, 725))
    draw = jnp.where(free, jax.random.uniform(place_key, row.shape), -1.0)
    score, cell = jax.lax.top_k(draw.ravel(), ate.shape[0])  # Distinct cells, so no two agents meet.
    x, z = jnp.unravel_index(cell, row.shape)
    place = jnp.stack([x, jnp.full_like(x, 3), z], axis=1).astype(pos.dtype)
    facing = jax.random.randint(facing_key, ate.shape, 0, 4, state.bodies.facing.dtype)
    return state.bodies.replace(
        pos=jnp.where((ate & (score >= 0))[:, None], place, pos), facing=jnp.where(ate, facing, state.bodies.facing)
    )


def replenish(sites, state, chem):
    """Refill depleted food sites gradually without placing a solid in an agent."""
    row = state.cells.material[:, 3, :]
    pos = state.bodies.pos
    occupied = jnp.zeros_like(row, dtype=bool).at[pos[:, 0], pos[:, 2]].max(pos[:, 1] == 3)
    draw = jax.random.uniform(jax.random.fold_in(state.key, 724), row.shape)
    refill = sites & ~occupied & (row == chem.names.index("air")) & (draw < 1 / 32)
    fruit, seed = cue_ids(chem)
    row = jnp.where(refill, jnp.where(draw < 1 / 64, fruit, seed), row)
    return state.cells.replace(material=state.cells.material.at[:, 3, :].set(row.astype(state.cells.material.dtype)))


def food_sites(cells, chem):
    fruit, seed = cue_ids(chem)
    row = cells.material[:, 3, :]
    return (row == fruit) | (row == seed)


def transition(sites, state, genomes, brain, cfg, pair, plan, rate_tick=None, static_rate_mod=None, meal_rest=0):
    """Give a distinct reward for every meal, and leave no other trace of it in the body.

    Health and energy stay constant. The agent senses both, so they would show for many steps whether the last
    meals were poison, and a fixed reflex could pick the safe color without any memory. This also prevents death.

    With `meal_rest`, `state` is a `RestingState` and an agent that eats moves to a random place. For the next
    `meal_rest` steps it senses, but it cannot act. The reward shows only in the first of these steps, so only the
    brain can carry the reward, and the color it belongs to, to the next choice.

    A batched rollout must pass a `rate_tick` that all worlds share. The default is the tick of the world,
    and `vmap` over it makes every pass run on every tick.
    """
    chem = active_chemistry(pair, plan, state.step)
    rate_tick = state.tick if rate_tick is None else rate_tick
    nxt, _, acted = advance_world(
        state,
        genomes,
        chem,
        brain,
        cfg,
        rate_tick=rate_tick,
        static_rate_mod=static_rate_mod,
        can_act=state.rest == 0 if meal_rest else None,
    )
    food = acted.food_eaten
    poisoned = acted.health < state.bodies.health
    # Movement cost cancellation leaves small rounding errors even with no meal.
    choice = jnp.where(poisoned, -1, jnp.where(food > 0.01, 1, 0))
    held = state.bodies
    bodies = nxt.bodies.replace(health=held.health, energy=held.energy, alive=held.alive)
    reward = jnp.where(poisoned, acted.health - state.bodies.health, jnp.where(choice > 0, food, 0.0))
    nxt = nxt.replace(bodies=bodies, last_reward_delta=reward)
    if meal_rest:
        ate = choice != 0
        rest = jnp.where(ate, meal_rest, jnp.maximum(state.rest - 1, 0))
        nxt = RestingState(**vars(nxt.replace(bodies=move_eaters(nxt, chem, ate))), rest=rest)
    return nxt.replace(cells=replenish(sites, nxt, chem)), choice


def schedule_residues(cfg, backend=None) -> tuple[int | None, ...]:
    """Return the static schedule residue of each step in one repeat of the pass rates.

    `(None,)` keeps the schedule traced. CPU branches are cheap, so one traced step compiles faster there.
    """
    backend = jax.default_backend() if backend is None else backend
    if not cfg.use_pass_rates or cfg.physics_ticks < 1 or backend == "cpu":
        return (None,)
    period = rate_cycle_period(pass_rates_for_ticks(cfg.physics_ticks))
    steps = period // math.gcd(period, cfg.physics_ticks)
    if steps > MAX_STATIC_SUPER_STEPS:
        return (None,)
    return tuple(i * cfg.physics_ticks % period for i in range(steps))


def make_world_run(chem, brain, cfg, steps, residues=None, meal_rest=0):
    """Return a function that runs one world from tick 0 and gives its final state and every meal.

    The scan counter drives the pass rates. Batched worlds share it, so a pass that is not due does not run.
    """
    pair = chemistry(chem)
    if meal_rest:
        pair, cfg = meals_only(pair, cfg)
    residues = schedule_residues(cfg) if residues is None else residues

    def one(initial, genomes, starts, rules, colors):
        sites = food_sites(initial.cells, chem)
        if meal_rest:
            initial = start_awake(initial)

        def block(state, first, residues):
            choices = []
            for i, residue in enumerate(residues):
                tick = (first + i) * cfg.physics_ticks
                state, choice = transition(
                    sites, state, genomes, brain, cfg, pair, (starts, rules, colors), tick, residue, meal_rest
                )
                # Without this barrier the compiler can fuse two steps and change how values round.
                state = jax.lax.optimization_barrier(state)
                choices.append(choice)
            return state, jnp.stack(choices)

        tail = steps % len(residues)
        whole = steps - tail
        final, choices = jax.lax.scan(
            lambda state, first: block(state, first, residues), initial, jnp.arange(0, whole, len(residues))
        )
        choices = choices.reshape(whole, *choices.shape[2:])
        if tail:
            final, last = block(final, whole, residues[:tail])
            choices = jnp.concatenate([choices, last])
        return final, choices

    return one


def make_rollout(chem, brain, cfg, steps, residues=None, meal_rest=0):
    """Record every meal of a batch of worlds in a single unbroken scan."""
    run = make_world_run(chem, brain, cfg, steps, residues, meal_rest)

    def one(*inputs):
        final, choices = run(*inputs)
        return choices, final.bodies.alive

    return jax.jit(jax.vmap(one))
