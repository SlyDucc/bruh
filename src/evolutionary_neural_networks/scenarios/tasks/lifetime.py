"""Follow one living agent through changing food colors without resetting its world or brain."""

import math

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.step import pass_rates_for_ticks, rate_cycle_period
from evolutionary_neural_networks.matter.world import advance_world
from evolutionary_neural_networks.matter.world.rollout import MAX_STATIC_SUPER_STEPS
from evolutionary_neural_networks.scenarios.tasks.stage2 import stage2_chems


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


def transition(sites, state, genomes, brain, cfg, pair, plan, rate_tick=None, static_rate_mod=None):
    """Give a distinct reward for every meal, and leave no other trace of it in the body.

    Health and energy stay constant. The agent senses both, so they would show for many steps whether the last
    meals were poison, and a fixed reflex could pick the safe color without any memory. This also prevents death.

    A batched rollout must pass a `rate_tick` that all worlds share. The default is the tick of the world,
    and `vmap` over it makes every pass run on every tick.
    """
    chem = active_chemistry(pair, plan, state.step)
    rate_tick = state.tick if rate_tick is None else rate_tick
    nxt, _, acted = advance_world(
        state, genomes, chem, brain, cfg, rate_tick=rate_tick, static_rate_mod=static_rate_mod
    )
    food = acted.food_eaten
    poisoned = acted.health < state.bodies.health
    # Movement cost cancellation leaves small rounding errors even with no meal.
    choice = jnp.where(poisoned, -1, jnp.where(food > 0.01, 1, 0))
    held = state.bodies
    bodies = nxt.bodies.replace(health=held.health, energy=held.energy, alive=held.alive)
    reward = jnp.where(poisoned, acted.health - state.bodies.health, jnp.where(choice > 0, food, 0.0))
    nxt = nxt.replace(bodies=bodies, last_reward_delta=reward, cells=replenish(sites, nxt, chem))
    return nxt, choice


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


def make_world_run(chem, brain, cfg, steps, residues=None):
    """Return a function that runs one world from tick 0 and gives its final state and every meal.

    The scan counter drives the pass rates. Batched worlds share it, so a pass that is not due does not run.
    """
    pair = chemistry(chem)
    residues = schedule_residues(cfg) if residues is None else residues

    def one(initial, genomes, starts, rules, colors):
        sites = food_sites(initial.cells, chem)

        def block(state, first, residues):
            choices = []
            for i, residue in enumerate(residues):
                tick = (first + i) * cfg.physics_ticks
                state, choice = transition(
                    sites, state, genomes, brain, cfg, pair, (starts, rules, colors), tick, residue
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


def make_rollout(chem, brain, cfg, steps, residues=None):
    """Record every meal of a batch of worlds in a single unbroken scan."""
    run = make_world_run(chem, brain, cfg, steps, residues)

    def one(*inputs):
        final, choices = run(*inputs)
        return choices, final.bodies.alive

    return jax.jit(jax.vmap(one))
