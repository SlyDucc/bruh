"""Test memory across fresh food choices with matched, opposite reward histories."""

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.world import advance_world, step_world
from evolutionary_neural_networks.scenarios.tasks.stage2 import stage2_chems


def schedule(seed, trials):
    """Leave at least one follow-up trial after each first exposure."""
    rng = np.random.default_rng([seed, 723])
    changes = int(rng.integers(min(4, trials // 2)))
    lengths = 2 + rng.multinomial(trials - 2 * (changes + 1), np.full(changes + 1, 1 / (changes + 1)))
    polarity = np.repeat((np.arange(changes + 1) + rng.integers(2)) % 2, lengths)
    first = rng.integers(32, 224, 3)
    second = (first + rng.integers(80, 176, 3)) % 256
    return polarity.astype(bool), np.array([first, second], np.uint8)


def chemistry(chem, colors):
    """Keep both cues available and remove seed germination as a clue."""
    ids = jnp.array([chem.names.index(n) for n in ("fruit", "seed")])
    return stage2_chems(
        chem.replace(
            color=chem.color.at[ids].set(colors),
            max_age=chem.max_age.at[ids].set(0),
            emit_chance=chem.emit_chance.at[ids].set(0),
        )
    )


def trial_start(initial, state, trial):
    """Restore the physical state while retaining the brain and clock."""
    key = jax.random.fold_in(initial.key, trial)
    return initial.replace(
        brain_carry=state.brain_carry,
        last_reward_delta=state.last_reward_delta,
        step=state.step,
        tick=state.tick,
        key=key,
    )


def transition(initial, state, genomes, brain, cfg, pair, rules, layouts, steps, *, advance=step_world):
    """Use the same trial boundaries and chemistry in training and replay."""
    t = state.step
    index = t * len(rules) // steps
    previous = (t - 1) * len(rules) // steps

    def reset(s):
        fresh = trial_start(initial, s, index)
        cells = fresh.cells.replace(material=fresh.cells.material.at[:, 3, :].set(layouts[index]))
        return fresh.replace(cells=cells)

    state = jax.lax.cond((t > 0) & (index != previous), reset, lambda s: s, state)
    a, b = pair
    active = a.replace(
        energy=jnp.where(rules[index], b.energy, a.energy), toxicity=jnp.where(rules[index], b.toxicity, a.toxicity)
    )
    return advance(state, genomes, active, brain, cfg, rate_tick=state.tick)


def layouts_for(cells, spawn, seed, trials):
    """Reassign balanced food sites on the flat floor without blocking a spawn."""
    row = np.asarray(cells.material)[:, 3, :]
    free = np.zeros(row.shape, bool)
    free[1:-1, 1:-1] = True
    free[spawn[:, 0], spawn[:, 2]] = False
    layouts = np.repeat(row[None], trials, axis=0)
    rng = np.random.default_rng([seed, 724])
    for layout in layouts[1:]:
        layout[free] = rng.permutation(row[free])
    return layouts


def choice_step(state, genomes, chem, brain, cfg, rate_tick):
    """Read toxicity at interaction time before starvation, healing or a fatal health clamp."""
    nxt, food, _, resolved = advance_world(state, genomes, chem, brain, cfg, rate_tick=rate_tick)
    poisoned = resolved[1].health < state.bodies.health
    # Exclude floating-point residue from adding movement costs back to the energy change.
    return nxt, jnp.where(poisoned, -1, jnp.where(food > 0.01, 1, 0))


def make_rollout(chem, brain, cfg, steps):
    """Return each trial's first choice, before later consumption can reward eating in bulk."""

    def one(initial, genomes, rules, colors, layouts):
        pair = chemistry(chem, colors)

        def step(carry, t):
            state, choices = carry
            nxt, first = transition(
                initial, state, genomes, brain, cfg, pair, rules, layouts, steps, advance=choice_step
            )
            index = t * len(rules) // steps
            choices = choices.at[index].set(jnp.where(choices[index] == 0, first, choices[index]))
            return (nxt, choices), None

        empty = jnp.zeros((len(rules), cfg.max_agents), jnp.int32)
        (_, choices), _ = jax.lax.scan(step, (initial, empty), jnp.arange(steps))
        return (choices,)

    return jax.jit(jax.vmap(one))
