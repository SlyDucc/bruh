"""Stage 2 forage-under-change builders and rollout (ADR 0013, Stage 2).

Material names live only in this module. Two cues (`fruit` red and
`seed` golden) carry swapped energy and toxicity tables in
`chem_a`/`chem_b`; which table applies flips at a per-seed traced
`shift_step`, so one compiled rollout covers every polarity and
shift schedule. Agents therefore cannot know the post-shift valence
at birth, and no third food type exists on the dry floor.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.world import WorldConfig, step_world
from evolutionary_neural_networks.scenarios.ecosystem import material_id
from evolutionary_neural_networks.scenarios.genome_io import tile_genome

__all__ = [
    "build_stage2_cells",
    "draw_shift_schedule",
    "init_population_from_genome",
    "make_stage2_rollout",
    "stage2_chems",
]


def stage2_chems(chem: Chemistry) -> tuple[Chemistry, Chemistry]:
    """Return the two valence chemistries with swapped cue values.

    `fruit` max age is zeroed in both, so fruit cannot rot before
    the mid-life shift. In `chem_a` fruit feeds (+60 energy, no
    toxicity) and seed poisons; in `chem_b` the reverse holds.
    """
    fruit = material_id(chem, "fruit")
    seed = material_id(chem, "seed")
    base = chem.replace(max_age=chem.max_age.at[fruit].set(0))
    chem_a = base.replace(
        energy=chem.energy.at[fruit].set(60.0).at[seed].set(0.0),
        toxicity=chem.toxicity.at[fruit].set(0.0).at[seed].set(25.0),
    )
    chem_b = base.replace(
        energy=chem.energy.at[fruit].set(0.0).at[seed].set(60.0),
        toxicity=chem.toxicity.at[fruit].set(25.0).at[seed].set(0.0),
    )
    return chem_a, chem_b


def build_stage2_cells(
    grid: Config, chem: Chemistry, seed: int, n_agents: int, per_cue: int | None = None
) -> tuple[Cells, np.ndarray]:
    """Build a flat two-row soil floor with balanced cue cells on top.

    Returns `(cells, spawn_pos)` with `n_agents` evenly spaced empty
    spawn cells on the standing row `y = 3`. The default cue count
    is one per ten interior columns, clipped to 4..36 per cue.
    """
    if n_agents < 1:
        raise ValueError(f"n_agents must be 1 or more, not {n_agents}")
    interior_cols = (grid.size_x - 2) * (grid.size_z - 2)
    if per_cue is None:
        per_cue = int(np.clip(interior_cols // 10, 4, 36))
    per_cue = int(per_cue)
    if per_cue < 0:
        raise ValueError(f"per_cue must be 0 or more, not {per_cue}")
    if n_agents == 1:
        spawn_xs = [grid.size_x // 2]
    else:
        spawn_xs = np.rint(np.linspace(1, grid.size_x - 2, n_agents)).astype(int).tolist()
    spawn_z = grid.size_z // 2
    spawns = [(int(x), spawn_z) for x in spawn_xs]
    if len(set(spawns)) != n_agents:
        raise ValueError(f"only {len(set(spawns))} distinct spawn cells for {n_agents} agents on this grid")
    spawn_set = set(spawns)
    cols = [(x, z) for x in range(1, grid.size_x - 1) for z in range(1, grid.size_z - 1) if (x, z) not in spawn_set]
    if 2 * per_cue > len(cols):
        raise ValueError(f"per_cue {per_cue} needs {2 * per_cue} floor columns, only {len(cols)} free")
    rng = np.random.default_rng(int(seed))
    order = [cols[int(i)] for i in rng.permutation(len(cols))]
    base = initial_cells(grid, chem)
    material = np.array(base.material)
    material[1:-1, 1:3, 1:-1] = material_id(chem, "soil")
    fruit = material_id(chem, "fruit")
    seed_id = material_id(chem, "seed")
    for x, z in order[:per_cue]:
        material[x, 3, z] = fruit
    for x, z in order[per_cue : 2 * per_cue]:
        material[x, 3, z] = seed_id
    temp = chem.start_temp[jnp.asarray(material, jnp.uint8)].astype(jnp.bfloat16)
    cells = base.replace(material=jnp.asarray(material, jnp.uint8), temp=temp)
    spawn_pos = np.asarray([[x, 3, z] for x, z in spawns], dtype=np.int32)
    return cells, spawn_pos


def draw_shift_schedule(seed: int, steps: int, polarity: int | None = None) -> tuple[int, int]:
    """Return `(init_polarity, shift_step)` deterministically from `seed`.

    The polarity is drawn balanced 50/50 unless `polarity` pins it
    (held-out eval passes 0/1 by index). The shift step is uniform
    in `[int(0.35 * steps), int(0.65 * steps)]`.
    """
    steps = int(steps)
    if steps < 1:
        raise ValueError(f"steps must be 1 or more, not {steps}")
    rng = np.random.default_rng(int(seed))
    if polarity is None:
        init_polarity = int(rng.integers(0, 2))
    else:
        init_polarity = int(polarity)
        if init_polarity not in (0, 1):
            raise ValueError(f"polarity must be 0 or 1, not {polarity}")
    lo, hi = int(0.35 * steps), int(0.65 * steps)
    shift_step = int(rng.integers(lo, hi + 1))
    return init_polarity, shift_step


def make_stage2_rollout(chem_a: Chemistry, chem_b: Chemistry, brain, cfg: WorldConfig, steps: int):
    """Return one jitted rollout flipping valence at each world's shift step.

    The returned function takes batched `(states, genomes,
    init_polarities, shift_steps)` with a leading worlds axis and
    returns `(pre_food, post_food, alive_steps)`, each of shape
    `(worlds, agents)`. Before its shift step a world uses
    `chem_a` when its polarity is 0 else `chem_b`; at and after the
    shift step it uses the opposite chemistry. Polarity and shift
    are traced arrays, so XLA compiles once for all schedules.
    """
    steps = int(steps)

    def one_world(state, genomes, init_polarity, shift_step):
        def scan_body(carry, offset):
            cur_state, pre, post, alive_steps = carry
            use_a = (init_polarity == 0) ^ (offset >= shift_step)
            active = chem_a.replace(
                energy=jnp.where(use_a, chem_a.energy, chem_b.energy),
                toxicity=jnp.where(use_a, chem_a.toxicity, chem_b.toxicity),
            )
            next_state, metrics = step_world(cur_state, genomes, active, brain, cfg)
            is_pre = offset < shift_step
            food = metrics["food_eaten"]
            pre = pre + jnp.where(is_pre, food, jnp.float32(0.0))
            post = post + jnp.where(is_pre, jnp.float32(0.0), food)
            alive_steps = alive_steps + metrics["alive"].astype(jnp.float32)
            return (next_state, pre, post, alive_steps), None

        count = int(state.bodies.pos.shape[0])
        zero = jnp.zeros((count,), jnp.float32)
        init_carry = (state, zero, zero, zero)
        (_final, pre, post, alive_steps), _ = jax.lax.scan(
            scan_body, init_carry, jnp.arange(steps, dtype=jnp.int32), unroll=1
        )
        return pre, post, alive_steps

    @jax.jit
    def run(states, genomes, init_polarities, shift_steps):
        return jax.vmap(one_world, in_axes=(0, 0, 0, 0))(states, genomes, init_polarities, shift_steps)

    return run


def init_population_from_genome(genome: dict, pop: int, key: jax.Array, mutate_fn, mut_std: float) -> dict:
    """Build a population whose slot 0 is `genome` exactly, the rest mutated."""
    pop = int(pop)
    if pop < 1:
        raise ValueError(f"pop must be 1 or more, not {pop}")
    if pop == 1:
        return tile_genome(genome, 1)
    kids = jax.vmap(lambda k: mutate_fn(k, genome, float(mut_std)))(jax.random.split(key, pop - 1))
    return jax.tree.map(lambda g, k: jnp.concatenate([jnp.asarray(g)[None, ...], k], axis=0), genome, kids)
