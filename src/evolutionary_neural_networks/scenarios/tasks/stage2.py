"""Build Stage 2 worlds where the safe food changes at each world's shift step (ADR 0013)."""

from __future__ import annotations

import numpy as np
import torch

from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.world import WorldConfig, step_world
from evolutionary_neural_networks.matter.world.rollout import rollout_actions
from evolutionary_neural_networks.scenarios.environments.ecosystem import material_id
from evolutionary_neural_networks.scenarios.stage_common import init_population_from_genome
from evolutionary_neural_networks.tensors import updated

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
    base = chem.replace(max_age=updated(chem.max_age, fruit, 0))

    def safe_cue(safe, toxic):
        energy, toxicity = base.energy.clone(), base.toxicity.clone()
        energy[safe], energy[toxic] = 60.0, 0.0
        toxicity[safe], toxicity[toxic] = 0.0, 25.0
        return base.replace(energy=energy, toxicity=toxicity)

    return safe_cue(fruit, seed), safe_cue(seed, fruit)


def select_rule(pair: tuple[Chemistry, Chemistry], swapped: torch.Tensor) -> Chemistry:
    """Keep the catalog shared except for each world's hidden energy and toxicity tables."""
    a, b = pair
    return a.replace(
        energy=torch.where(swapped[..., None], b.energy, a.energy),
        toxicity=torch.where(swapped[..., None], b.toxicity, a.toxicity),
    )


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
    material = base.material.clone()
    material[1:-1, 1:3, 1:-1] = material_id(chem, "soil")
    fruit = material_id(chem, "fruit")
    seed_id = material_id(chem, "seed")
    if per_cue:
        x, z = torch.tensor(order[: 2 * per_cue], device=material.device).T
        material[x[:per_cue], 3, z[:per_cue]] = fruit
        material[x[per_cue:], 3, z[per_cue:]] = seed_id
    cells = base.replace(material=material, temp=chem.start_temp[material.long()].bfloat16())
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
    """Accumulate food before and after the change and survival for each (world, agent)."""

    def run(states, genomes, init_polarities, shift_steps):
        pre = torch.zeros_like(states.bodies.energy, dtype=torch.float32)
        post, alive_steps = torch.zeros_like(pre), torch.zeros_like(pre)
        for offset in range(steps):
            after = shift_steps <= offset
            active = select_rule((chem_a, chem_b), (init_polarities != 0) ^ after)
            states, metrics = step_world(
                states, genomes, active, brain, cfg, rate_tick=offset * cfg.physics_ticks, policy=rollout_actions
            )
            food = metrics["food_eaten"]
            pre += torch.where(after[..., None], 0.0, food)
            post += torch.where(after[..., None], food, 0.0)
            alive_steps += metrics["alive"]
        return pre, post, alive_steps

    return run
