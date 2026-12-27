"""Build Stage 2 worlds where the safe food changes at each world's shift step (ADR 0013)."""

from __future__ import annotations

import numpy as np
import torch

from evolutionary_neural_networks.scenarios.environments.ecosystem import material_id
from evolutionary_neural_networks.scenarios.stage_common import init_population_from_genome
from evolutionary_neural_networks.scenarios.world import WorldConfig, step_world
from evolutionary_neural_networks.scenarios.world.rollout import rollout_actions
from evolutionary_neural_networks.sim_adapter.cells import Cells, Config
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry
from evolutionary_neural_networks.sim_adapter.generation import generate_world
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
    world = generate_world(grid, chem, seed, preset="stage2", agents=n_agents, per_cue=per_cue)
    return world.cells, world.spawn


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
