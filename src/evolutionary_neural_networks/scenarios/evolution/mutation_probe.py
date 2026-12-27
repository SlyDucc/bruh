"""Record the observations that the mutation effect limit compares parent and child on."""

import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.genome_io import tile_genome
from evolutionary_neural_networks.brains.io import BrainObs
from evolutionary_neural_networks.scenarios.environments import build_environment_cells, safe_spawn_cells, spread_spawns
from evolutionary_neural_networks.scenarios.scripted import ReactiveForager
from evolutionary_neural_networks.scenarios.world import WorldConfig, init_world, resolve_step
from evolutionary_neural_networks.scenarios.world.brain_io import brain_actions
from evolutionary_neural_networks.scenarios.world.step import observe_world
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.tensors import tree_stack

PROBE_SEED = 61_000  # apart from the training, validation and holdout world seeds
PROBE_AGENTS = 4
PROBE_STEPS = 32
PULSE_EVERY = 8
PULSE = 20.0  # energy change of the added meals, alternately gained and lost


def record_probe(chem, body, grid=(32, 16, 32)) -> BrainObs:
    """Return what `PROBE_AGENTS` scripted foragers sense in one ecosystem world, as `(agents, steps, ...)` leaves.

    Meals are rare in a short recording. Every eighth step carries a gain or a loss, so that the effect of a
    mutation on learning counts too.
    """
    config = WorldConfig(grid=Config(*grid), body=body, max_agents=PROBE_AGENTS, physics_ticks=1)
    cells = build_environment_cells("ecosystem", config.grid, chem, PROBE_SEED)
    spawn = spread_spawns(safe_spawn_cells(cells, chem, PROBE_AGENTS), PROBE_AGENTS)
    forager = ReactiveForager(vision_rays=body.vision_rays)
    state = init_world(config, chem, forager, rng.key(PROBE_SEED), spawn_pos=spawn, cells=cells)
    params = tile_genome(forager.default_params(), PROBE_AGENTS)
    seen = [observe_world(state, chem, config)]
    for _ in range(1, PROBE_STEPS):
        logits, carry = brain_actions(forager, body, params, state.brain_carry, seen[-1], state.bodies.alive)
        state, _, _ = resolve_step(state, logits, carry, chem, config, snapshot=False)
        seen.append(observe_world(state, chem, config))

    probe = tree_stack(seen, dim=1)
    pulses = torch.zeros_like(probe.reward_delta)
    pulses[:, PULSE_EVERY - 1 :: 2 * PULSE_EVERY] = PULSE
    pulses[:, 2 * PULSE_EVERY - 1 :: 2 * PULSE_EVERY] = -PULSE
    return probe.replace(reward_delta=pulses)
