"""Record the observations that the mutation effect limit compares parent and child on."""

import jax
import jax.numpy as jnp
from matter_physics.cells import Config

from evolutionary_neural_networks.brains.io import BrainObs
from evolutionary_neural_networks.matter.agents.senses import sense_all
from evolutionary_neural_networks.matter.scripted import ReactiveForager
from evolutionary_neural_networks.matter.world import WorldConfig, init_world, step_world
from evolutionary_neural_networks.matter.world.brain_io import observations
from evolutionary_neural_networks.scenarios.environments import build_environment_cells, safe_spawn_cells, spread_spawns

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
    state = init_world(config, chem, forager, jax.random.PRNGKey(PROBE_SEED), spawn_pos=spawn, cells=cells)
    params = jax.tree.map(lambda x: jnp.broadcast_to(x, (PROBE_AGENTS, *x.shape)), forager.default_params())

    @jax.jit
    def record(state):
        def step(state, _):
            seen = sense_all(state.cells, state.bodies, chem, body)
            return step_world(state, params, chem, forager, config)[0], seen

        return jax.lax.scan(step, state, length=PROBE_STEPS)[1]

    spatial, scalar, aim = jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), record(state))
    index = jnp.arange(PROBE_STEPS)
    sign = jnp.where((index // PULSE_EVERY) % 2 == 0, PULSE, -PULSE)
    pulses = jnp.where(index % PULSE_EVERY == PULSE_EVERY - 1, sign, 0.0)
    shape = (PROBE_AGENTS, PROBE_STEPS)
    return observations((spatial, scalar, aim), jnp.broadcast_to(pulses, shape))
