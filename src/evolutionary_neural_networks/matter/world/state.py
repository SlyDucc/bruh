"""World config, world state, and the constructors that place bodies (ADR 0012, layer 6)."""

from dataclasses import dataclass, field
from typing import Any

import flax.struct
import jax
import jax.numpy as jnp
import numpy as np
from matter_physics.cells import Cells, Config, initial_cells
from matter_physics.chemistry import Chemistry

from ..agents import Bodies, BodyConfig, compute_grounded, is_passable, signal_width
from ..flow import enable_flow


@dataclass(frozen=True)
class WorldConfig:
    """Frozen world constants: grid, body constants, step counts, and the physics engine.

    `rust_physics` runs the world (senses, actions, physics and body effects) in the Rust CPU library, which has no use
    for `move_capacity`. The brains run in JAX.
    """

    grid: Config
    body: BodyConfig = field(default_factory=BodyConfig)
    max_agents: int = 4
    physics_ticks: int = 4
    use_pass_rates: bool = True
    persist_world: bool = False
    move_capacity: int | None = None
    fluid_flow: bool = False
    cuda_passes: tuple[str, ...] = ()
    rust_physics: bool = False

    def __post_init__(self):
        if self.rust_physics and self.cuda_passes:
            raise ValueError("rust_physics runs every pass on the CPU, so it takes no cuda_passes")


class WorldState(flax.struct.PyTreeNode):
    """Full state of one world. `brain_carry` holds one carry per agent."""

    cells: Cells
    bodies: Bodies
    brain_carry: Any
    last_reward_delta: jax.Array
    tick: jax.Array
    step: jax.Array
    key: jax.Array


def _default_positions(cells: Cells, chem: Chemistry, count: int) -> np.ndarray:
    """Return `count` evenly spaced passable cells on the interior floor row."""
    passable = np.asarray(is_passable(cells.material, chem))
    shape = cells.material.shape
    floor_y = 1
    spots = [(x, floor_y, z) for x in range(1, shape[0] - 1) for z in range(1, shape[2] - 1) if passable[x, floor_y, z]]
    assert len(spots) >= count, f"floor row holds {len(spots)} passable cells, need {count}"
    if count == 1:
        picks = [len(spots) // 2]
    else:
        picks = np.rint(np.linspace(0, len(spots) - 1, count)).astype(int)
    return np.asarray([spots[i] for i in picks], dtype=np.int32)


def _initial_bodies(cells: Cells, chem: Chemistry, cfg: WorldConfig, spawn_pos) -> Bodies:
    """Build bodies at `spawn_pos`, or evenly spaced on the floor row."""
    count = int(cfg.max_agents)
    if spawn_pos is None:
        pos = _default_positions(cells, chem, count)
    else:
        pos = jnp.asarray(spawn_pos, dtype=jnp.int32)
        assert pos.shape == (count, 3), f"spawn_pos shape {pos.shape} is not ({count}, 3)"
    bodies = Bodies(
        pos=jnp.asarray(pos, jnp.int32),
        facing=jnp.zeros((count,), jnp.int32),
        energy=jnp.full((count,), cfg.body.initial_energy, jnp.float32),
        health=jnp.full((count,), cfg.body.max_health, jnp.float32),
        oxygen=jnp.ones((count,), jnp.float32),
        body_temp=jnp.full((count,), cfg.body.initial_temp, jnp.float32),
        grounded=jnp.zeros((count,), jnp.bool_),
        inv_mat=jnp.zeros((count, cfg.body.inventory_size), jnp.uint8),
        inv_temp=jnp.zeros((count, cfg.body.inventory_size), jnp.bfloat16),
        inv_age=jnp.zeros((count, cfg.body.inventory_size), jnp.uint8),
        inv_burn=jnp.zeros((count, cfg.body.inventory_size), jnp.uint8),
        inv_moisture=jnp.zeros((count, cfg.body.inventory_size), jnp.uint8),
        inv_has=jnp.zeros((count, cfg.body.inventory_size), jnp.bool_),
        alive=jnp.ones((count,), jnp.bool_),
        signal=jnp.zeros((count, signal_width(cfg.body)), jnp.float32),
    )
    return bodies.replace(grounded=compute_grounded(bodies, cells, chem))


def init_world(
    config: WorldConfig, chem: Chemistry, brain, key: jax.Array, spawn_pos=None, cells: Cells | None = None
) -> WorldState:
    """Use the supplied grid and spawn points or place bodies on passable floor cells."""
    grid_cells = cells if cells is not None else initial_cells(config.grid, chem)
    if config.fluid_flow:
        grid_cells = enable_flow(grid_cells, chem)
    bodies = _initial_bodies(grid_cells, chem, config, spawn_pos)
    count = int(config.max_agents)
    carry_key, state_key = jax.random.split(key, 2)
    carry_keys = jax.random.split(carry_key, count)
    brain_carry = jax.vmap(lambda k: brain.initialize_carry(k, None))(carry_keys)
    return WorldState(
        cells=grid_cells,
        bodies=bodies,
        brain_carry=brain_carry,
        last_reward_delta=jnp.zeros((count,), jnp.float32),
        tick=jnp.zeros((), jnp.int32),
        step=jnp.zeros((), jnp.int32),
        key=state_key,
    )


def reset_bodies(
    state: WorldState,
    config: WorldConfig,
    chem: Chemistry,
    brain,
    key: jax.Array,
    spawn_pos=None,
) -> WorldState:
    """Return the same cells and tick with fresh bodies and brain carries.

    Placed matter and the tick counter persist across lives; body
    energy, health, inventory, position, and carry reset. With
    `spawn_pos` given the result is pure under `jax.jit`.
    """
    bodies = _initial_bodies(state.cells, chem, config, spawn_pos)
    count = int(config.max_agents)
    carry_key, state_key = jax.random.split(key, 2)
    carry_keys = jax.random.split(carry_key, count)
    brain_carry = jax.vmap(lambda k: brain.initialize_carry(k, None))(carry_keys)
    return WorldState(
        cells=state.cells,
        bodies=bodies,
        brain_carry=brain_carry,
        last_reward_delta=jnp.zeros((count,), jnp.float32),
        tick=state.tick,
        step=jnp.zeros((), jnp.int32),
        key=state_key,
    )
