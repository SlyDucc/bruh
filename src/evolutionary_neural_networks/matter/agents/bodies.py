"""Rigid bodies that live in the material world (ADR 0012, slice 7).

Bodies are not material cells. They stand on non-passable cells, and they wade in liquid cells and in gas cells.
Passability comes from the compiled state table alone.

`resolve_burial` runs after the physics passes, because a pass can drop matter onto a body cell.
`apply_body_effects` returns the learning signal `reward_delta`: the net energy change after the expected step
costs are added back, plus a weighted health change. An uneventful walking step has a zero signal.
"""

from dataclasses import dataclass

import flax.struct
import jax
import jax.numpy as jnp

from sim.cells import Cells
from sim.chemistry import Chemistry
from sim.schema.base import GAS, LIQUID


@dataclass(frozen=True)
class BodyConfig:
    """Frozen body constants for one material world."""

    inventory_size: int = 1
    allow_place: bool = True
    initial_energy: float = 100.0
    max_energy: float = 150.0
    max_health: float = 100.0
    initial_temp: float = 20.0
    life_cost: float = 0.25
    move_cost: float = 0.35
    turn_cost: float = 0.05
    eat_cost: float = 0.1
    action_cost: float = 0.5
    signal_cost: float = 0.1
    dig_strength: float = 60.0
    eat_max_hardness: float = 15.0
    push_strength: float = 30.0
    signal_amp: float = 2.0
    passive_move_sound: float = 0.3
    passive_dig_sound: float = 0.6
    temp_comfort_lo: float = 5.0
    temp_comfort_hi: float = 45.0
    temp_harm_rate: float = 0.2
    fire_damage: float = 8.0
    crush_damage: float = 15.0
    starve_damage: float = 4.0
    oxygen_use: float = 1 / 32
    oxygen_recovery: float = 1 / 8
    drown_damage: float = 5.0
    heal_rate: float = 0.5
    health_m_weight: float = 1.0
    signal_channels: int = 0
    allow_signal: bool = True
    allow_hear: bool = True
    hearing_radius: float = 12.0
    parallel_actions: bool = False
    vision_rays: bool = False
    vision_range: int = 24


class Bodies(flax.struct.PyTreeNode):
    """Fixed-count body state. `pos` is `(A, 3)` with `(x, y, z)`.

    `facing` is in 0..3 (0 = +x, 1 = +z, 2 = -x, 3 = -z). Inventory
    arrays have shape `(A, C)` with `C = BodyConfig.inventory_size`.
    `signal` holds the latest vocal vector per body with shape
    `(A, max(1, K))`, where `K = BodyConfig.signal_channels`. It
    defaults to `None` so hand-built bodies in existing code stay
    valid without naming the field. `None` means no vocal store yet
    and reads as zeros through `signal_array`. Code that builds a
    world through layer 6 always materializes a real float32 array.
    `inv_moisture` holds the moisture of each carried block. `None` means
    that a carried block dries out.
    """

    pos: jax.Array
    facing: jax.Array
    energy: jax.Array
    health: jax.Array
    body_temp: jax.Array
    grounded: jax.Array
    inv_mat: jax.Array
    inv_temp: jax.Array
    inv_age: jax.Array
    inv_burn: jax.Array
    inv_has: jax.Array
    alive: jax.Array
    signal: jax.Array | None = None
    oxygen: jax.Array | None = None
    inv_moisture: jax.Array | None = None

    def oxygen_fraction(self):
        """Older bodies start with a full supply."""
        return jnp.ones_like(self.energy) if self.oxygen is None else self.oxygen


def signal_width(cfg: BodyConfig) -> int:
    """Return the stored vocal width `max(1, K)` for one body config."""
    return max(1, int(cfg.signal_channels))


def signal_array(bodies: Bodies, cfg: BodyConfig) -> jax.Array:
    """Return `bodies.signal` as an `(A, max(1, K))` float32 array.

    A `None` store reads as zeros. A stored array of a different width is truncated or zero-padded to the width the
    config asks for, which keeps traces shaped by the config.
    """
    width = signal_width(cfg)
    count = int(bodies.pos.shape[0])
    stored = bodies.signal
    if stored is None:
        return jnp.zeros((count, width), dtype=jnp.float32)
    present = int(stored.shape[1])
    values = stored.astype(jnp.float32)
    if present > width:
        return values[:, :width]
    if present < width:
        return jnp.pad(values, ((0, 0), (0, width - present)))
    return values


def is_passable(material: jax.Array, chem: Chemistry) -> jax.Array:
    """Return where a body may stand: liquid and gas states only."""
    state = chem.state[material]
    return (state == LIQUID) | (state == GAS)


def occupancy_mask(bodies: Bodies, shape: tuple[int, ...]) -> jax.Array:
    """Return a `(X, Y, Z)` mask of cells with a living body.

    Dead bodies mark nothing; duplicate positions keep the maximum.
    """
    pos = bodies.pos
    return jnp.zeros(shape, dtype=jnp.bool_).at[pos[:, 0], pos[:, 1], pos[:, 2]].max(bodies.alive)


def _other_at(pos: jax.Array, targets: jax.Array, bodies: Bodies) -> jax.Array:
    """Return where another living body sits at each target cell."""
    count = int(pos.shape[0])
    same = jnp.all(pos[None, :, :] == targets[:, None, :], axis=2)
    other = jnp.arange(count)[None, :] != jnp.arange(count)[:, None]
    return jnp.any(same & other & bodies.alive[None, :], axis=1)


def compute_grounded(bodies: Bodies, cells: Cells, chem: Chemistry) -> jax.Array:
    """Return where each body rests on matter, a body, or liquid."""
    pos = bodies.pos
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    below_y = jnp.maximum(y - 1, 0)
    below_blocked = ~is_passable(cells.material[x, below_y, z], chem)
    in_liquid = chem.state[cells.material[x, y, z]] == LIQUID
    below = jnp.stack([x, below_y, z], axis=1)
    return (y <= 1) | below_blocked | _other_at(pos, below, bodies) | in_liquid


def resolve_burial(bodies: Bodies, cells: Cells, chem: Chemistry, cfg: BodyConfig) -> tuple[Bodies, jax.Array]:
    """Nudge buried bodies up when the cell above is free, else crush.

    A living body in a non-passable cell moves up one cell when that
    cell is interior, passable, and free of other living bodies. It
    takes no damage then. Otherwise it stays and takes crush damage.
    Returns the updated bodies and the per-body crush damage.
    """
    shape = cells.material.shape
    pos = bodies.pos
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    up_y = y + 1
    buried = bodies.alive & ~is_passable(cells.material[x, y, z], chem)
    up_inside = (x >= 1) & (x <= shape[0] - 2) & (up_y >= 1) & (up_y <= shape[1] - 2) & (z >= 1) & (z <= shape[2] - 2)
    up_passable = is_passable(cells.material[x, jnp.minimum(up_y, shape[1] - 1), z], chem)
    above = jnp.stack([x, up_y, z], axis=1)
    can_nudge = buried & up_inside & up_passable & ~_other_at(pos, above, bodies)
    crush = jnp.where(buried & ~can_nudge, jnp.float32(cfg.crush_damage), jnp.float32(0.0))
    lift = jnp.where(can_nudge, jnp.ones_like(y), jnp.zeros_like(y))
    new_pos = pos + jnp.stack([jnp.zeros_like(y), lift, jnp.zeros_like(y)], axis=1)
    moved = bodies.replace(pos=new_pos.astype(jnp.int32))
    return moved.replace(grounded=compute_grounded(moved, cells, chem)), crush.astype(jnp.float32)


def _breathe(bodies, cells, chem, cfg):
    """Use oxygen only when water covers both the body and its airway."""
    x, y, z = bodies.pos.T
    shape = cells.material.shape
    water = chem.submerges
    airway = y + 1
    covered = (airway < shape[1]) & water[cells.material[x, jnp.minimum(airway, shape[1] - 1), z]]
    submerged = water[cells.material[x, y, z]] & covered
    oxygen = bodies.oxygen_fraction()
    change = jnp.where(submerged, -cfg.oxygen_use, cfg.oxygen_recovery)
    oxygen = jnp.where(bodies.alive, jnp.clip(oxygen + change, 0.0, 1.0), oxygen)
    return oxygen, jnp.where(submerged & (oxygen <= 0), cfg.drown_damage, 0.0)


def learning_signal(alive, energy, health, energy_before, health_before, expected_step_cost, cfg):
    """Compute the training signal used by the existing plasticity rules in bruh."""
    net = (energy - energy_before) + expected_step_cost
    delta_health = health - health_before
    return jnp.where(alive, net + cfg.health_m_weight * delta_health, jnp.float32(0.0)).astype(jnp.float32)


def apply_body_effects(
    bodies: Bodies,
    cells: Cells,
    chem: Chemistry,
    cfg: BodyConfig,
    energy_before: jax.Array,
    health_before: jax.Array,
    expected_step_cost: jax.Array,
    extra_damage: jax.Array,
) -> tuple[Bodies, jax.Array]:
    """Apply harm, healing, clamping, and the learning signal.

    Contact harm is the largest catalog damage at the body cell and
    its six face neighbors, plus burning harm and `extra_damage`.
    Body temperature moves partway toward the cell temperature, and
    heat, cold, starvation and drowning harm living bodies.
    Dead bodies freeze. Reward excludes expected step costs.
    """
    pos = bodies.pos
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    shape = cells.material.shape

    def damage_at(off_x: int, off_y: int, off_z: int) -> jax.Array:
        cx = jnp.clip(x + off_x, 0, shape[0] - 1)
        cy = jnp.clip(y + off_y, 0, shape[1] - 1)
        cz = jnp.clip(z + off_z, 0, shape[2] - 1)
        return chem.damage[cells.material[cx, cy, cz]]

    contact = damage_at(0, 0, 0)
    for off in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        contact = jnp.maximum(contact, damage_at(*off))
    burning = jnp.where(cells.burn[x, y, z] > 0, jnp.float32(cfg.fire_damage), jnp.float32(0.0))
    contact = contact + burning + extra_damage
    # Round each product before adding it, as in Sim (test_thermal_replay.py).
    retained, absorbed = jax.lax.optimization_barrier(
        (0.85 * bodies.body_temp, 0.15 * cells.temp[x, y, z].astype(jnp.float32))
    )
    new_temp = retained + absorbed
    excess = jnp.maximum(jnp.maximum(cfg.temp_comfort_lo - new_temp, new_temp - cfg.temp_comfort_hi), 0.0)
    thermal_damage = jax.lax.optimization_barrier(cfg.temp_harm_rate * excess)
    oxygen, drowning = _breathe(bodies, cells, chem, cfg)
    starvation = jnp.where(bodies.energy <= 0.0, jnp.float32(cfg.starve_damage), jnp.float32(0.0))
    harm = contact + thermal_damage + drowning + starvation
    heal = jnp.where((harm == 0.0) & (bodies.energy > 0.5 * cfg.max_energy), jnp.float32(cfg.heal_rate), 0.0)
    new_health = jnp.clip(bodies.health - harm + heal, 0.0, cfg.max_health)
    new_energy = jnp.clip(bodies.energy, 0.0, cfg.max_energy)
    alive = bodies.alive
    frozen_health = jnp.where(alive, new_health, bodies.health)
    frozen_energy = jnp.where(alive, new_energy, bodies.energy)
    frozen_temp = jnp.where(alive, new_temp, bodies.body_temp)
    reward = learning_signal(alive, frozen_energy, frozen_health, energy_before, health_before, expected_step_cost, cfg)
    updated = bodies.replace(
        oxygen=oxygen,
        energy=frozen_energy.astype(jnp.float32),
        health=frozen_health.astype(jnp.float32),
        body_temp=frozen_temp.astype(jnp.float32),
        alive=alive & (frozen_health > 0.0),
    )
    return updated, reward
