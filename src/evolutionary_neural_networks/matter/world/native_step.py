"""Python side of `rust/src/turn.rs`: actions, physics and body effects of one step in one Rust call (ADR 0037)."""

import jax
import jax.numpy as jnp
from matter_physics.chemistry import Chemistry
from matter_physics.step import DEFAULT_PASSES

from ..agents.bodies import Bodies, BodyConfig, signal_array
from ..native import (
    CELL_FIELDS,
    FLOW_FIELDS,
    call_library,
    cell_inputs,
    chem_inputs,
    key_words,
    optional_array,
    plan_inputs,
    replace_fields,
)

# The order of `BodyFields` in rust/src/ffi/turn.rs.
BODY_FIELDS = (
    "pos",
    "facing",
    "energy",
    "health",
    "body_temp",
    "grounded",
    "inv_mat",
    "inv_temp",
    "inv_age",
    "inv_burn",
    "inv_has",
    "alive",
    "signal",
    "oxygen",
    "inv_moisture",
)
# The order of `BodyConfig` in rust/src/agents/body.rs.
BODY_CONSTANTS = (
    "allow_place",
    "max_energy",
    "max_health",
    "life_cost",
    "move_cost",
    "turn_cost",
    "eat_cost",
    "action_cost",
    "signal_cost",
    "dig_strength",
    "eat_max_hardness",
    "push_strength",
    "signal_amp",
    "passive_move_sound",
    "passive_dig_sound",
    "temp_comfort_lo",
    "temp_comfort_hi",
    "temp_harm_rate",
    "fire_damage",
    "crush_damage",
    "starve_damage",
    "oxygen_use",
    "oxygen_recovery",
    "drown_damage",
    "heal_rate",
    "health_m_weight",
    "signal_channels",
    "allow_signal",
)
# The order of `Traits` in rust/src/agents/body.rs.
TRAIT_TABLES = ("mass", "hardness", "dig_steps", "dig_cost", "edible", "submerges", "damage", "carryable")


def _body_constants(cfg: BodyConfig) -> jax.Array:
    return jnp.asarray([float(getattr(cfg, name)) for name in BODY_CONSTANTS], jnp.float32)


def _events(rows: jax.Array, dtype) -> tuple[jax.Array, ...]:
    """Return the event arrays of `apply_actions` from the `(A, 7)` integers of Rust."""
    dug, placed, x, y, z, before, after = jnp.moveaxis(rows, -1, 0)
    return dug.astype(bool), placed.astype(bool), x, y, z, before.astype(dtype), after.astype(dtype)


def native_step(state, logits: jax.Array, chem: Chemistry, config, rates, rate_tick) -> tuple:
    """Return `(cells, bodies, reward_delta, next key, food eaten, health after the actions, action events)`.

    Only the energy and the toxicity of the materials may differ between the worlds of a `vmap` batch.
    """
    cells, key = state.cells, key_words(state.key)
    if cells.dig_progress is None:
        cells = cells.replace(dig_progress=jnp.zeros_like(cells.material))
    bodies: Bodies = state.bodies
    bodies = bodies.replace(signal=signal_array(bodies, config.body), oxygen=bodies.oxygen_fraction())
    grids = cell_inputs(cells)
    arrays = [optional_array(getattr(bodies, name), 2, jnp.uint8) for name in BODY_FIELDS]
    indices = tuple(range(len(DEFAULT_PASSES)))
    count = int(bodies.alive.shape[0])
    per_body = jax.ShapeDtypeStruct((count,), jnp.float32)
    events = jax.ShapeDtypeStruct((count, 7), jnp.int32)
    outputs = [grids, arrays, key, per_body, per_body, per_body, events]
    new_grids, new_arrays, next_key, reward, food, health, rows = call_library(
        "matter_take_turn",
        outputs,
        *grids,
        *arrays,
        *chem_inputs(chem),
        *plan_inputs(
            state.tick,
            state.tick if rate_tick is None else rate_tick,
            config.physics_ticks,
            indices,
            (1,) * len(indices) if rates is None else rates,
        ),
        key,
        logits.astype(jnp.float32),
        _body_constants(config.body),
        jnp.concatenate([getattr(chem, name).astype(jnp.float32) for name in TRAIT_TABLES]),
        chem.energy,
        chem.toxicity,
    )
    if jnp.issubdtype(state.key.dtype, jax.dtypes.prng_key):
        next_key = jax.random.wrap_key_data(next_key)
    return (
        replace_fields(cells, CELL_FIELDS + FLOW_FIELDS, new_grids),
        replace_fields(bodies, BODY_FIELDS, new_arrays),
        reward,
        next_key,
        food,
        health,
        _events(rows, cells.material.dtype),
    )
