"""Bind Sim frames and physical commands, and read a frame with bruh's sensors."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from sim.cells import Cells, FluidCells
from sim.environment import Mode, call, frame_inputs

from ..agents import Bodies, signal_width
from ..agents.senses import project


class Frame(NamedTuple):
    """The part of a world that the simulator owns, in the order expected by the native handlers."""

    cells: Cells
    bodies: Bodies
    key: jax.Array
    tick: jax.Array
    step: jax.Array


class Actions(NamedTuple):
    """Body controls with one explicit interaction per agent."""

    motion: jax.Array
    interaction: jax.Array
    signal: jax.Array


class Readings(NamedTuple):
    """A projection of the current frame for clients that use bruh's sensor layout."""

    spatial: jax.Array
    scalar: jax.Array
    aim_features: jax.Array


def _spec(shape, dtype=jnp.float32):
    return jax.ShapeDtypeStruct(shape, dtype)


def _cells(grid, flow):
    x, y, z = grid
    coarse = _spec((x // 2, y // 2, z // 2), jnp.bfloat16)
    byte = _spec(grid, jnp.uint8)
    half = _spec(grid, jnp.bfloat16)
    fields = dict(
        material=byte,
        temp=half,
        charge=_spec(grid, jnp.int8),
        burn=byte,
        age=byte,
        light=half,
        odor=coarse,
        sound=coarse,
        dig_progress=byte,
        moisture=byte,
    )
    if not flow:
        return Cells(**fields)
    faces = _spec((3, *grid))
    vertical = _spec((x, y - 1, z))
    return FluidCells(
        **fields,
        pressure_pa=_spec(grid),
        velocity_m_s=faces,
        displacement=faces,
        exchange_m_s=vertical,
        exchange_displacement=vertical,
    )


def _bodies(count, cfg):
    body = _spec((count,))
    mask = _spec((count,), jnp.bool_)
    slots = count, cfg.inventory_size
    byte = _spec(slots, jnp.uint8)
    return Bodies(
        pos=_spec((count, 3), jnp.int32),
        facing=_spec((count,), jnp.int32),
        energy=body,
        health=body,
        body_temp=body,
        grounded=mask,
        inv_mat=byte,
        inv_temp=_spec(slots, jnp.bfloat16),
        inv_age=byte,
        inv_burn=byte,
        inv_has=_spec(slots, jnp.bool_),
        alive=mask,
        signal=_spec((count, signal_width(cfg))),
        oxygen=body,
        inv_moisture=byte,
    )


def _restore(frame, key):
    if jax.dtypes.issubdtype(key.dtype, jax.dtypes.prng_key):
        return frame._replace(key=jax.random.wrap_key_data(frame.key, impl=jax.random.key_impl(key)))
    return frame


def reset(config, chem, key, spawn_pos=None, cells=None, tick=None):
    """Start a world or reset bodies against existing cells and a persistent tick."""
    count, cfg = int(config.max_agents), config.body
    grid = config.grid.size_x, config.grid.size_y, config.grid.size_z
    flow = config.fluid_flow if cells is None else isinstance(cells, FluidCells)
    if cells is not None:
        grid = cells.material.shape
    mode = Mode(0)
    inputs = []
    aliases = {}
    shapes = _cells(grid, flow)
    bodies = _bodies(count, cfg)
    clock = _spec((), jnp.int32)
    frame = Frame(shapes, bodies, _spec((2,), jnp.uint32), clock, clock)
    if cells is not None:
        mode |= Mode.CUSTOM
        inputs.extend(jax.tree.leaves(cells))
        aliases.update((i, i) for i in range(len(inputs)))
    if tick is not None:
        mode |= Mode.PERSISTENT
        aliases[len(inputs)] = len(jax.tree.leaves((shapes, bodies))) + 1
        inputs.append(tick)
    key_index = len(inputs)
    inputs.append(jax.random.key_data(key))
    if spawn_pos is not None:
        mode |= Mode.SPAWN
        pos = jnp.asarray(spawn_pos, dtype=jnp.int32)
        assert pos.shape == (count, 3), f"spawn_pos shape {pos.shape} is not ({count}, 3)"
        inputs.append(pos)
    result = call(
        "sim_reset",
        grid,
        chem,
        cfg,
        count,
        flow,
        inputs,
        frame,
        key_index=key_index,
        mode=mode,
        aliases=aliases,
    )
    return _restore(result, key)


def observe(state, chem, body) -> Readings:
    """Read spatial, body and aim information without advancing the frame."""
    return Readings(*project(state.cells, state.bodies, chem, body, state.key, state.tick, state.step))


def step(state, actions: Actions, chem, config, rate_tick=None, residue=None) -> Frame:
    """Apply the controls and physics once, returning only the new physical state."""
    body = config.body
    count = state.bodies.pos.shape[0]
    if not isinstance(actions, Actions):
        raise TypeError("expected Actions(motion, interaction, signal)")
    for name, shape, dtype in (
        ("motion", (count, 6), jnp.float32),
        ("interaction", (count,), jnp.uint8),
        ("signal", (count, signal_width(body)), jnp.float32),
    ):
        field = getattr(actions, name)
        if field.shape != shape or field.dtype != dtype:
            raise ValueError(f"expected {name} {shape} {jnp.dtype(dtype)}, got {field.shape} {field.dtype}")
    fields, key_index = frame_inputs(state.cells, state.bodies, state.key, state.tick, state.step)
    schedule = state.tick if rate_tick is None else jnp.asarray(rate_tick, jnp.int32)
    clock = _spec((), jnp.int32)
    result = call(
        "sim_step",
        state.cells.material.shape,
        chem,
        body,
        count,
        isinstance(state.cells, FluidCells),
        (*fields, *actions, schedule),
        Frame(state.cells, state.bodies, _spec((2,), jnp.uint32), clock, clock),
        key_index=key_index,
        ticks=config.physics_ticks,
        residue=residue,
        use_rates=config.use_pass_rates,
    )
    return _restore(result, state.key)
