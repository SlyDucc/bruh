"""Map the world arrays to Sim's brain-independent reset, step and observe operations."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from sim.cells import Cells, FluidCells
from sim.environment import Mode, call, frame_inputs

from ..agents import Bodies, n_actions_for, signal_width
from ..agents.senses import project
from .brain_io import observations


class Frame(NamedTuple):
    """The part of a world that the simulator owns, in the order expected by the native handlers."""

    cells: Cells
    bodies: Bodies
    key: jax.Array
    tick: jax.Array
    step: jax.Array
    last_reward_delta: jax.Array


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
    frame = Frame(shapes, bodies, _spec((2,), jnp.uint32), clock, clock, _spec((count,)))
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
    result, failed = call(
        "sim_reset",
        grid,
        chem,
        cfg,
        count,
        flow,
        inputs,
        (frame, _spec((), jnp.bool_)),
        key_index=key_index,
        mode=mode,
        aliases=aliases,
    )
    return _restore(result, key), failed


def observe(state, chem, body):
    """Project the state to exactly the five arrays read by every brain."""
    signals = project(state.cells, state.bodies, chem, body, state.key, state.tick, state.step)
    return observations(signals, state.last_reward_delta)


class Result(NamedTuple):
    """The next frame and world flags, with optional data for task metrics and the viewer."""

    frame: Frame
    done: jax.Array
    food_eaten: jax.Array
    snapshot: tuple
    events: tuple


def _results(state, count, mode):
    clock = _spec((), jnp.int32)
    energy = _spec((count,))
    mask = _spec((count,), jnp.bool_)
    coord = _spec((count,), jnp.int32)
    material = _spec((count,), jnp.uint8)
    frame = Frame(state.cells, state.bodies, _spec((2,), jnp.uint32), clock, clock, energy)
    snapshot = (state.cells, state.bodies, energy) if mode & Mode.SNAPSHOT else ()
    events = (mask, mask, coord, coord, coord, material, material) if mode & Mode.EVENTS else ()
    return Result(frame, _spec((), jnp.bool_), energy, snapshot, events)


def step(state, actions, chem, config, rate_tick=None, residue=None, *, snapshot=False, record_events=False):
    """Apply the action tensor and K physics ticks, and emit per-agent rewards and a world terminal flag."""
    body = config.body
    count = state.bodies.pos.shape[0]
    expected = count, n_actions_for(body)
    if actions.shape != expected or actions.dtype != jnp.float32:
        raise ValueError(f"expected logits {expected} float32, got {actions.shape} {actions.dtype}")
    fields, key_index = frame_inputs(state.cells, state.bodies, state.key, state.tick, state.step)
    mode = Mode.SNAPSHOT if snapshot else Mode(0)
    if record_events:
        mode |= Mode.EVENTS
    schedule = state.tick if rate_tick is None else jnp.asarray(rate_tick, jnp.int32)
    result = call(
        "sim_step",
        state.cells.material.shape,
        chem,
        body,
        count,
        isinstance(state.cells, FluidCells),
        (*fields, actions, schedule),
        _results(state, count, mode),
        key_index=key_index,
        mode=mode,
        ticks=config.physics_ticks,
        residue=residue,
        use_rates=config.use_pass_rates,
    )
    return result._replace(frame=_restore(result.frame, state.key))
