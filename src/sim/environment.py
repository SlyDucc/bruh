"""Bind the native agent environment to XLA arrays and batch its calls across worlds."""

import math
from enum import IntFlag
from functools import cache

import jax
import jax.numpy as jnp
import numpy as np

from sim import native


def supported(cells, chem, key, bodies=None):
    """The native handlers require materialized fields. Older hand-built records can omit some fields."""
    if cells is None:
        return native.supports_catalog(chem, key)
    if not native.enabled(cells, chem, key) or cells.dig_progress is None or cells.moisture is None:
        return False
    return bodies is None or (
        bodies.signal is not None and bodies.oxygen is not None and bodies.inv_moisture is not None
    )


def frame_inputs(cells, bodies, key, tick, step):
    """Flatten a frame in the order read by the C++ handler and mark the key that supplies the batch axes."""
    fields = jax.tree.leaves((cells, bodies))
    return (*fields, jax.random.key_data(key), tick, step), len(fields)


class Mode(IntFlag):
    """Optional inputs for resetting a world."""

    DEFAULT = 0
    CUSTOM = 1
    SPAWN = 2
    PERSISTENT = 16


@cache
def _layout():
    library = native._library
    if library is None:
        raise RuntimeError("Build bruh with the Sim environment bindings before tracing a rollout")
    names = tuple(library.sim_body_tables().decode("ascii").split())
    body = tuple(item.split(":") for item in library.sim_body_options().decode("ascii").split())
    return (*native._tables, *names), body


def _encode(kind, value):
    if kind == "float":
        return np.float32(value).view(np.int32)
    return int(value)


def _options(chem, body, agents, flow, mode, ticks, residue, use_rates):
    flags = native._state_flags(None, None, False) | native._Flag.DIG | native._Flag.MOISTURE
    if flow:
        flags |= native._Flag.FLOW
    names, fields = _layout()
    options = (
        len(chem.names),
        chem.names.index("air") if "air" in chem.names else 0,
        chem.chance.shape[-1],
        chem.emit_product.shape[-1],
        flags,
        agents,
        chem.names.index("bedrock") if "bedrock" in chem.names else -1,
        int(use_rates),
        ticks,
        -1 if residue is None else residue,
        mode,
        *(_encode(kind, getattr(body, name)) for kind, name in fields),
    )
    return options, tuple(getattr(chem, name) for name in names)


def _workspace(operation, grid, worlds, opts):
    flow = bool(opts[4] & native._Flag.FLOW)
    reset = operation == "sim_reset"
    if operation == "bruh_observe" or (reset and (not flow or opts[10] & Mode.CUSTOM)):
        return 0
    library = native._library
    if library is None:
        raise RuntimeError("Missing Sim environment library")
    size = library.sim_agent_workspace(*grid, worlds, opts[0], opts[5], flow, reset)
    if not size:
        raise ValueError("Invalid native environment dimensions")
    return size


def call(
    operation,
    grid,
    chem,
    body,
    agents,
    flow,
    inputs,
    outputs,
    *,
    key_index,
    mode=Mode.DEFAULT,
    aliases=None,
    ticks=0,
    residue=None,
    use_rates=True,
):
    """Trace one native operation with caller-owned tensors and shared material tables."""
    options, tables = _options(chem, body, agents, flow, mode, ticks, residue, use_rates)
    if operation == "bruh_observe":
        options += (
            _encode("bool", body.allow_hear),
            _encode("float", body.hearing_radius),
            _encode("bool", body.vision_rays),
            _encode("int", body.vision_range),
        )
    specs, tree = jax.tree.flatten(outputs)

    def execute(values, controls, catalog):
        batch = values[key_index].shape[:-1]
        worlds = math.prod(batch)
        if worlds == 0:
            return tuple(jnp.empty((*batch, *s.shape), s.dtype) for s in specs)
        if worlds * math.prod(grid) > 2**31 - 1:
            raise ValueError("Environment batch exceeds int32 indexing")
        workspace = _workspace(operation, grid, worlds, options)
        returns = [jax.ShapeDtypeStruct((worlds, *s.shape), s.dtype) for s in specs]
        if workspace:
            returns.append(jax.ShapeDtypeStruct((workspace,), jnp.uint8))
        run = jax.ffi.ffi_call(operation, returns, input_output_aliases=aliases, vmap_method="sequential")
        flat = (a.reshape((worlds, *a.shape[len(batch) :])) for a in values)
        data = run(*flat, *catalog, options=np.array((*grid, worlds, *options), np.int32))
        if workspace:
            data = data[:-1]
        return tuple(x.reshape((*batch, *s.shape)) for x, s in zip(data, specs, strict=True))

    result = native._batched_call(tuple(inputs), (), tables, execute)
    return jax.tree.unflatten(tree, result)
