"""Call the native tick loop on JAX-owned arrays. Register targets before tracing."""

import ctypes
import math
import os
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from enum import IntEnum, IntFlag
from functools import cache
from importlib import import_module
from importlib.machinery import ModuleSpec
from importlib.util import find_spec, module_from_spec
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from sim.cells import Cells, FluidCells


class Operation(IntEnum):
    """Operation numbers in simulation.h."""

    MOVE = 0
    SUPPORT = 1
    REACT = 2
    HEAT = 3
    FIRE = 4
    CHARGE = 5
    LIFE = 6
    FIELDS = 7
    MOISTURE = 8
    FLOW = 9
    RELAX = 10
    DIFFUSE = 11
    COLUMN = 12
    POWDER = 13
    AGE = 14
    LIGHT = 15
    EMIT = 16
    REFRESH = 17
    PROJECT = 18
    INIT_COLUMN = 19
    HYDRATE = 20


class _Flag(IntFlag):
    """Buffer and arithmetic options shared with ffi.cpp."""

    DIG = 1 << 0
    MOISTURE = 1 << 1
    FLOW = 1 << 2
    RATES = 1 << 3
    DIRECT = 1 << 4
    PROJECTION = 1 << 5
    THRESHOLD = 1 << 6
    DIFFUSIVITY = 1 << 7
    RESERVED = 1 << 8
    SEPARATE_ROUNDING = 1 << 9
    ACTIVE_BLOCKS = 1 << 10
    X64_DRAWS = 1 << 11
    CHANGED = 1 << 12
    RELOAD = 1 << 13
    PRESSURE_BATCHES = 1 << 14


_reference = ContextVar("reference", default=os.environ.get("SIM_BACKEND") == "jax")
_library = None
_cuda_library = None
_tables = ()


def _targets(library, platform):
    for name in ("sim_ticks", "sim_pipe", "sim_reset", "sim_step", "bruh_observe"):
        symbol = getattr(library, f"{name}_{platform.lower()}")
        jax.ffi.register_ffi_target(name, jax.ffi.pycapsule(symbol), platform=platform)
    if platform == "CUDA":
        jax.ffi.register_ffi_target("enn_downhill", jax.ffi.pycapsule(library.enn_downhill), platform=platform)


def register(path: str | Path) -> None:
    """Load the CPU handler and the CUDA handler when the build includes CUDA."""
    global _library, _cuda_library, _tables
    path = Path(path).resolve(strict=True)
    if _library is not None:
        if str(path) != _library._name:
            raise ValueError("A different native physics library is already registered")
        return
    library = ctypes.CDLL(str(path))
    library.sim_tables.restype = ctypes.c_char_p
    library.sim_workspace.argtypes = [ctypes.c_int] * 6
    library.sim_workspace.restype = ctypes.c_size_t
    library.sim_agent_workspace.argtypes = [ctypes.c_int] * 8
    library.sim_agent_workspace.restype = ctypes.c_size_t
    library.sim_body_options.restype = ctypes.c_char_p
    library.sim_body_tables.restype = ctypes.c_char_p
    _tables = tuple(library.sim_tables().decode("ascii").split())
    _targets(library, "cpu")
    if hasattr(library, "sim_ticks_cuda"):
        _targets(library, "CUDA")
        _cuda_library = library
    _library = library


def register_cuda_backend(library):
    """Allow the CUDA build to supplement a CPU-only wheel."""
    global _cuda_library
    if _library is None:
        register(library._name)
    elif _cuda_library is None:
        library.sim_tables.restype = ctypes.c_char_p
        if tuple(library.sim_tables().decode("ascii").split()) != _tables:
            raise ValueError("CPU and CUDA catalog layouts differ")
        _targets(library, "CUDA")
        _cuda_library = library
    elif library._name != _cuda_library._name:
        raise ValueError("A different native CUDA physics library is already registered")


@contextmanager
def reference():
    """Trace with the independent JAX implementation selected by SIM_REFERENCE."""
    token = _reference.set(True)
    try:
        yield
    finally:
        _reference.reset(token)


def using_reference():
    """True when replaying the original operations without the new input validation."""
    return _reference.get()


@cache
def _cpu_fuses_multiply_add() -> bool:
    """Check the active XLA compiler once. Its target can differ from the host CPU."""
    with jax.ensure_compile_time_eval():
        # With a rounded product, -1 + 0.15f * 10 is exactly 0.5. A fused operation gives the next float above it.
        charge = np.full(16, -1, np.float32)
        delta = np.full(16, 10, np.float32)
        probe = jax.jit(lambda q, factor, change: jnp.rint(q + factor * change))
        result = probe(charge, np.float32(0.15), delta)
        return bool(np.asarray(result)[0])


def enabled(cells, chem, key):
    if type(cells) not in (Cells, FluidCells) or len(cells.material.shape) != 3:
        return False
    if not supports_catalog(chem, key):
        return False
    grid = cells.material.shape
    return not any(n < 4 or n % 2 for n in grid) and _standard_fields(cells, grid)


def supports_catalog(chem, key):
    """Check the execution device, key format and material table dimensions."""
    if _reference.get() or _library is None or key is None or chem is None or not 0 < len(chem.names) <= 256:
        return False
    if not 0 < chem.chance.shape[-1] <= 2 or not 0 < chem.emit_product.shape[-1] <= 3:
        return False
    if not jax.config.jax_threefry_partitionable or jax.random.key_impl(key) != "threefry2x32":
        return False
    backend = jax.default_backend()
    return backend == "cpu" or (backend == "gpu" and _cuda_library is not None)


def _standard_fields(cells, grid):
    """Only lower the packed layout understood by the native caller."""
    coarse = tuple(n // 2 for n in grid)
    expected = (
        (cells.material, jnp.uint8, grid),
        (cells.temp, jnp.bfloat16, grid),
        (cells.charge, jnp.int8, grid),
        (cells.burn, jnp.uint8, grid),
        (cells.age, jnp.uint8, grid),
        (cells.light, jnp.bfloat16, grid),
        (cells.odor, jnp.bfloat16, coarse),
        (cells.sound, jnp.bfloat16, coarse),
    )
    for field in (cells.dig_progress, cells.moisture):
        if field is not None:
            expected += ((field, jnp.uint8, grid),)
    if isinstance(cells, FluidCells):
        vertical = (grid[0], grid[1] - 1, grid[2])
        expected += (
            (cells.pressure_pa, jnp.float32, grid),
            (cells.velocity_m_s, jnp.float32, (3, *grid)),
            (cells.displacement, jnp.float32, (3, *grid)),
            (cells.exchange_m_s, jnp.float32, vertical),
            (cells.exchange_displacement, jnp.float32, vertical),
        )
    return all(x is not None and x.shape == shape and x.dtype == dtype for x, dtype, shape in expected)


@cache
def _reference_package():
    """Expose a trusted test checkout as its own package without changing the application import path."""
    directory = os.environ.get("SIM_REFERENCE")
    if not directory:
        if not _reference.get():
            if _library is None:
                raise RuntimeError("Build bruh with Sim or set SIM_LIBRARY to the compiled bindings")
            if jax.default_backend() == "gpu" and _cuda_library is None:
                raise RuntimeError("Build bruh with SIM_ENABLE_CUDA=ON or set JAX_PLATFORMS=cpu before starting Python")
            raise ValueError("Sim requires standard Cells fields and partitionable Threefry keys")
        raise RuntimeError("Set SIM_REFERENCE to a trusted directory containing the original JAX physics package")
    root = Path(directory).resolve()
    if not (root / "step.py").is_file() or (root / "native.py").exists():
        raise ValueError("SIM_REFERENCE must point to the original JAX package, not a Sim installation")
    name = "_sim_jax_reference"
    spec = ModuleSpec(name, loader=None, is_package=True)
    spec.submodule_search_locations = [str(root)]
    sys.modules[name] = module_from_spec(spec)
    return name


@cache
def reference_module(module: str):
    """Load a module from the independent JAX package for a comparison."""
    return import_module(f"{_reference_package()}.{module}")


def reference_function(module: str, name: str):
    """Look up a test implementation only when tracing against an external checkout."""
    return getattr(reference_module(module), name)


def direct(op, cells, chem, key, phase, **options):
    """Apply one pass with the caller's key and phase, without tick scheduling or site resets."""
    return run(cells, chem, key, phase, 1, (op,), None, phase, None, direct=True, **options)


def _execute(fields, inputs, tables, options, pressure_batches=None):
    if _library is None:
        raise RuntimeError("No native physics library is registered")
    grid = fields[0].shape[-3:]
    batch = fields[0].shape[:-3]
    worlds = math.prod(batch)
    if worlds == 0:
        return fields
    if any(size > 2**31 - 1 for size in (*grid, worlds)):
        raise ValueError("Grid and batch sizes must fit int32")
    if pressure_batches and pressure_batches != (worlds, worlds):
        options = (*options[:4], options[4] | _Flag.PRESSURE_BATCHES, *options[5:], *pressure_batches)
    fluid = bool(options[4] & (_Flag.FLOW | _Flag.PROJECTION))
    size = _library.sim_workspace(*grid, worlds, options[0], fluid)
    if not size:
        raise ValueError("Invalid native physics grid or catalog size")

    def flat(a):
        return a.reshape((worlds, *a.shape[len(batch) :]))

    state = tuple(map(flat, fields))
    outputs = [jax.ShapeDtypeStruct.like(x) for x in state]
    outputs.append(jax.ShapeDtypeStruct((size,), jnp.uint8))
    # Aliases let XLA donate the previous tick's arrays inside scans. If the caller still
    # needs them XLA inserts copies. The unused output is stream-local working memory.
    run = jax.ffi.ffi_call(
        "sim_ticks", outputs, input_output_aliases={i: i for i in range(len(state))}, vmap_method="sequential"
    )
    results = run(*state, *map(flat, inputs), *tables, options=np.array((*grid, worlds, *options), np.int32))
    return tuple(x.reshape(y.shape) for x, y in zip(results[:-1], fields, strict=True))


def _batched_call(fields, inputs, tables, execute, shared_pressure=None, pressure_batches=(1, 1)):
    @jax.custom_batching.custom_vmap
    def call(state, controls, chemistry):
        if shared_pressure:
            return execute(state, controls, chemistry, pressure_batches)
        return execute(state, controls, chemistry)

    @call.def_vmap
    def batch(size, mapped, state, controls, chemistry):
        def expand(x, batched):
            return x if batched else jnp.broadcast_to(x, (size, *x.shape))

        def nested(*args):
            if not shared_pressure:
                return call(*args)
            first, full = pressure_batches
            sizes = (first if shared_pressure(*mapped) else first * size, full * size)
            return _batched_call(*args, execute, shared_pressure, sizes)

        state, controls = jax.tree.map(expand, [state, controls], mapped[:2])
        if any(mapped[2]):
            catalogs = jax.tree.map(expand, chemistry, mapped[2])
            results = jax.lax.map(lambda args: nested(*args), (state, controls, catalogs))
        else:
            results = nested(state, controls, chemistry)
        return results, (True,) * len(results)

    return call(fields, inputs, tables)


def pipe_sources(material, gas, remaining, used):
    """Find liquid and gas paths on the device and preserve the original reduction order for motion."""
    grid = material.shape
    fields = (material, gas.reshape(grid), remaining.reshape(grid), used.reshape(grid))

    def search(state, controls, chemistry):
        shape = state[0].shape
        worlds = math.prod(shape[:-3])
        if not worlds:
            return jnp.empty(shape, jnp.bool_), jnp.empty(shape, jnp.int32)
        size = worlds * math.prod(grid)
        if size > 2**31 - 1:
            raise ValueError("Pipe grid and batch must fit int32 indices")
        flat = (worlds, *grid)
        outputs = (
            jax.ShapeDtypeStruct(flat, jnp.bool_),
            jax.ShapeDtypeStruct(flat, jnp.int32),
            jax.ShapeDtypeStruct((3 * size * 4,), jnp.uint8),
        )
        run = jax.ffi.ffi_call("sim_pipe", outputs, vmap_method="sequential")
        active, sources, _ = run(*(x.reshape(flat) for x in state), options=np.array((*grid, worlds), np.int32))
        if len(shape) > 3 and jax.default_backend() == "gpu":
            # Keep the per-world branch before the momentum sums. Folding the identity path into
            # the search changes XLA's GPU reduction order for some batches (test_pipe_motion).
            sources = sources.reshape(worlds, -1)
            ids = jnp.broadcast_to(jnp.arange(sources.shape[-1], dtype=sources.dtype), sources.shape)
            found = jnp.any(sources != ids, axis=1)
            found, sources, ids = jax.lax.optimization_barrier((found, sources, ids))
            sources = jax.vmap(lambda f, path, same: jax.lax.cond(f, lambda: path, lambda: same))(found, sources, ids)
        return active.reshape(shape), sources.reshape(shape)

    active, sources = _batched_call(fields, (), (), search)
    return active.ravel(), sources.ravel()


def _state_flags(cells, column, direct):
    flags = _Flag(0)
    if getattr(cells, "dig_progress", None) is not None:
        flags |= _Flag.DIG
    if getattr(cells, "moisture", None) is not None:
        flags |= _Flag.MOISTURE
    if isinstance(cells, FluidCells) or column is not None:
        flags |= _Flag.FLOW
    if direct:
        flags |= _Flag.DIRECT
    if jax.config.x64_enabled:
        flags |= _Flag.X64_DRAWS
    if jax.default_backend() == "cpu" and (jax.config.jax_disable_jit or not _cpu_fuses_multiply_add()):
        flags |= _Flag.SEPARATE_ROUNDING
    return flags


def _shares_first_solve(ops, static_rates, controls, dynamic, residue, select_rates):
    for op, rate in zip(ops, static_rates, strict=True):
        if residue is not None and residue % rate:
            continue
        if not select_rates and (dynamic or (rate != 1 and residue is None)):
            if controls[2] or (dynamic and controls[3]):
                return False
        if op == Operation.FLOW:
            return True
        if op in (Operation.REACT, Operation.HEAT, Operation.FIRE, Operation.LIFE):
            return False
    return False


def _prepare_inputs(cells, key, start, rate_tick, rates, ops, direct, projection, column, saturation, optional):
    flags = _state_flags(cells, column, direct)
    inputs = (jax.random.key_data(key), jnp.asarray(start, jnp.int32), jnp.asarray(rate_tick, jnp.int32))
    if isinstance(rates, jax.Array):
        flags |= _Flag.RATES
        inputs += (jnp.asarray(rates, jnp.int32),)
    if projection is not None:
        flags |= _Flag.PROJECTION
        cells, *parameters = projection
        inputs += tuple(parameters)
    if column is not None:
        cells = cells, column
    for bit, value, dtype in optional:
        if value is not None:
            flags |= bit
            inputs += (jnp.asarray(value, dtype),)
    if ops == (Operation.HYDRATE,):
        inputs += (jnp.asarray(saturation, jnp.float32),)
    return cells, flags, inputs


def run(
    cells,
    chem,
    key,
    start,
    count,
    ops,
    rates,
    rate_tick,
    residue,
    *,
    direct=False,
    scan=False,
    select_rates=False,
    iterations=16,
    paths=True,
    projection=None,
    interface=None,
    diffusivity=None,
    reserved=None,
    active_blocks=None,
    column=None,
    changed=None,
    reload=None,
    saturation=0.0,
):
    """Dispatch a static sequence. Keys, clock values and optional traced rates stay on device."""
    # Optional inputs follow the order read by bindings/sim/ffi.cpp.
    optional = (
        (_Flag.THRESHOLD, interface, jnp.float32),
        (_Flag.DIFFUSIVITY, diffusivity, jnp.float32),
        (_Flag.RESERVED, reserved, jnp.bool_),
        (_Flag.ACTIVE_BLOCKS, active_blocks, jnp.bool_),
        (_Flag.CHANGED, changed, jnp.bool_),
        (_Flag.RELOAD, reload, jnp.bool_),
    )
    cells, flags, inputs = _prepare_inputs(
        cells, key, start, rate_tick, rates, ops, direct, projection, column, saturation, optional
    )
    dynamic = isinstance(rates, jax.Array)
    static_rates = (1,) * len(ops) if dynamic or rates is None else rates
    options = (
        len(chem.names),
        chem.names.index("air") if "air" in chem.names else 0,
        chem.chance.shape[-1],
        chem.emit_product.shape[-1],
        flags,
        count,
        -1 if residue is None or dynamic else residue,
        len(ops),
        iterations,
        int(paths),
        *ops,
        *static_rates,
    )
    fields, tree = jax.tree.flatten(cells)
    tables = tuple(getattr(chem, name) for name in _tables)

    def execute(state, controls, chemistry, pressure_batches=None):
        if projection is not None and pressure_batches:
            # A direct solve has no later transport. Only its prepared arrays affect its batch shape.
            first, _ = pressure_batches
            pressure_batches = first, first
        return _execute(state, controls, chemistry, options, pressure_batches)

    # The first pressure solve reads the input world before random choices can make its replicas diverge.
    # A scan batches its carry from the outset. A mapped cond also batches every branch input.
    def shared_pressure(state, controls, catalog):
        if projection is not None:
            return not any(state) and not any(controls)
        mapped = jax.tree.unflatten(tree, state)
        if scan or mapped.material or mapped.temp or mapped.velocity_m_s or mapped.pressure_pa:
            return False
        if any(catalog[_tables.index(name)] for name in ("state", "density", "viscosity", "tick_s", "cell_size_m")):
            return False
        return _shares_first_solve(ops, static_rates, controls, dynamic, residue, select_rates)

    track = (projection is not None or Operation.FLOW in ops) and jax.default_backend() == "cpu"
    return jax.tree.unflatten(
        tree, _batched_call(tuple(fields), inputs, tables, execute, shared_pressure if track else None)
    )


if path := os.environ.get("SIM_LIBRARY"):
    register(path)
elif (packaged := find_spec("sim.libenn_physics")) and packaged.origin:
    # An editable installation keeps the shared library outside this source directory.
    register(packaged.origin)
