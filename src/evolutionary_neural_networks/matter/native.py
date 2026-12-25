"""Python side of the Rust CPU physics in `matter/rust/`: build, load, and call it from JAX code.

- `run_native_ticks` works eagerly and under `jax.jit`, `vmap`, and `scan`. A batch of worlds is one Rust call, which
  splits the worlds over the CPU cores.
- The Rust passes give the same cells as the JAX passes, bit for bit, and skip cells that a pass cannot change
  (ADR 0019).
- The library is a local build output. `python -m evolutionary_neural_networks.matter.native` builds it with Cargo.
"""

import ctypes
import os
import subprocess
import sys
from functools import cache, partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .cells import Cells, FluidCells
from .chemistry import Chemistry

CRATE_DIR = Path(__file__).resolve().parent / "rust"
_LIBRARY_NAMES = {"darwin": "libmatter_physics.dylib", "win32": "matter_physics.dll"}
LIBRARY = CRATE_DIR / "target" / "release" / _LIBRARY_NAMES.get(sys.platform, "libmatter_physics.so")

# `Chem::unpack` in rust/src/chem.rs reads the tables in this order.
INT_TABLES = (
    "state",
    "span",
    "break_into",
    "unsupported",
    "high_into",
    "low_into",
    "burn_ticks",
    "burn_into",
    "conducts",
    "charged_into",
    "max_age",
    "age_into",
    "water_source",
    "empty",
    "prod_a",
    "prod_b",
    "charged_req",
    "burning_req",
    "emit_product",
    "emit_dir",
    "emit_need",
    "emit_need_below",
)
FLOAT_TABLES = (
    "density",
    "viscosity",
    "start_temp",
    "heat_capacity",
    "transparency",
    "diffusivity",
    "temp_high",
    "temp_low",
    "flammability",
    "burn_heat",
    "odor",
    "water_capacity",
    "evap_rate",
    "spread_chance",
    "moisture_pair_g",
    "chance",
    "temp_lo",
    "temp_hi",
    "emit_chance",
    "emit_min_light",
    "emit_need_moisture_below",
    "emit_consume_moisture_below",
    "emit_temp_lo",
    "emit_temp_hi",
    "tick_s",
    "cell_size_m",
    "heat_speedup",
    "geo_temp",
    "sky_temp",
)
CELL_FIELDS = ("material", "temp", "charge", "burn", "age", "light", "odor", "sound", "dig_progress", "moisture")
FLOW_FIELDS = ("pressure_pa", "velocity_m_s", "displacement", "exchange_m_s", "exchange_displacement")
_FIELD_DTYPES = {
    **dict.fromkeys(("material", "burn", "age", "dig_progress", "moisture"), jnp.uint8),
    **dict.fromkeys(("temp", "light", "odor", "sound"), jnp.bfloat16),
    **dict.fromkeys(FLOW_FIELDS, jnp.float32),
    "charge": jnp.int8,
}
# The other fields have the 3 grid axes. These two have one more axis in front, for the face direction.
_FACE_VECTORS = ("velocity_m_s", "displacement")


class _Batch(ctypes.Structure):
    """The `Batch` struct of rust/src/ffi.rs."""

    _fields_ = [
        *((name, ctypes.c_size_t) for name in ("worlds", "nx", "ny", "nz")),
        *((name, ctypes.c_void_p) for name in (*CELL_FIELDS, *FLOW_FIELDS, "keys", "start_ticks", "rate_ticks")),
        ("ticks", ctypes.c_int32),
        ("passes", ctypes.c_void_p),
        ("rates", ctypes.c_void_p),
        ("pass_count", ctypes.c_size_t),
        ("materials", ctypes.c_size_t),
        ("ints", ctypes.c_void_p),
        ("int_count", ctypes.c_size_t),
        ("floats", ctypes.c_void_p),
        ("float_count", ctypes.c_size_t),
        ("threads", ctypes.c_size_t),
    ]


def build_library() -> Path:
    """Compile the Rust crate for the CPU of this computer and return the library path."""
    env = {**os.environ, "RUSTFLAGS": os.environ.get("RUSTFLAGS", "-C target-cpu=native")}
    subprocess.run(["cargo", "build", "--release", "--locked"], cwd=CRATE_DIR, env=env, check=True)
    return LIBRARY


def is_available() -> bool:
    """Return whether this process can run the Rust physics: a built library and JAX on the CPU."""
    return LIBRARY.exists() and jax.default_backend() == "cpu"


@cache
def _entry_point():
    if not LIBRARY.exists():
        raise RuntimeError(
            f"The Rust physics library is not built ({LIBRARY}). Install Rust (https://rustup.rs), then run "
            "python -m evolutionary_neural_networks.matter.native"
        )
    function = ctypes.CDLL(str(LIBRARY)).matter_run_ticks
    function.argtypes, function.restype = [ctypes.POINTER(_Batch)], ctypes.c_int32
    return function


def _pack(chem: Chemistry, names: tuple[str, ...], dtype) -> jax.Array:
    return jnp.concatenate([jnp.ravel(getattr(chem, name)).astype(dtype) for name in names])


def _flat_worlds(value, batch: tuple[int, ...], core_ndim: int) -> np.ndarray:
    """Return a writable C-ordered copy with one leading world axis."""
    array = np.asarray(value)
    core = array.shape[array.ndim - core_ndim :]
    return np.array(np.broadcast_to(array, (*batch, *core)), order="C").reshape(-1, *core)


def _first(value, core_ndim: int) -> np.ndarray:
    """Drop the batch axes of a value that every world shares."""
    array = np.asarray(value)
    if any(size != 1 for size in array.shape[: array.ndim - core_ndim]):
        raise ValueError("the Rust physics needs one chemistry and one schedule for all worlds of a batch")
    return np.ascontiguousarray(array.reshape(array.shape[array.ndim - core_ndim :]))


def _call(
    passes: tuple[int, ...], materials: int, cells: dict, tables: tuple, key, start_tick, rate_tick, ticks, rates
):
    """Run the Rust ticks on NumPy arrays and return the new fields with the batch axes of the inputs."""
    material = np.asarray(cells["material"])
    leading = [material.shape[:-3], np.shape(key)[:-1], np.shape(start_tick), np.shape(rate_tick)]
    batch = np.broadcast_shapes(*leading)
    fields = {name: _flat_worlds(value, batch, 3 + (name in _FACE_VECTORS)) for name, value in cells.items()}
    keys = _flat_worlds(key, batch, 1).astype(np.uint32)
    starts, scheds = (_flat_worlds(value, batch, 0).astype(np.int32) for value in (start_tick, rate_tick))
    ints, floats = (_first(table, 1) for table in tables)
    pass_ids, rate_values = np.asarray(passes, np.int32), _first(rates, 1).astype(np.int32)
    worlds, nx, ny, nz = fields["material"].shape
    request = _Batch(
        worlds=worlds,
        nx=nx,
        ny=ny,
        nz=nz,
        **{name: array.ctypes.data for name, array in fields.items()},
        keys=keys.ctypes.data,
        start_ticks=starts.ctypes.data,
        rate_ticks=scheds.ctypes.data,
        ticks=int(_first(ticks, 0).item()),
        passes=pass_ids.ctypes.data,
        rates=rate_values.ctypes.data,
        pass_count=len(pass_ids),
        materials=materials,
        ints=ints.ctypes.data,
        int_count=ints.size,
        floats=floats.ctypes.data,
        float_count=floats.size,
        threads=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1,
    )
    code = _entry_point()(ctypes.byref(request))
    if code != 0:
        raise RuntimeError(f"The Rust physics failed with code {code} (rust/src/ffi.rs lists the codes)")
    return {name: array.reshape(*batch, *array.shape[1:]) for name, array in fields.items()}


def run_native_ticks(cells: Cells, chem: Chemistry, key, start_tick, n_ticks, passes, rates, rate_tick) -> Cells:
    """Run `n_ticks` physics ticks in Rust and return the new cells.

    `passes` holds one index into the Rust `PASSES` array for each pass, and `rates` one integer of at least 1.
    The schedule rules are those of `matter.step.run_tick`. The chemistry, `n_ticks`, and `rates` must be the same
    for every world of a `vmap` batch.
    """
    if not jax.config.jax_threefry_partitionable or not jax.config.jax_legacy_random_uniform:
        raise RuntimeError("the Rust physics copies the default JAX random streams; restore the default JAX settings")
    if jax.default_backend() != "cpu":
        raise RuntimeError("the Rust physics runs on the CPU only; set JAX_PLATFORMS=cpu")
    _entry_point()
    names = CELL_FIELDS + FLOW_FIELDS if isinstance(cells, FluidCells) else CELL_FIELDS
    fields = {name: getattr(cells, name) for name in names if getattr(cells, name) is not None}
    wrong = [name for name, value in fields.items() if value.dtype != _FIELD_DTYPES[name]]
    if wrong:
        raise TypeError(f"the Rust physics cannot read the dtype of {wrong}")
    raw = {
        name: jax.lax.bitcast_convert_type(value, jnp.uint16) if value.dtype == jnp.bfloat16 else value
        for name, value in fields.items()
    }
    result = jax.pure_callback(
        partial(_call, tuple(int(index) for index in passes), len(chem.names)),
        raw,
        raw,
        (_pack(chem, INT_TABLES, jnp.int32), _pack(chem, FLOAT_TABLES, jnp.float32)),
        jax.random.key_data(key) if jnp.issubdtype(key.dtype, jax.dtypes.prng_key) else key,
        jnp.asarray(start_tick, jnp.int32),
        jnp.asarray(rate_tick, jnp.int32),
        jnp.asarray(n_ticks, jnp.int32),
        jnp.asarray(rates, jnp.int32),
        vmap_method="expand_dims",
    )
    return cells.replace(
        **{
            name: jax.lax.bitcast_convert_type(value, jnp.bfloat16) if fields[name].dtype == jnp.bfloat16 else value
            for name, value in result.items()
        }
    )


if __name__ == "__main__":
    print(build_library())
