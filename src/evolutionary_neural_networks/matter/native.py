"""Python side of the Rust CPU physics in `matter/rust/`: build, load, and call it from JAX code.

- `run_native_ticks` works eagerly and under `jax.jit`, `vmap`, and `scan`. A batch of worlds is one Rust call, which
  splits the worlds over the CPU cores.
- The Rust passes give the same cells as the JAX passes, bit for bit, and skip cells that a pass cannot change
  (ADR 0019).
- The library is a local build output. `python -m evolutionary_neural_networks.matter.native` builds it with Cargo.
"""

import ctypes
import hashlib
import os
import subprocess
import sys
from functools import cache
from pathlib import Path

import jax
import jax.numpy as jnp

from .cells import Cells
from .chemistry import Chemistry

CRATE_DIR = Path(__file__).resolve().parent / "rust"
_LIBRARY_NAMES = {"darwin": "libmatter_physics.dylib", "win32": "matter_physics.dll"}
LIBRARY = CRATE_DIR / "target" / "release" / _LIBRARY_NAMES.get(sys.platform, "libmatter_physics.so")
_SOURCE_HASH = LIBRARY.with_name("matter_physics.sha256")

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


def _source_hash() -> str:
    """Return one hash of the files that Cargo compiles."""
    files = [CRATE_DIR / "Cargo.toml", CRATE_DIR / "Cargo.lock", *sorted((CRATE_DIR / "src").rglob("*.rs"))]
    return hashlib.sha256(b"".join(file.read_bytes() for file in files)).hexdigest()


def _is_built() -> bool:
    """Return whether the library exists and comes from the current source files."""
    return LIBRARY.exists() and _SOURCE_HASH.exists() and _SOURCE_HASH.read_text() == _source_hash()


def build_library() -> Path:
    """Compile the Rust crate for the CPU of this computer and return the library path."""
    env = {**os.environ, "RUSTFLAGS": os.environ.get("RUSTFLAGS", "-C target-cpu=native")}
    subprocess.run(["cargo", "build", "--release", "--locked"], cwd=CRATE_DIR, env=env, check=True)
    _SOURCE_HASH.write_text(_source_hash())
    return LIBRARY


def is_available() -> bool:
    """Return whether this process can run the Rust physics: an up-to-date library and JAX on the CPU."""
    return _is_built() and jax.default_backend() == "cpu"


@cache
def _register(name: str) -> None:
    if not _is_built():
        raise RuntimeError(
            f"The Rust physics library is missing or older than its source files ({LIBRARY}). "
            "Install Rust (https://rustup.rs), then run python -m evolutionary_neural_networks.matter.native"
        )
    handler = getattr(ctypes.CDLL(str(LIBRARY)), name)
    jax.ffi.register_ffi_target(name, jax.ffi.pycapsule(handler), platform="cpu")


def call_library(name: str, outputs, *inputs):
    """Call one handler of rust/src/ffi.rs and return arrays with the shapes and dtypes of `outputs`.

    XLA passes its arrays to Rust without a copy. Under `vmap`, an input that all worlds share gets batch axes of
    size 1.
    """
    if jax.default_backend() != "cpu":
        raise RuntimeError("the Rust physics runs on the CPU only; set JAX_PLATFORMS=cpu")
    _register(name)
    shapes = jax.tree.map(lambda value: jax.ShapeDtypeStruct(value.shape, value.dtype), outputs)
    return jax.ffi.ffi_call(name, shapes, vmap_method="expand_dims")(*inputs)


def _pack(chem: Chemistry, names: tuple[str, ...], dtype) -> jax.Array:
    return jnp.concatenate([jnp.ravel(getattr(chem, name)).astype(dtype) for name in names])


def run_native_ticks(cells: Cells, chem: Chemistry, key, start_tick, n_ticks, passes, rates, rate_tick) -> Cells:
    """Run `n_ticks` physics ticks in Rust and return the new cells.

    `passes` holds one index into the Rust `PASSES` array for each pass, and `rates` one integer of at least 1.
    The schedule rules are those of `matter.step.run_tick`. The chemistry, `n_ticks`, and `rates` must be the same
    for every world of a `vmap` batch.
    """
    if not jax.config.jax_threefry_partitionable or not jax.config.jax_legacy_random_uniform:
        raise RuntimeError("the Rust physics copies the default JAX random streams; restore the default JAX settings")
    key = jax.random.key_data(key) if jnp.issubdtype(key.dtype, jax.dtypes.prng_key) else key
    if key.shape != (2,):
        raise ValueError("the Rust physics needs a threefry2x32 key")
    fields = {name: getattr(cells, name, None) for name in CELL_FIELDS + FLOW_FIELDS}
    wrong = [name for name, value in fields.items() if value is not None and value.dtype != _FIELD_DTYPES[name]]
    if wrong:
        raise TypeError(f"the Rust physics cannot read the dtype of {wrong}")
    # Rust reads a field with zero cells as a field that the world does not have.
    arrays = [
        jnp.zeros((0,) * (3 + (name in _FACE_VECTORS)), _FIELD_DTYPES[name]) if value is None else value
        for name, value in fields.items()
    ]
    result = call_library(
        "matter_run_ticks",
        arrays,
        *arrays,
        _pack(chem, INT_TABLES, jnp.int32),
        _pack(chem, FLOAT_TABLES, jnp.float32),
        key,
        jnp.asarray(start_tick, jnp.int32),
        jnp.asarray(rate_tick, jnp.int32),
        jnp.asarray(n_ticks, jnp.int32),
        jnp.int32(len(chem.names)),
        jnp.asarray(passes, jnp.int32),
        jnp.asarray(rates, jnp.int32),
    )
    return cells.replace(
        **{name: after for (name, before), after in zip(fields.items(), result, strict=True) if before is not None}
    )


if __name__ == "__main__":
    print(build_library())
