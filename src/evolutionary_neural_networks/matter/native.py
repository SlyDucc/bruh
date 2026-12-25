"""Python side of the Rust CPU world in `matter/rust/`: build, load, and call it from JAX code.

- `call_library` works eagerly and under `jax.jit`, `vmap`, and `scan`. A batch of worlds is one Rust call, which splits
  the worlds over the CPU cores. `world/native_step.py` and `agents/native_sight.py` use it.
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
from matter_physics.cells import Cells
from matter_physics.chemistry import Chemistry

CRATE_DIR = Path(__file__).resolve().parent / "rust"
_LIBRARY_NAMES = {"darwin": "libmatter_rust.dylib", "win32": "matter_rust.dll"}
LIBRARY = CRATE_DIR / "target" / "release" / _LIBRARY_NAMES.get(sys.platform, "libmatter_rust.so")
_SOURCE_HASH = LIBRARY.with_name("matter_rust.sha256")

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


def _runs_on_cpu() -> bool:
    """Return whether JAX places new work on the CPU. `jax.default_device` overrules the default backend."""
    device = jax.config.jax_default_device
    return (jax.default_backend() if device is None else getattr(device, "platform", device)) == "cpu"


def is_available() -> bool:
    """Return whether this process can run the Rust physics: an up-to-date library and JAX on the CPU."""
    return _is_built() and _runs_on_cpu()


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
    """Call one handler of rust/src/ffi/ and return arrays with the shapes and dtypes of the pytree `outputs`.

    XLA passes its arrays to Rust without a copy. Under `vmap`, an input that all worlds share gets batch axes of
    size 1.
    """
    if not _runs_on_cpu():
        raise RuntimeError(
            "the Rust world runs on the CPU, and only Stage 1 keeps its brains on another device; set JAX_PLATFORMS=cpu"
        )
    _register(name)
    leaves, structure = jax.tree.flatten(outputs)
    shapes = [jax.ShapeDtypeStruct(value.shape, value.dtype) for value in leaves]
    return structure.unflatten(jax.ffi.ffi_call(name, shapes, vmap_method="expand_dims")(*inputs))


def _pack(chem: Chemistry, names: tuple[str, ...], dtype) -> jax.Array:
    return jnp.concatenate([jnp.ravel(getattr(chem, name)).astype(dtype) for name in names])


def optional_array(value, rank: int, dtype) -> jax.Array:
    """Return `value`, or an array with no elements, which Rust reads as a field that the world does not have."""
    return jnp.zeros((0,) * rank, dtype) if value is None else value


def cell_inputs(cells: Cells) -> list[jax.Array]:
    """Return every cell field in the order of `Fields` in rust/src/ffi/mod.rs."""
    fields = {name: getattr(cells, name, None) for name in CELL_FIELDS + FLOW_FIELDS}
    wrong = [name for name, value in fields.items() if value is not None and value.dtype != _FIELD_DTYPES[name]]
    if wrong:
        raise TypeError(f"the Rust physics cannot read the dtype of {wrong}")
    return [optional_array(value, 3 + (name in _FACE_VECTORS), _FIELD_DTYPES[name]) for name, value in fields.items()]


def replace_fields(tree, names: tuple[str, ...], values):
    """Return `tree` with new values for the named fields that it has."""
    return tree.replace(
        **{name: value for name, value in zip(names, values, strict=True) if getattr(tree, name, None) is not None}
    )


def chem_inputs(chem: Chemistry) -> tuple[jax.Array, ...]:
    """Return the chemistry tables that the physics reads. They must be the same for every world of a batch."""
    return _pack(chem, INT_TABLES, jnp.int32), _pack(chem, FLOAT_TABLES, jnp.float32), jnp.int32(len(chem.names))


def plan_inputs(start_tick, rate_tick, n_ticks, passes, rates) -> tuple[jax.Array, ...]:
    """Return the schedule in the order of `Plan` in rust/src/ffi/mod.rs."""
    return tuple(jnp.asarray(value, jnp.int32) for value in (start_tick, rate_tick, n_ticks, passes, rates))


def key_words(key) -> jax.Array:
    """Return the two words of a threefry key, and refuse random streams that Rust does not copy."""
    if not jax.config.jax_threefry_partitionable or not jax.config.jax_legacy_random_uniform:
        raise RuntimeError("the Rust physics copies the default JAX random streams; restore the default JAX settings")
    key = jax.random.key_data(key) if jnp.issubdtype(key.dtype, jax.dtypes.prng_key) else key
    if key.shape != (2,):
        raise ValueError("the Rust physics needs a threefry2x32 key")
    return key


def run_native_ticks(cells: Cells, chem: Chemistry, key, start_tick, n_ticks, passes, rates, rate_tick) -> Cells:
    """Run `n_ticks` physics ticks in Rust and return the new cells.

    `passes` holds one index into the Rust `PASSES` array for each pass, and `rates` one integer of at least 1.
    The schedule rules are those of `matter.step.run_tick`. The chemistry, `n_ticks`, and `rates` must be the same
    for every world of a `vmap` batch.
    """
    arrays, words = cell_inputs(cells), key_words(key)
    plan = plan_inputs(start_tick, rate_tick, n_ticks, passes, rates)
    result = call_library("matter_run_ticks", arrays, *arrays, *chem_inputs(chem), *plan, words)
    return replace_fields(cells, CELL_FIELDS + FLOW_FIELDS, result)


if __name__ == "__main__":
    print(build_library())
