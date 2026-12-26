"""Check each physics pass and compare scheduled ticks with separately dispatched passes (ADR 0019)."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from _sim_replay import SPLIT_PASSES

from evolutionary_neural_networks.matter.cells import Cells
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.step import DEFAULT_PASSES, Pass, run_tick
from sim import native


def _bits(array: jax.Array) -> np.ndarray:
    """Return an array as comparable bits: floats become canonical-NaN float32 viewed as uint32."""
    host = np.asarray(array)
    if host.dtype.kind == "f" or host.dtype.name == "bfloat16":
        wide = host.astype(np.float32)
        wide = np.where(np.isnan(wide), np.float32("nan"), wide)
        return wide.view(np.uint32)
    return host


def first_difference(got: Cells, want: Cells) -> tuple[str, int, tuple[int, ...]] | None:
    """Return `(field, differing_count, first_coordinate)` for the first differing field, or None if equal."""
    for field in dataclasses.fields(Cells):
        a, b = _bits(getattr(got, field.name)), _bits(getattr(want, field.name))
        if a.shape != b.shape:
            return field.name, max(a.size, b.size), ()
        if not np.array_equal(a, b):
            diff = np.argwhere(a != b)
            return field.name, len(diff), tuple(int(i) for i in diff[0])
    return None


def _check(got: Cells, want: Cells, scene: str, tick: int, phase: int, label: str) -> None:
    """Raise AssertionError naming scene, tick, phase, and field when `got` differs from `want`."""
    found = first_difference(got, want)
    if found is not None:
        field, count, coord = found
        raise AssertionError(
            f"{label} differs from reference: scene={scene} tick={tick} phase={phase} field={field} "
            f"differing_cells={count} first_coordinate={coord}"
        )


def world_keys(key: jax.Array, batch: int) -> jax.Array:
    """Return the per-world keys of a batch: world `b` uses `jax.random.split(key, batch)[b]`."""
    return jax.random.split(key, batch)


_JITS: dict = {}


def _jit_pass(pass_fn: Pass, chem: Chemistry, idx: int, batched: bool, *, jax_only=False):
    """Return the jitted pass (cached, so each compiles once) with key and phase derived as `run_tick` does."""

    def one(cells: Cells, key: jax.Array, tick: jax.Array) -> Cells:
        key_i = jax.random.fold_in(key, tick * 16 + idx)
        return pass_fn(cells, chem, key_i, tick % 8)

    return _cached(("pass", pass_fn, idx), chem, one, batched, jax_only)


def _scheduled_move(chem, batched):
    """Apply one movement tick while leaving the site reset to the caller of the direct pass."""

    def one(cells, key, tick):
        moved = run_tick(cells, chem, key, tick, DEFAULT_PASSES[:1])
        return moved.replace(dig_progress=cells.dig_progress)

    return _cached(("scheduled_move",), chem, one, batched, False)


def _jit_tick(passes: tuple[Pass, ...], chem: Chemistry, batched: bool):
    """Return the jitted whole `run_tick` with the given passes (cached)."""

    def one(cells: Cells, key: jax.Array, tick: jax.Array) -> Cells:
        return run_tick(cells, chem, key, tick, passes)

    return _cached(("tick", passes), chem, one, batched, False)


def _cached(name: tuple, chem: Chemistry, one, batched: bool, jax_only: bool):
    full = (*name, id(chem), batched, jax_only)
    if full not in _JITS:
        if jax_only:
            one = native.reference()(one)
        _JITS[full] = (jax.jit(jax.vmap(one, in_axes=(0, 0, None)) if batched else one), chem)  # keeps chem alive
    return _JITS[full][0]


def _keys(key: jax.Array, cells: Cells, batched: bool) -> jax.Array:
    """Return the key to feed the jitted functions: split per world when batched."""
    return world_keys(key, cells.material.shape[0]) if batched else key


def assert_pass_matches_reference(
    candidate: Pass,
    reference: Pass,
    cells: Cells,
    chem: Chemistry,
    key: jax.Array,
    n_ticks: int = 8,
    start_tick: int = 0,
    idx: int | None = None,
    scene: str = "?",
    batched: bool = False,
) -> None:
    """Assert `candidate` equals `reference` after every tick, feeding the reference output forward.

    The key and phase follow `run_tick` for pass index `idx` (default: the reference's index in
    DEFAULT_PASSES): `fold_in(key, tick * 16 + idx)` and `tick % 8`. When `batched`, `cells` has a leading
    batch axis and world `b` uses `jax.random.split(key, B)[b]` as its step key.
    """
    if idx is None:
        idx = DEFAULT_PASSES.index(reference)
    if reference is DEFAULT_PASSES[0] and idx == 0:
        want_fn = _scheduled_move(chem, batched)
    else:
        want_fn = _jit_pass(reference, chem, idx, batched, jax_only=True)
    got_fn = _jit_pass(candidate, chem, idx, batched)
    keys = _keys(key, cells, batched)
    for tick in range(start_tick, start_tick + n_ticks):
        tick_arr = jnp.asarray(tick, jnp.int32)
        want = want_fn(cells, keys, tick_arr)
        _check(got_fn(cells, keys, tick_arr), want, scene, tick, tick % 8, f"pass {idx}")
        cells = want


def assert_ticks_match_reference(
    candidate_passes: tuple[Pass, ...],
    cells: Cells,
    chem: Chemistry,
    key: jax.Array,
    n_ticks: int = 8,
    start_tick: int = 0,
    scene: str = "?",
    batched: bool = False,
) -> None:
    """Check each scheduled tick against direct dispatch of the individual passes.

    The reference output is fed forward each tick. Batched worlds use the same key rule as the pass check.
    """
    want_fn = _jit_tick(SPLIT_PASSES, chem, batched)
    got_fn = _jit_tick(candidate_passes, chem, batched)
    keys = _keys(key, cells, batched)
    for tick in range(start_tick, start_tick + n_ticks):
        tick_arr = jnp.asarray(tick, jnp.int32)
        want = want_fn(cells, keys, tick_arr)
        _check(got_fn(cells, keys, tick_arr), want, scene, tick, tick % 8, "tick")
        cells = want
