"""Scenes and comparisons for the Rust physics against the JAX passes."""

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.cells import Cells, Config
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.native import CELL_FIELDS, run_native_ticks
from evolutionary_neural_networks.matter.step import DEFAULT_PASSES


def random_cells(chem: Chemistry, grid: Config, seed: int, *, patchy: bool = False) -> Cells:
    """Return cells with every field random, inside a bedrock shell.

    `patchy` draws 4x4x4 patches of one material and one temperature, so that a pass finds both settled and active
    regions.
    """
    rng = np.random.default_rng(seed)
    shape = (grid.size_x, grid.size_y, grid.size_z)
    coarse = tuple(-(-size // 4) for size in shape)

    def draw(sample):
        if not patchy:
            return sample(shape)
        values = sample(coarse)
        for axis in range(3):
            values = np.repeat(values, 4, axis=axis)
        return values[: shape[0], : shape[1], : shape[2]]

    material = draw(lambda size: rng.integers(0, len(chem.names), size)).astype(np.uint8)
    shell = np.ones(shape, bool)
    shell[1:-1, 1:-1, 1:-1] = False
    material[shell] = chem.names.index("bedrock")
    start = np.asarray(chem.start_temp)[material]
    temp = np.where(draw(rng.random) < 0.5, start, draw(lambda size: rng.uniform(-40, 700, size)))
    half = tuple(size // 2 for size in shape)

    def sparse(chance, low, high, dtype):
        return np.where(draw(rng.random) < chance, draw(lambda size: rng.integers(low, high, size)), 0).astype(dtype)

    return Cells(
        material=jnp.asarray(material),
        temp=jnp.asarray(temp, jnp.float32).astype(jnp.bfloat16),
        charge=jnp.asarray(sparse(0.3, -127, 128, np.int8)),
        burn=jnp.asarray(sparse(0.3, 1, 256, np.uint8)),
        age=jnp.asarray(sparse(0.7, 0, 256, np.uint8)),
        light=jnp.asarray(rng.random(shape), jnp.bfloat16),
        odor=jnp.asarray(rng.random(half) * (rng.random(half) < 0.5), jnp.bfloat16),
        sound=jnp.asarray(rng.random(half) * (rng.random(half) < 0.5), jnp.bfloat16),
        dig_progress=jnp.asarray(sparse(0.3, 0, 9, np.uint8)),
        moisture=jnp.asarray(sparse(0.7, 0, 256, np.uint8)),
    )


def rust_ticks(cells: Cells, chem: Chemistry, key, start_tick, n_ticks, rates=None, rate_tick=None) -> Cells:
    """Run `run_ticks` with `DEFAULT_PASSES` in Rust."""
    indices = tuple(range(len(DEFAULT_PASSES)))
    rates = (1,) * len(indices) if rates is None else rates
    rate_tick = start_tick if rate_tick is None else rate_tick
    return run_native_ticks(cells, chem, key, start_tick, n_ticks, indices, rates, rate_tick)


def native_pass(index: int, cells: Cells, chem: Chemistry, key, tick: int) -> Cells:
    """Run one Rust pass for one tick. `reference_pass` with the same arguments must give the same cells."""
    return run_native_ticks(cells, chem, key, tick, 1, (index,), (1,), tick)


def reference_pass(index: int, cells: Cells, chem: Chemistry, key, tick: int) -> Cells:
    """Run one JAX pass eagerly with the key, phase, and dig reset that `run_tick` uses."""
    after = DEFAULT_PASSES[index](cells, chem, jax.random.fold_in(key, tick * 16), jnp.int32(tick % 8))
    return after.clear_changed_sites(cells.material)


def assert_same_cells(actual: Cells, expected: Cells, note: str = "") -> None:
    """Compare every field bit for bit and name the first cell that differs."""
    for name in CELL_FIELDS:
        got, want = getattr(actual, name), getattr(expected, name)
        if want is None:
            assert got is None, f"{note} {name}"
            continue
        a, b = (
            np.asarray(value.astype(jnp.float32) if value.dtype == jnp.bfloat16 else value) for value in (got, want)
        )
        assert a.dtype == b.dtype and a.shape == b.shape, f"{note} {name}: {a.dtype}{a.shape} != {b.dtype}{b.shape}"
        wrong = np.argwhere(~((a == b) | ((a != a) & (b != b))))
        assert not len(wrong), (
            f"{note} field={name} differing_cells={len(wrong)} first={tuple(wrong[0].tolist())} "
            f"got={a[tuple(wrong[0])]} want={b[tuple(wrong[0])]}"
        )
