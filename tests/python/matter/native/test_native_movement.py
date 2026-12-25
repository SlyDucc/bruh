"""The Rust move and support passes give the JAX cells bit for bit."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _native_helpers import assert_same_cells, native_pass, random_cells

from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.schema.base import LIQUID
from evolutionary_neural_networks.matter.step import DEFAULT_PASSES

pytestmark = pytest.mark.xdist_group("native")

MOVE, SUPPORT = 0, 1
GRID = Config(12, 8, 16)
# Side lengths above 64 need a second bit word along z, and heights above 32 take the plain JAX support pass.
TALL, WIDE = Config(6, 36, 8), Config(6, 8, 70)
KEY = jax.random.PRNGKey(5)


@pytest.fixture(scope="module")
def reference(chem):
    """Return the compiled JAX pass, with the key, phase, and dig reset of `run_tick`. Neither pass rounds."""

    def run(index, cells, tick):
        after = DEFAULT_PASSES[index](cells, chem, jax.random.fold_in(KEY, tick * 16), tick % 8)
        return after.clear_changed_sites(cells.material)

    return jax.jit(run, static_argnums=0)


def check(index, cells, chem, reference, tick, note) -> int:
    """Compare one pass and return how many cells it changed."""
    actual = native_pass(index, cells, chem, KEY, tick)
    assert_same_cells(actual, reference(index, cells, jnp.int32(tick)), note)
    return int(np.sum(np.asarray(actual.material) != np.asarray(cells.material)))


def open_shell(cells, chem, seed):
    """Replace the shell with loose matter, so that blocks at the wrap edge would swap without their gate."""
    material = np.array(cells.material)
    shell = np.ones(material.shape, bool)
    shell[1:-1, 1:-1, 1:-1] = False
    material[shell] = np.random.default_rng(seed).integers(0, len(chem.names), shell.sum())
    return cells.replace(material=jnp.asarray(material, jnp.uint8))


@pytest.mark.parametrize("kind", ["dense", "patchy", "no shell"])
def test_move_matches_in_every_phase(chem, reference, kind):
    cells = random_cells(chem, GRID, 1, patchy=kind == "patchy")
    if kind == "no shell":
        cells = open_shell(cells, chem, 1)
    changed = [check(MOVE, cells, chem, reference, tick, f"{kind} tick={tick}") for tick in range(8)]
    assert sum(changed) > 400 and min(changed[1:]) > 0, "aligned patches settle only the blocks of phase 0"


def test_liquids_look_for_a_drop_like_jax(chem, reference):
    """Films of three liquids lie on stone floors with a few holes, some of them farther away than a liquid can see."""
    grid = Config(24, 12, 28)
    cells = random_cells(chem, grid, 4)
    rng = np.random.default_rng(4)
    material = np.full(cells.material.shape, chem.names.index("air"), np.uint8)
    liquids = np.flatnonzero(np.asarray(chem.state) == LIQUID)
    for y in range(1, 11, 3):
        material[:, y] = chem.names.index("rock")
        for _ in range(3):
            material[rng.integers(1, 23), y, rng.integers(1, 27)] = rng.choice([chem.names.index("air"), *liquids])
        film = rng.random((24, 28)) < 0.8
        material[:, y + 1] = np.where(film, rng.choice(liquids, (24, 28)), material[:, y + 1])
    cells = cells.replace(material=jnp.asarray(material))
    moved = [check(MOVE, cells, chem, reference, tick, f"film tick={tick}") for tick in range(8)]
    assert min(moved) > 10


def test_a_liquid_sees_a_drop_as_far_away_as_in_jax(chem, reference):
    """Each row along z holds one water cell on a stone floor, 1 to 12 cells away from a hole."""
    cells = random_cells(chem, Config(14, 8, 16), 4)
    names = {name: chem.names.index(name) for name in ("air", "rock", "water")}
    material = np.full(cells.material.shape, names["air"], np.uint8)
    material[:, :3] = names["rock"]
    # Walls keep each drop inside its row.
    material[::2] = names["rock"]
    for x, distance in zip(range(1, 14, 2), (1, 4, 7, 8, 9, 10, 12), strict=True):
        material[x, 1:3, 14] = names["air"]
        material[x, 3, 14 - distance] = names["water"]
    rules = chem.replace(spread_chance=jnp.ones_like(chem.spread_chance))
    cells = cells.replace(material=jnp.asarray(material))
    left = set()
    for tick in range(8):
        actual = native_pass(MOVE, cells, rules, KEY, tick)
        expected = DEFAULT_PASSES[MOVE](cells, rules, jax.random.fold_in(KEY, tick * 16), tick % 8)
        assert_same_cells(actual, expected.clear_changed_sites(cells.material), f"tick={tick}")
        left |= set(np.argwhere(np.asarray(actual.material != cells.material))[:, 0].tolist())
    assert left == {1, 3, 5, 7}, "a drop is in reach up to 8 cells away"


def test_move_matches_in_warm_air(chem, reference):
    """Blocks of one gas move no material, only heat, and temperatures close together can share one density."""
    cells = random_cells(chem, GRID, 2)
    rng = np.random.default_rng(2)
    temp = np.where(rng.random(cells.temp.shape) < 0.5, rng.uniform(-1e-4, 1e-4, cells.temp.shape), 20)
    air = jnp.full_like(cells.material, chem.names.index("air"))
    cells = cells.replace(material=air, temp=jnp.asarray(temp, jnp.float32).astype(jnp.bfloat16))
    for tick in range(8):
        check(MOVE, cells, chem, reference, tick, f"air tick={tick}")
    assert np.any(np.asarray(native_pass(MOVE, cells, chem, KEY, 0).temp != cells.temp))


@pytest.mark.parametrize("grid", [GRID, TALL, WIDE], ids=["low", "tall", "wide"])
def test_support_matches_on_random_cells(chem, reference, grid):
    for seed in range(4):
        cells = random_cells(chem, grid, seed, patchy=seed % 2 == 1)
        assert check(SUPPORT, cells, chem, reference, 0, f"{grid} seed={seed}") > 10


@pytest.mark.parametrize("grid", [GRID, TALL, WIDE], ids=["low", "tall", "wide"])
def test_support_matches_on_overhangs(chem, reference, grid):
    """Beams of every solid reach out from a pillar over air and water, past every span, and blocks float in runs.

    The second scene has no shell, so solids also stand right above fluid in the floor.
    """
    cells = random_cells(chem, grid, 3)
    rng = np.random.default_rng(3)
    solids = np.flatnonzero((np.asarray(chem.state) == 0) & (np.arange(len(chem.names)) != chem.names.index("bedrock")))
    for name in ("air", "water"):
        material = np.array(cells.material)
        material[1:-1, 1:-1, 1:-1] = chem.names.index(name)
        floating = rng.random(material.shape) < 0.35
        floating[:, :, 1:4] = False
        shell = np.asarray(cells.material) == chem.names.index("bedrock")
        material = np.where(floating & ~shell, rng.choice(solids, material.shape), material)
        # In the wide grid, one beam crosses from each bit word into the other.
        for x, z in ((2, -5), (4, -8)):
            material[x, 1:-2, z - 3 : z + 4] = chem.names.index(name)
            material[x, 3::3, z - 3 : z + 4] = chem.names.index("rock")
            material[x, 1:-2, z] = chem.names.index("rock")
        scene = cells.replace(material=jnp.asarray(material, jnp.uint8))
        if name == "water":
            scene = open_shell(scene, chem, 3)
        assert check(SUPPORT, scene, chem, reference, 0, name) > 10
