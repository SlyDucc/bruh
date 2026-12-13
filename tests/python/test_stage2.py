"""Tests for the ADR 0013 Stage 2 forage-under-change builders and rollout."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import BrainAction, BrainObs, matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_mutator
from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.world import WorldConfig, init_world
from evolutionary_neural_networks.scenarios.stage2 import (
    build_stage2_cells,
    draw_shift_schedule,
    init_population_from_genome,
    make_stage2_rollout,
    stage2_chems,
)

pytestmark = pytest.mark.xdist_group("passes")

CATALOG_DIR = Path(__file__).resolve().parents[2] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog(CATALOG_DIR)


class _EatStepBrain:
    """Stub brain alternating stationary eat and forward steps by carry count."""

    def initialize_carry(self, key, obs=None):
        return {"n": jnp.zeros((), jnp.int32)}

    def default_params(self) -> dict:
        return {}

    def apply(self, params, carry, obs):
        eat = (carry["n"] % 2) == 0
        logits = jnp.full((13,), -0.9, jnp.float32)
        logits = logits.at[0].set(0.0).at[1].set(jnp.where(eat, 0.0, 0.9)).at[2].set(0.0)
        logits = logits.at[4].set(0.0).at[5].set(0.0).at[6].set(0.0)
        logits = logits.at[8].set(jnp.where(eat, jnp.float32(0.9), jnp.float32(-0.9)))
        return BrainAction(logits=logits), {"n": carry["n"] + 1}


def test_stage2_chems_swap_cues_and_stop_fruit_rot(chem: Chemistry) -> None:
    """Chemistries swap cue values cleanly and fruit never rots; others untouched."""
    chem_a, chem_b = stage2_chems(chem)
    fruit = chem.names.index("fruit")
    seed = chem.names.index("seed")
    for swapped in (chem_a, chem_b):
        assert int(swapped.max_age[fruit]) == 0
    assert float(chem_a.energy[fruit]) == 60.0 and float(chem_a.energy[seed]) == 0.0
    assert float(chem_a.toxicity[fruit]) == 0.0 and float(chem_a.toxicity[seed]) == 25.0
    assert float(chem_b.energy[fruit]) == 0.0 and float(chem_b.energy[seed]) == 60.0
    assert float(chem_b.toxicity[fruit]) == 25.0 and float(chem_b.toxicity[seed]) == 0.0
    others = np.ones(len(chem.names), dtype=bool)
    others[[fruit, seed]] = False
    for field in ("energy", "toxicity"):
        np.testing.assert_array_equal(
            np.asarray(getattr(chem_a, field))[others], np.asarray(getattr(chem, field))[others]
        )
        np.testing.assert_array_equal(
            np.asarray(getattr(chem_b, field))[others], np.asarray(getattr(chem, field))[others]
        )
    np.testing.assert_array_equal(np.asarray(chem_a.max_age)[others], np.asarray(chem.max_age)[others])


def test_build_stage2_cells_balanced_deterministic_with_valid_spawns(chem: Chemistry) -> None:
    """Cue counts balance, spawns sit empty on the standing row, seeds fix the layout."""
    grid = Config(20, 10, 20)
    cells, spawn = build_stage2_cells(grid, chem, seed=7, n_agents=4)
    material = np.asarray(cells.material)
    assert int((material == chem.names.index("fruit")).sum()) == 32
    assert int((material == chem.names.index("seed")).sum()) == 32
    assert spawn.shape == (4, 3)
    assert np.all(spawn[:, 1] == 3)
    assert len({tuple(row) for row in spawn.tolist()}) == 4
    air = chem.names.index("air")
    assert all(int(material[tuple(pos)]) == air for pos in spawn)
    soil = chem.names.index("soil")
    assert np.all(material[1:-1, 1:3, 1:-1] == soil)
    again, again_spawn = build_stage2_cells(grid, chem, seed=7, n_agents=4)
    np.testing.assert_array_equal(np.asarray(again.material), material)
    np.testing.assert_array_equal(again_spawn, spawn)
    other, _spawn2 = build_stage2_cells(grid, chem, seed=8, n_agents=4)
    assert not np.array_equal(np.asarray(other.material), material)


def test_build_stage2_cells_smoke_grid_default_per_cue(chem: Chemistry) -> None:
    """The 8 by 8 by 8 smoke grid clips to four cells per cue."""
    cells, _spawn = build_stage2_cells(Config(8, 8, 8), chem, seed=0, n_agents=4)
    material = np.asarray(cells.material)
    assert int((material == chem.names.index("fruit")).sum()) == 4
    assert int((material == chem.names.index("seed")).sum()) == 4


def test_draw_shift_schedule_deterministic_balanced_in_range() -> None:
    """Schedules repeat per seed, pin polarity on request, and stay in range."""
    first = draw_shift_schedule(123, steps=100)
    assert first == draw_shift_schedule(123, steps=100)
    assert draw_shift_schedule(123, steps=100, polarity=1)[0] == 1
    assert 35 <= first[1] <= 65
    polarities = {draw_shift_schedule(seed, steps=100)[0] for seed in range(20)}
    assert polarities == {0, 1}


def test_rollout_flips_valence_at_traced_shift(chem: Chemistry) -> None:
    """Eating fruit pays 60 before the shift and 0 after it, reversed by polarity.

    Mail 386 round-3 row: 8.9 s / 14 compiles (warm 2.2 s), execution
    over 4 steps x 2 worlds plus eager setup ops on the concrete
    grid. Three steps are the minimum that still exercises both
    sides of the shift at step 2 (offsets 0-1 pre, offset 2 post;
    the old fourth step only repeated a forward move and the alive
    count). The material is built in numpy (the same shell/air base
    `initial_cells` produces) and cells plus `init_world` build
    under one jit, so setup is one compile, not an eager storm.
    """
    chem_a, chem_b = stage2_chems(chem)
    # Smallest even cube keeping spawn (2, 3, 3) and fruit (3..4, 3, 3)
    # in the interior, off the bedrock shell (cells.Config needs even >= 4).
    grid = Config(6, 6, 6)
    cfg = WorldConfig(grid=grid, max_agents=1, physics_ticks=1)
    material = np.full((6, 6, 6), chem.names.index("air"), dtype=np.uint8)
    bedrock = chem.names.index("bedrock")
    material[0, :, :] = bedrock
    material[-1, :, :] = bedrock
    material[:, 0, :] = bedrock
    material[:, -1, :] = bedrock
    material[:, :, 0] = bedrock
    material[:, :, -1] = bedrock
    material[1:-1, 1:3, 1:-1] = chem.names.index("soil")
    fruit = chem.names.index("fruit")
    material[3, 3, 3] = fruit
    material[4, 3, 3] = fruit
    brain = _EatStepBrain()

    @jax.jit
    def make_state(mat):
        base = initial_cells(grid, chem)
        temp = chem.start_temp[mat].astype(jnp.bfloat16)
        cells = base.replace(material=mat, temp=temp)
        spawn = jnp.asarray([[2, 3, 3]], dtype=jnp.int32)
        return init_world(cfg, chem_a, brain, jax.random.PRNGKey(0), spawn_pos=spawn, cells=cells)

    state = make_state(jnp.asarray(material, jnp.uint8))
    states = jax.tree.map(lambda x: jnp.broadcast_to(x, (2,) + x.shape), state)
    rollout = make_stage2_rollout(chem_a, chem_b, brain, cfg, steps=3)
    # The rollout is internally jitted: one compile on the tiny grid beats
    # an eager primitive storm over 3 steps x 2 worlds.
    pre, post, alive = rollout(states, jnp.zeros((2, 1)), jnp.asarray([0, 1]), jnp.asarray([2, 2], jnp.int32))
    assert float(pre[0, 0]) == pytest.approx(60.0, abs=0.1)
    assert float(post[0, 0]) == pytest.approx(0.0, abs=0.01)
    assert float(pre[1, 0]) == pytest.approx(0.0, abs=0.01)
    assert float(post[1, 0]) == pytest.approx(60.0, abs=0.1)
    assert float(alive[0, 0]) == 3.0


def test_init_population_from_genome_keeps_slot_zero_exact() -> None:
    """Slot 0 copies the genome; mutated slots keep shapes and binary masks binary.

    Shrunk per brief 372 section 4 to a tiny jitted brain
    (`GROW_HIDDEN_MAX=4`, `GROW_INIT_CONNS=4`, `GROW_HORMONES=0`); the
    slot-0 exactness check lives here only (the duplicate in
    `test_stage3.py` was dropped). Mail 386 round-3 row: 2.4 s /
    18 compiles (warm 0.6 s); the observation is numpy-built and
    the per-leaf finite check below is numpy, so the only compile
    left is the one jitted init-plus-mutate graph.
    """
    cfg = matter_brain_config(GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=4, GROW_HORMONES=0)
    brain = GrowingBrain(cfg)
    obs = BrainObs(
        spatial=jnp.asarray(np.zeros((54, 10), dtype=np.float32)),
        scalar=jnp.asarray(np.zeros((16,), dtype=np.float32)),
        aim_features=jnp.asarray(np.zeros((10,), dtype=np.float32)),
        reward_delta=jnp.asarray(np.zeros((), dtype=np.float32)),
        born=jnp.asarray(np.zeros((), dtype=np.bool_)),
    )

    # One jitted init+mutate body (both are jit-clean by design) replaces
    # the eager storm: 246 compiles eager vs a single compile here.
    @jax.jit
    def make_population(key):
        genome = brain.init(key, brain.initialize_carry(key, None), obs)
        pop = init_population_from_genome(genome, 3, jax.random.PRNGKey(4), growing_mutator(cfg), 0.05)
        return genome, pop

    genome, pop = make_population(jax.random.PRNGKey(3))
    pop_leaves = jax.tree_util.tree_leaves_with_path(pop)
    genome_leaves = jax.tree_util.tree_leaves_with_path(genome)
    for (path, leaf), (_path2, slot_zero) in zip(pop_leaves, genome_leaves, strict=True):
        assert leaf.shape[0] == 3
        np.testing.assert_array_equal(np.asarray(leaf[0]), np.asarray(slot_zero))
        assert bool(np.all(np.isfinite(np.asarray(leaf).astype(np.float32))))
        name = "/".join(str(getattr(part, "key", part)) for part in path)
        if "mask" in name:
            assert set(np.unique(np.asarray(leaf)).tolist()) <= {0.0, 1.0}
