"""Tests for the Stage 4 step-up ledge task (brief 199, mail 201 amendment 1)."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.io import BrainAction
from evolutionary_neural_networks.matter.actions import apply_actions
from evolutionary_neural_networks.matter.bodies import Bodies, BodyConfig
from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.world import WorldConfig, init_world
from evolutionary_neural_networks.scenarios.step_up import build_step_up_cells, make_step_up_rollout, step_up_chem

CATALOG_DIR = Path(__file__).resolve().parents[2] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
GRID = Config(14, 10, 14)


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog(CATALOG_DIR)


class _ClimbBrain:
    """Stub brain: climb forward, optionally dig, then eat ahead."""

    def __init__(self, mode: str = "climb_eat"):
        self._mode = mode

    def initialize_carry(self, key, obs=None):
        return {"key": key, "step": jnp.zeros((), jnp.int32)}

    def default_params(self) -> dict:
        return {}

    def apply(self, params, carry, obs):
        step = carry["step"]
        logits = jnp.zeros((13,), jnp.float32)
        climb = (step < 12) | (self._mode == "climb_only")
        if self._mode == "dig":
            logits = logits.at[11].set(0.9)
        else:
            logits = logits.at[1].set(0.9)
            logits = logits.at[3].set(jnp.where(climb, 0.9, 0.0))
            logits = logits.at[8].set(jnp.where(climb, 0.0, 0.9))
        return BrainAction(logits=logits), {"key": carry["key"], "step": step + 1}


def _ledge_x(meta) -> int:
    """Return the canonical ledge column from a side-0 plateau mask."""
    return int(np.argwhere(meta["plateau_mask"])[:, 0].min())


def test_build_step_up_cells_layout(chem: Chemistry) -> None:
    """All sides and heights keep apron/lip air, orchard up, bricks near."""
    fruit = chem.names.index("fruit")
    brick = chem.names.index("brick")
    air = chem.names.index("air")
    for ledge_height in (2, 3):
        for side in range(4):
            cells, spawn, meta = build_step_up_cells(GRID, chem, seed=7100 + side, side=side, ledge_height=ledge_height)
            material = np.array(cells.material)
            top_y = meta["top_y"]
            assert top_y == 3 + ledge_height
            assert int((material == fruit).sum()) == 18
            apron_cols = np.argwhere(meta["apron_mask"])
            for x, z in apron_cols:
                assert material[x, 3, z] == air
                assert material[x, 4, z] == air
            assert int((material[:, 3, :] == brick).sum()) == 14
            for x, z in np.argwhere(material[:, 3, :] == brick):
                assert not meta["apron_mask"][x, z]
                assert not meta["plateau_mask"][x, z]
            sx, sy, sz = (int(v) for v in spawn[0])
            assert sy == 3 and material[sx, 3, sz] != brick
            assert material[sx, 2, sz] == chem.names.index("soil")


@pytest.mark.slow
def test_step_up_one_placed_brick_reaches_ledge(chem: Chemistry) -> None:
    """Amendment 1: one brick in the apron lets a body climb y3 -> y4 -> y5 and eat.

    The brick is pre-placed here, so no placement event fires and
    the rollout `reached` flag (plateau arrival after an own
    placement) stays false by design. Eating the plateau fruit is
    the physics proof: fruit exists only on the plateau.
    """
    cells, _spawn, meta = build_step_up_cells(GRID, chem, seed=7200, side=0, ledge_height=2)
    ledge_x = _ledge_x(meta)
    top_y = meta["top_y"]
    material = np.array(cells.material)
    material[ledge_x - 1, 3, 8] = chem.names.index("brick")
    material[ledge_x + 1, top_y, 8] = chem.names.index("fruit")
    cells = cells.replace(material=jnp.asarray(material, jnp.uint8))
    cfg = WorldConfig(grid=GRID, max_agents=1, physics_ticks=4)
    brain = _ClimbBrain()
    spawn = np.asarray([[ledge_x - 2, 3, 8]], dtype=np.int32)
    state = init_world(cfg, chem, brain, jax.random.PRNGKey(0), spawn_pos=spawn, cells=cells)
    states = jax.tree.map(lambda x: x[None, ...], state)
    rollout = make_step_up_rollout(step_up_chem(chem), brain, cfg, steps=120, top_y=top_y)
    food, _alive, _placed, standing, _reached, _verified = rollout(
        states,
        jnp.zeros((1, 1)),
        jnp.asarray(meta["apron_mask"])[None, ...],
        jnp.asarray(meta["plateau_mask"])[None, ...],
    )
    assert bool(np.asarray(standing)[0])
    assert float(np.asarray(food).max()) >= 60.0


@pytest.mark.slow
def test_cannot_climb_two_high_rock_without_place(chem: Chemistry) -> None:
    """Amendment 1: climb-only and dig-only brains at the wall foot never reach the ledge.

    Spawn sits in the clear apron at the wall foot. (Spawning on a
    scattered floor brick would instead let a jump gain the top
    height in mid-air over that brick, without ever reaching the
    plateau or eating.) Food stays at float-rounding epsilon, far
    below one 60-energy fruit.
    """
    cfg_no_place = WorldConfig(
        grid=GRID, body=BodyConfig(inventory_size=4, allow_place=False), max_agents=1, physics_ticks=4
    )
    states_list, masks, plateaus = [], [], []
    brains = [_ClimbBrain("climb_only"), _ClimbBrain("dig")]
    for i, brain in enumerate(brains):
        cells, _spawn, meta = build_step_up_cells(GRID, chem, seed=7300, side=0, ledge_height=2)
        ledge_x = _ledge_x(meta)
        spawn = np.asarray([[ledge_x - 1, 3, 8]], dtype=np.int32)
        states_list.append(init_world(cfg_no_place, chem, brain, jax.random.PRNGKey(i), spawn_pos=spawn, cells=cells))
        masks.append(np.asarray(meta["apron_mask"]))
        plateaus.append(np.asarray(meta["plateau_mask"]))
    states = jax.tree.map(lambda *xs: jnp.stack(xs), *states_list)
    for brain in brains:
        rollout = make_step_up_rollout(step_up_chem(chem), brain, cfg_no_place, steps=80, top_y=5)
        food, _alive, _placed, _standing, reached, _verified = rollout(
            states, jnp.zeros((2, 1)), jnp.stack(masks), jnp.stack(plateaus)
        )
        assert not bool(np.asarray(reached).any())
        assert float(np.asarray(food).max()) < 1.0


def _one_body(positions) -> Bodies:
    """Return bodies at fixed positions with empty single-slot inventories."""
    count = len(positions)
    return Bodies(
        pos=jnp.asarray(positions, dtype=jnp.int32),
        facing=jnp.zeros((count,), dtype=jnp.int32),
        energy=jnp.full((count,), 100.0, jnp.float32),
        health=jnp.full((count,), 100.0, jnp.float32),
        body_temp=jnp.full((count,), 20.0, jnp.float32),
        grounded=jnp.zeros((count,), dtype=jnp.bool_),
        inv_mat=jnp.zeros((count, 1), dtype=jnp.uint8),
        inv_temp=jnp.zeros((count, 1), dtype=jnp.bfloat16),
        inv_age=jnp.zeros((count, 1), dtype=jnp.uint8),
        inv_burn=jnp.zeros((count, 1), dtype=jnp.uint8),
        inv_has=jnp.zeros((count, 1), dtype=jnp.bool_),
        alive=jnp.ones((count,), dtype=jnp.bool_),
    )


def test_two_high_wall_not_climbable_in_one_step(chem: Chemistry) -> None:
    """Fast sibling of the slow curriculum gate: one uncompiled action step.

    A one-high ledge climbs with jump plus forward; adding a second
    rock cell to the wall keeps the body out of the wall column.
    """
    rock = chem.names.index("rock")
    logits = np.zeros((1, 13), dtype=np.float32)
    logits[0, 1] = 1.0
    logits[0, 3] = 1.0
    logits[0, 7:13] = -1.0
    logits[0, 7] = 1.0
    with jax.disable_jit():
        for wall_top, climbs in ((2, True), (3, False)):
            cells = initial_cells(Config(8, 8, 8), chem)
            material = np.array(cells.material)
            material[2, 1, 3] = rock
            material[3, 2, 3] = rock
            if wall_top == 3:
                material[3, 3, 3] = rock
            cells = cells.replace(material=jnp.asarray(material, jnp.uint8))
            bodies = _one_body([(2, 2, 3)])
            _cells, bodies, _cost = apply_actions(
                cells, bodies, jnp.asarray(logits), chem, BodyConfig(), jax.random.PRNGKey(0)
            )
            pos = tuple(int(v) for v in np.array(bodies.pos[0]))
            if climbs:
                assert pos == (3, 3, 3)
            else:
                assert pos[0] == 2 and pos[1] < 4
