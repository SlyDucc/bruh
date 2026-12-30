"""Tests for the Stage 4 step-up ledge task."""

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.io import BrainAction
from evolutionary_neural_networks.scenarios.tasks.step_up import build_step_up_cells, make_step_up_rollout, step_up_chem
from evolutionary_neural_networks.scenarios.world import WorldConfig, act_step, init_world
from evolutionary_neural_networks.sim_adapter.agents.bodies import BodyConfig
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.tensors import as_numpy, tree_stack

GRID = Config(14, 10, 14)


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog()


class _ClimbBrain:
    """Stub brain: climb forward, optionally dig, then eat ahead."""

    def __init__(self, mode: str = "climb_eat"):
        self._mode = mode

    def initialize_carry(self, key, obs=None):
        return {"key": key, "step": torch.zeros((), dtype=torch.int32)}

    def default_params(self) -> dict:
        return {}

    def apply(self, params, carry, obs):
        step = carry["step"]
        actions = torch.arange(13, device=step.device)
        if self._mode == "dig":
            logits = (actions == 11) * 0.9
        else:
            climb = (step < 12) | (self._mode == "climb_only")
            logits = ((actions == 1) | (climb & (actions == 3)) | (~climb & (actions == 8))) * 0.9
        return BrainAction(logits=logits), {"key": carry["key"], "step": step + 1}


def _ledge_x(meta) -> int:
    """Return the canonical ledge column from a side-0 plateau mask."""
    return int(np.argwhere(meta["plateau_mask"])[:, 0].min())


def test_build_step_up_cells_layout(chem: Chemistry) -> None:
    fruit = chem.names.index("fruit")
    brick = chem.names.index("brick")
    air = chem.names.index("air")
    for ledge_height in (2, 3):
        for side in range(4):
            cells, spawn, meta = build_step_up_cells(GRID, chem, seed=7100 + side, side=side, ledge_height=ledge_height)
            material = as_numpy(cells.material).copy()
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


@pytest.mark.parametrize("decay", [True, False])
def test_fruit_on_the_ledge_drops_no_seeds(decay: bool) -> None:
    chem = compile_catalog(fruit_decays_to_seed=decay)
    fruit = chem.names.index("fruit")
    assert bool(chem.emit_chance[fruit].any()) == (not decay)
    ledge = step_up_chem(chem)
    assert not ledge.emit_chance[fruit].any()
    assert ledge.max_age[fruit] == 0


def test_nothing_on_the_near_floor_can_be_dug_or_pushed(chem: Chemistry) -> None:
    """Dug bricks become clay, which is light enough to push into the apron and climb."""
    cells, _spawn, _meta = build_step_up_cells(GRID, chem, seed=7300)
    present = {chem.names[i] for i in np.unique(cells.material)} - {"air", "fruit"}
    assert {"soil", "brick", "rock"} <= present
    rules, body = step_up_chem(chem), BodyConfig()
    for name in present:
        i = chem.names.index(name)
        assert rules.hardness[i] > body.dig_strength and rules.mass[i] > body.push_strength, name


@pytest.mark.parametrize("ledge_task", [False, True])
def test_floor_soil_cannot_become_a_step(chem: Chemistry, ledge_task: bool) -> None:
    """A body in a pit can push ordinary soil up into the apron, and can dig ordinary soil."""
    cells, _spawn, meta = build_step_up_cells(GRID, chem, seed=7300, side=0, n_bricks=1)
    apron = _ledge_x(meta) - 1
    air, soil = chem.names.index("air"), chem.names.index("soil")
    material = cells.material.clone()
    material[apron - 2, 1:4, 8] = air
    material[apron - 1, 3, 8] = air
    cells = cells.replace(material=material, dig_progress=torch.full_like(cells.material, 100))
    cfg = WorldConfig(grid=GRID, body=BodyConfig(allow_place=False), max_agents=1)
    rules = step_up_chem(chem) if ledge_task else chem
    key = rng.key(0)
    state = init_world(cfg, chem, _ClimbBrain(), key, spawn_pos=np.array([[apron - 2, 1, 8]]), cells=cells)
    bodies = state.bodies.replace(facing=torch.zeros(1, dtype=torch.int32))
    push_up = torch.zeros((1, 13))
    push_up[0, [4, 5, 12]] = torch.tensor([0.9, 0.3, 0.9])
    dig = torch.zeros((1, 13))
    dig[0, 11] = 0.9
    pushed = act_step(state.cells, bodies, push_up, rules, cfg.body, key).resolved[0].material
    dug = act_step(state.cells, bodies, dig, rules, cfg.body, key).resolved[0].material
    assert (pushed[apron, 3, 8] == soil) == (not ledge_task)
    assert (dug[apron - 1, 1, 8] == soil) == ledge_task


@pytest.mark.slow
def test_step_up_one_placed_brick_reaches_ledge(chem: Chemistry) -> None:
    """One brick in the apron lets a body climb y3 -> y4 -> y5 and eat.

    The brick is pre-placed here, so no placement event fires and
    the rollout `reached` flag (plateau arrival after an own
    placement) stays false by design. Eating the plateau fruit is
    the physics proof: fruit exists only on the plateau.
    """
    cells, _spawn, meta = build_step_up_cells(GRID, chem, seed=7200, side=0, ledge_height=2)
    ledge_x = _ledge_x(meta)
    top_y = meta["top_y"]
    material = as_numpy(cells.material).copy()
    material[ledge_x - 1, 3, 8] = chem.names.index("brick")
    material[ledge_x + 1, top_y, 8] = chem.names.index("fruit")
    cells = cells.replace(material=torch.as_tensor(material, dtype=torch.uint8))
    cfg = WorldConfig(grid=GRID, max_agents=1, physics_ticks=4)
    brain = _ClimbBrain()
    spawn = np.asarray([[ledge_x - 2, 3, 8]], dtype=np.int32)
    state = init_world(cfg, chem, brain, rng.key(0), spawn_pos=spawn, cells=cells)
    states = tree_stack([state])
    rollout = make_step_up_rollout(step_up_chem(chem), brain, cfg, steps=120, top_y=top_y)
    food, _alive, _placed, standing, _reached, _verified = rollout(
        states,
        torch.zeros((1, 1)),
        torch.as_tensor(meta["apron_mask"])[None, ...],
        torch.as_tensor(meta["plateau_mask"])[None, ...],
    )
    assert bool(np.asarray(standing)[0])
    assert float(np.asarray(food).max()) >= 60.0


@pytest.mark.slow
def test_cannot_climb_two_high_rock_without_place(chem: Chemistry) -> None:
    """Climb-only and dig-only brains at the wall foot never reach the ledge.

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
        states_list.append(init_world(cfg_no_place, chem, brain, rng.key(i), spawn_pos=spawn, cells=cells))
        masks.append(torch.as_tensor(meta["apron_mask"]))
        plateaus.append(torch.as_tensor(meta["plateau_mask"]))
    states = tree_stack(states_list)
    for brain in brains:
        rollout = make_step_up_rollout(step_up_chem(chem), brain, cfg_no_place, steps=80, top_y=5)
        food, _alive, _placed, _standing, reached, _verified = rollout(
            states, torch.zeros((2, 1)), torch.stack(masks), torch.stack(plateaus)
        )
        assert not bool(np.asarray(reached).any())
        assert float(np.asarray(food).max()) < 1.0
