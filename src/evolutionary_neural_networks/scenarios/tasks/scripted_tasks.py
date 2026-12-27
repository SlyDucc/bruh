"""Task builders and metric evaluators for the Slice 8 scripted gates.

Material names live only in this module, through `material_id`. Builders return `(cells, spawn)` on a flat soil floor
(soil at `y = 1..2`, standing row `y = 3`); the depth builder also returns placement metadata for the chain evaluator.

With `chem2` set, `make_trace_fn` swaps only the energy and toxicity tables at `shift_step`.
Evaluators use NumPy over the stacked trace arrays.
"""

from __future__ import annotations

import numpy as np
import torch

from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.world import WorldConfig, advance_world, init_world
from evolutionary_neural_networks.scenarios.environments.ecosystem import material_id
from evolutionary_neural_networks.scenarios.tasks.grid_ops import cells_from_material
from evolutionary_neural_networks.tensors import as_numpy, tree_map, tree_stack

__all__ = [
    "batched_params",
    "build_adaptation_task",
    "build_depth_task",
    "build_reachable_task",
    "chain_completed",
    "chain_parts",
    "init_state",
    "interaction_detectors",
    "make_trace_fn",
    "mean_food",
    "phase_chems",
    "post_shift_food",
]


def _floor(grid: Config, chem: Chemistry) -> tuple[Cells, np.ndarray]:
    """Return base cells and a material array with a two-row soil floor."""
    base = initial_cells(grid, chem)
    material = as_numpy(base.material).copy()
    material[1:-1, 1:3, 1:-1] = material_id(chem, "soil")
    return base, material


def _inside(grid: Config, x: int, z: int) -> bool:
    """Return where a floor column is inside the shell."""
    return 1 <= x <= grid.size_x - 2 and 1 <= z <= grid.size_z - 2


def build_reachable_task(grid: Config, chem: Chemistry, seed: int) -> tuple[Cells, np.ndarray]:
    """Build a compact rich sandbox around the spawn for one-step interactions.

    A shuffled ring of soft, carryable, diggable, and pushable cells
    sits one to two steps from the spawn on the standing row. A
    small water pocket with ash and fire beside it exercises the
    contact reactions. The layout is seeded per life.
    """
    rng = np.random.default_rng(int(seed))
    base, material = _floor(grid, chem)
    cx, cz = grid.size_x // 2, grid.size_z // 2
    ring = [(dx, dz) for dx in (-2, -1, 1, 2) for dz in (-2, -1, 0, 1, 2) if _inside(grid, cx + dx, cz + dz)]
    ring += [(dx, dz) for dx in (-1, 0, 1) for dz in (-2, 3) if _inside(grid, cx + dx, cz + dz)]
    ring = [ring[int(i)] for i in rng.permutation(len(ring))]
    kinds = ["fruit", "plant", "seed", "sand", "soil", "clay", "ash", "seed", "fruit", "sand", "plant", "soil"]
    for (dx, dz), name in zip(ring, kinds * 4, strict=False):
        material[cx + dx, 3, cz + dz] = material_id(chem, name)
    wx = min(max(cx + 2, 2), grid.size_x - 3)
    wz = min(max(cz + 2, 2), grid.size_z - 3)
    for x in (wx, wx + 1):
        material[x, 3, wz] = material_id(chem, "water")
    material[wx, 3, wz - 1] = material_id(chem, "ash")
    burn = np.zeros(material.shape, dtype=np.uint8)
    burn[wx + 1, 3, wz + 1] = min(int(as_numpy(chem.burn_ticks)[material_id(chem, "fire")]), 255)
    material[wx + 1, 3, wz + 1] = material_id(chem, "fire")
    spawn = np.asarray([[cx, 3, cz]], dtype=np.int32)
    cells = cells_from_material(base, chem, material)
    return cells.replace(burn=torch.as_tensor(burn, device=cells.material.device)), spawn


def build_depth_task(grid: Config, chem: Chemistry, seed: int) -> tuple[Cells, np.ndarray, dict]:
    """Build the irrigation depth task: rock basin, clay berm, dry terrace.

    West of a one-cell clay berm at `x = 6` sits a rock-lined basin
    with water two cells deep at `y = 3..4` and a solid rock cap
    directly above the berm, so the clay is trapped under rock and
    no soil touches water before digging; rock emits no seeds, so
    standing by the basin grows nothing. East of the berm is a dry
    soil terrace holding one dry seed that cannot sprout until
    water crosses. Metadata carries the berm cells and bounds.
    """
    if grid.size_x < 12 or grid.size_z < 10:
        raise ValueError("depth task needs a grid of at least 12 by 6 by 10")
    rng = np.random.default_rng(int(seed))
    base, material = _floor(grid, chem)
    zb0 = max(2, grid.size_z // 2 - 4)
    zb1 = min(grid.size_z - 3, grid.size_z // 2 + 3)
    rock = material_id(chem, "rock")
    material[1:7, 1:3, zb0 - 1 : zb1 + 2] = rock
    material[2:6, 3:5, zb0 : zb1 + 1] = material_id(chem, "water")
    material[1, 3:5, zb0 : zb1 + 1] = rock
    material[1:7, 3:5, zb0 - 1] = rock
    material[1:7, 3:5, zb1 + 1] = rock
    material[6, 4, zb0 : zb1 + 1] = rock
    material[6, 3, zb0 : zb1 + 1] = material_id(chem, "clay")
    spawn_x = grid.size_x // 2 + 2
    spawn_z = (zb0 + zb1) // 2
    cols = [(x, z) for x in range(8, grid.size_x - 2) for z in range(zb0, zb1 + 1)]
    cols = [(x, z) for x, z in cols if (x, z) != (spawn_x, spawn_z)]
    picks = [cols[int(i)] for i in rng.permutation(len(cols))[:1]]
    for x, z in picks:
        material[x, 3, z] = material_id(chem, "seed")
    spawn = np.asarray([[spawn_x, 3, spawn_z]], dtype=np.int32)
    meta = {
        "berm": np.asarray([[6, 3, z] for z in range(zb0, zb1 + 1)], dtype=np.int32),
        "terrace": (7, grid.size_x - 1, 1, grid.size_z - 1, 3),
    }
    return cells_from_material(base, chem, material), spawn, meta


def build_adaptation_task(grid: Config, chem: Chemistry, seed: int) -> tuple[Cells, np.ndarray]:
    """Build a flat floor scattered with the two soft-food cues.

    Red and golden cue cells stand on the soil across the floor, so
    either preference finds food nearby. Which cue feeds is set by
    `phase_chems`, never by the layout.
    """
    rng = np.random.default_rng(int(seed))
    base, material = _floor(grid, chem)
    spawn_x, spawn_z = grid.size_x // 2, grid.size_z // 2
    cols = [(x, z) for x in range(2, grid.size_x - 2) for z in range(2, grid.size_z - 2)]
    cols = [(x, z) for x, z in cols if (x, z) != (spawn_x, spawn_z)]
    order = [cols[int(i)] for i in rng.permutation(len(cols))]
    each = int(np.clip(len(cols) // 12, 6, 18))
    red = material_id(chem, "fruit")
    gold = material_id(chem, "seed")
    for x, z in order[:each]:
        material[x, 3, z] = red
    for x, z in order[each : 2 * each]:
        material[x, 3, z] = gold
    spawn = np.asarray([[spawn_x, 3, spawn_z]], dtype=np.int32)
    return cells_from_material(base, chem, material), spawn


def phase_chems(chem: Chemistry) -> tuple[Chemistry, Chemistry]:
    """Return the two adaptation chemistries with the cue values swapped.

    Phase one feeds the red cue and poisons the golden one; phase
    two does the reverse. Only the energy and toxicity entries of
    the two cue materials change.
    """
    red = material_id(chem, "fruit")
    gold = material_id(chem, "seed")

    def phase(food, poison):
        energy, toxicity = chem.energy.clone(), chem.toxicity.clone()
        energy[food], energy[poison] = 60.0, 0.0
        toxicity[food], toxicity[poison] = 0.0, 20.0
        return chem.replace(energy=energy, toxicity=toxicity)

    return phase(red, gold), phase(gold, red)


def batched_params(params: dict, count: int) -> dict:
    """Broadcast every parameter leaf to a leading agent axis of `count`."""
    if not params:
        return {}
    return tree_map(lambda leaf: torch.broadcast_to(leaf, (count,) + leaf.shape), params)


def _agent_params(params: dict | None, agent) -> dict:
    """Return explicit params, or the agent defaults when none were given."""
    if params is None or len(params) == 0:
        return agent.default_params()
    return params


def init_state(cells: Cells, spawn: np.ndarray, chem: Chemistry, agent, cfg: WorldConfig, key: torch.Tensor):
    """Start one world from built cells at the given spawn cells."""
    return init_world(
        cfg, chem, agent, key, spawn_pos=torch.as_tensor(spawn, dtype=torch.int32, device=key.device), cells=cells
    )


def make_trace_fn(
    agent,
    cfg: WorldConfig,
    chem: Chemistry,
    n_steps: int,
    params: dict | None = None,
    chem2: Chemistry | None = None,
    shift_step: int = 0,
    record: bool = False,
):
    """Build a rollout that records per-step history and returns the final state.

    History holds food, inventory, logits, position, and alive per
    step; with `record` it also holds the full material and sound
    grids after each step. Logits are the values used by the world.
    With `chem2`, energy and toxicity swap to it at `shift_step`.
    """
    genomes = batched_params(_agent_params(params, agent), int(cfg.max_agents))
    shifted = chem if chem2 is None else chem.replace(energy=chem2.energy, toxicity=chem2.toxicity)

    def run(state):
        history = []
        for offset in range(n_steps):
            active = chem if offset < shift_step else shifted
            state, food, logits, _ = advance_world(state, genomes, active, agent, cfg, snapshot=False)
            frame = {
                "food": food,
                "inv_has": state.bodies.inv_has[:, 0],
                "logits": logits,
                "pos": state.bodies.pos,
                "alive": state.bodies.alive,
            }
            if record:
                frame["material"] = state.cells.material
                frame["sound"] = state.cells.sound
            history.append(frame)
        return tree_stack(history), state

    return run


def mean_food(food: np.ndarray) -> float:
    """Return the mean per-life total food energy from `(seeds, steps)` food."""
    arr = as_numpy(food, dtype=np.float64)
    if arr.ndim == 1:
        return float(arr.sum())
    return float(arr.sum(axis=1).mean())


def post_shift_food(food: np.ndarray, shift_step: int) -> float:
    """Return the mean per-life food energy eaten at or after the shift step."""
    arr = as_numpy(food, dtype=np.float64)
    if arr.ndim == 1:
        return float(arr[int(shift_step) :].sum())
    return float(arr[:, int(shift_step) :].sum(axis=1).mean())


def _before(hist_mat: np.ndarray, initial: np.ndarray) -> np.ndarray:
    """Return each step material paired with the grid before that step."""
    return np.concatenate([initial[None], hist_mat[:-1]], axis=0)


def interaction_detectors(hist: dict, initial_material: np.ndarray, initial_sound: np.ndarray, chem: Chemistry) -> dict:
    """Detect which of the seven one-step interactions one life triggered.

    Reads agent zero of a recorded trace. Dig needs a dig choice with
    a cell cleared to air; push needs a cell gained and a cell lost
    in one step; signal needs a strong signal logit with the sound
    at the agent above the passive move level; contact needs a new
    mud or steam cell.
    """
    mat = as_numpy(hist["material"])
    food = as_numpy(hist["food"], dtype=np.float64)[:, 0]
    inv = as_numpy(hist["inv_has"], dtype=bool)[:, 0]
    logits = as_numpy(hist["logits"], dtype=np.float64)[:, 0]
    sound = as_numpy(hist["sound"], dtype=np.float64)
    pos = as_numpy(hist["pos"])[:, 0]
    air = material_id(chem, "air")
    before = _before(mat, as_numpy(initial_material))
    gained = ((before == air) & (mat != air)).any(axis=(1, 2, 3))
    lost = ((before != air) & (mat == air)).any(axis=(1, 2, 3))
    choice = np.argmax(logits[:, 7:13], axis=1)
    inv_before = np.concatenate([[False], inv[:-1]])
    initial_sound = as_numpy(initial_sound, dtype=np.float64)
    sound_before = np.concatenate([initial_sound[None], sound[:-1]], axis=0)
    cells_at = tuple((pos[:, k] // 2) for k in range(3))
    sound_jump = sound[np.arange(len(pos)), *cells_at] - sound_before[np.arange(len(pos)), *cells_at]
    detectors = {
        "eat": bool(np.any(food > 0)),
        "pick_up": bool(np.any(~inv_before & inv)),
        "place": bool(np.any(inv_before & ~inv & (choice == 3))),
        "dig": bool(np.any((choice == 4) & lost)),
        "push": bool(np.any((choice == 5) & gained & lost)),
        "signal": bool(np.any((np.abs(logits[:, 6]) > 0.2) & (sound_jump > 0.35))),
    }
    contact = False
    for mat_name in ("mud", "steam"):
        mid = material_id(chem, mat_name)
        per_step = (mat == mid).sum(axis=(1, 2, 3))
        counts = np.concatenate([[int((as_numpy(initial_material) == mid).sum())], per_step])
        contact = contact or bool(np.any(np.diff(counts) > 0))
    detectors["contact_react"] = contact
    return detectors


def chain_parts(hist: dict, initial_material: np.ndarray, meta: dict, chem: Chemistry) -> dict:
    """Check the four world-state links of the irrigation and planting chain.

    The berm link needs a berm cell changed from its first material;
    the water link needs water on the terrace row; the planting link
    needs an inventory drop in the same step the terrace seed plus
    plant count rises (race-safe when a placed seed sprouts in the
    same step); the sprout link needs a new plant cell on it.
    """
    mat = as_numpy(hist["material"])
    inv = as_numpy(hist["inv_has"], dtype=bool)[:, 0]
    initial = as_numpy(initial_material)
    berm = as_numpy(meta["berm"])
    dug = bool(np.any(mat[:, berm[:, 0], berm[:, 1], berm[:, 2]] != initial[berm[:, 0], berm[:, 1], berm[:, 2]]))
    x0, x1, z0, z1, y = (int(v) for v in meta["terrace"])
    region = mat[:, x0:x1, y, z0:z1]
    region0 = initial[x0:x1, y, z0:z1]
    water_id = material_id(chem, "water")
    seed_id = material_id(chem, "seed")
    plant_id = material_id(chem, "plant")
    seed_counts = (region == seed_id).sum(axis=(1, 2))
    plant_counts = (region == plant_id).sum(axis=(1, 2))
    seed_before = np.concatenate([[int((region0 == seed_id).sum())], seed_counts[:-1]])
    plant_before = np.concatenate([[int((region0 == plant_id).sum())], plant_counts[:-1]])
    inv_before = np.concatenate([[False], inv[:-1]])
    placed = bool(np.any(inv_before & ~inv & ((seed_counts + plant_counts) > (seed_before + plant_before))))
    sprouted = bool((region == plant_id).any() and not (region0 == plant_id).any())
    return {
        "berm_dug": dug,
        "water_in_terrace": bool((region == water_id).any()),
        "seed_placed": placed,
        "plant_sprouted": sprouted,
    }


def chain_completed(hist: dict, initial_material: np.ndarray, meta: dict, chem: Chemistry) -> bool:
    """Return where every link of the chain completed in one life."""
    return all(chain_parts(hist, initial_material, meta, chem).values())
