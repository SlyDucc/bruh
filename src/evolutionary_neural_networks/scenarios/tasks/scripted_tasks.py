"""Task builders and metric evaluators for the Slice 8 scripted gates.

Material names live only in this module, through `material_id` from
`scenarios.environments.ecosystem`. Builders return `(cells, spawn)` on a flat
soil floor (soil at `y = 1..2`, standing row `y = 3`); the depth
builder also returns placement metadata for the chain evaluator.

Rollouts run through `make_trace_fn`, one jitted scan of
`matter.world.step_world` per agent and grid shape, reused across
seeds. With `chem2` set, the scan swaps only the energy and
toxicity tables at `shift_step`, which is the adaptation flip.
Evaluators are pure numpy over the stacked trace arrays.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.io import BrainObs
from evolutionary_neural_networks.matter.agents.senses import sense_all
from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.world import WorldConfig, init_world, step_world
from evolutionary_neural_networks.scenarios.environments.ecosystem import material_id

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
    material = np.array(base.material)
    material[1:-1, 1:3, 1:-1] = material_id(chem, "soil")
    return base, material


def _cells(base: Cells, material: np.ndarray, chem: Chemistry, burn: np.ndarray | None = None) -> Cells:
    """Wrap a material array as cells with catalog start temperatures."""
    temp = chem.start_temp[jnp.asarray(material, jnp.uint8)].astype(jnp.bfloat16)
    cells = base.replace(material=jnp.asarray(material, jnp.uint8), temp=temp)
    if burn is not None:
        cells = cells.replace(burn=jnp.asarray(burn, jnp.uint8))
    return cells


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
    _base, material = _floor(grid, chem)
    base = _base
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
    burn[wx + 1, 3, wz + 1] = min(int(np.asarray(chem.burn_ticks)[material_id(chem, "fire")]), 255)
    material[wx + 1, 3, wz + 1] = material_id(chem, "fire")
    spawn = np.asarray([[cx, 3, cz]], dtype=np.int32)
    return _cells(base, material, chem, burn), spawn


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
    return _cells(base, material, chem), spawn, meta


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
    return _cells(base, material, chem), spawn


def phase_chems(chem: Chemistry) -> tuple[Chemistry, Chemistry]:
    """Return the two adaptation chemistries with the cue values swapped.

    Phase one feeds the red cue and poisons the golden one; phase
    two does the reverse. Only the energy and toxicity entries of
    the two cue materials change.
    """
    red = material_id(chem, "fruit")
    gold = material_id(chem, "seed")
    energy1 = chem.energy.at[red].set(60.0).at[gold].set(0.0)
    tox1 = chem.toxicity.at[red].set(0.0).at[gold].set(20.0)
    energy2 = chem.energy.at[red].set(0.0).at[gold].set(60.0)
    tox2 = chem.toxicity.at[red].set(20.0).at[gold].set(0.0)
    return chem.replace(energy=energy1, toxicity=tox1), chem.replace(energy=energy2, toxicity=tox2)


def batched_params(params: dict, count: int) -> dict:
    """Broadcast every parameter leaf to a leading agent axis of `count`."""
    if not params:
        return {}
    return jax.tree.map(lambda leaf: jnp.broadcast_to(leaf, (count,) + leaf.shape), params)


def _agent_params(params: dict | None, agent) -> dict:
    """Return explicit params, or the agent defaults when none were given."""
    if params is None or len(params) == 0:
        return agent.default_params()
    return params


def init_state(cells: Cells, spawn: np.ndarray, chem: Chemistry, agent, cfg: WorldConfig, key: jax.Array):
    """Start one world from built cells at the given spawn cells."""
    return init_world(cfg, chem, agent, key, spawn_pos=np.asarray(spawn, dtype=np.int32), cells=cells)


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
    """Return a jitted rollout returning stacked per-step history and final state.

    History holds food, inventory, logits, position, and alive per
    step; with `record` it also holds the full material and sound
    grids after each step. Logits are recomputed with the same
    deterministic apply the step itself used, for recording only.
    With `chem2`, energy and toxicity swap to it at `shift_step`.
    """
    genomes = batched_params(_agent_params(params, agent), int(cfg.max_agents))

    def scan_body(state, offset):
        active = chem
        if chem2 is not None:
            use_first = offset < shift_step
            active = chem.replace(
                energy=jnp.where(use_first, chem.energy, chem2.energy),
                toxicity=jnp.where(use_first, chem.toxicity, chem2.toxicity),
            )
        next_state, metrics = step_world(state, genomes, active, agent, cfg)
        spatial, scalar, aim = sense_all(state.cells, state.bodies, active, cfg.body)
        obs = BrainObs(
            spatial=spatial,
            scalar=scalar,
            aim_features=aim,
            reward_delta=state.last_reward_delta,
            born=jnp.zeros_like(state.last_reward_delta, dtype=jnp.bool_),
        )
        recorded, _carry = jax.vmap(agent.apply)(genomes, state.brain_carry, obs)
        hist = {
            "food": metrics["food_eaten"],
            "inv_has": next_state.bodies.inv_has[:, 0],
            "logits": recorded.logits,
            "pos": next_state.bodies.pos,
            "alive": next_state.bodies.alive,
        }
        if record:
            hist["material"] = next_state.cells.material
            hist["sound"] = next_state.cells.sound
        return next_state, hist

    def run(state):
        final, hist = jax.lax.scan(scan_body, state, jnp.arange(n_steps, dtype=jnp.int32), unroll=1)
        return hist, final

    return jax.jit(run)


def mean_food(food: np.ndarray) -> float:
    """Return the mean per-life total food energy from `(seeds, steps)` food."""
    arr = np.asarray(food, dtype=np.float64)
    if arr.ndim == 1:
        return float(arr.sum())
    return float(arr.sum(axis=1).mean())


def post_shift_food(food: np.ndarray, shift_step: int) -> float:
    """Return the mean per-life food energy eaten at or after the shift step."""
    arr = np.asarray(food, dtype=np.float64)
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
    mat = np.asarray(hist["material"])
    food = np.asarray(hist["food"], dtype=np.float64)[:, 0]
    inv = np.asarray(hist["inv_has"], dtype=bool)[:, 0]
    logits = np.asarray(hist["logits"], dtype=np.float64)[:, 0]
    sound = np.asarray(hist["sound"], dtype=np.float64)
    pos = np.asarray(hist["pos"])[:, 0]
    air = material_id(chem, "air")
    before = _before(mat, np.asarray(initial_material))
    gained = ((before == air) & (mat != air)).any(axis=(1, 2, 3))
    lost = ((before != air) & (mat == air)).any(axis=(1, 2, 3))
    choice = np.argmax(logits[:, 7:13], axis=1)
    inv_before = np.concatenate([[False], inv[:-1]])
    initial_sound = np.asarray(initial_sound, dtype=np.float64)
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
        counts = np.concatenate([[int((np.asarray(initial_material) == mid).sum())], per_step])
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
    mat = np.asarray(hist["material"])
    inv = np.asarray(hist["inv_has"], dtype=bool)[:, 0]
    initial = np.asarray(initial_material)
    berm = np.asarray(meta["berm"])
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
