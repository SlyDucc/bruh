"""Run two-room communication trials where a scout sees fruit and a listener hears the scout (ADR 0013)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.matter.agents.actions import N_ACTIONS
from evolutionary_neural_networks.matter.agents.bodies import compute_grounded, signal_array, signal_width
from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.flow import refresh_flow
from evolutionary_neural_networks.matter.world import WorldConfig, WorldState, resolve_step
from evolutionary_neural_networks.matter.world.brain_io import brain_step
from evolutionary_neural_networks.matter.world.step import observe_world
from evolutionary_neural_networks.scenarios.environments.ecosystem import material_id
from evolutionary_neural_networks.scenarios.tasks.grid_ops import (
    cells_from_material,
    mask_at,
    rot_point,
    rotate_grid,
    rotate_mask,
    validate_square_side,
)
from evolutionary_neural_networks.tensors import as_numpy, tree_map, updated

__all__ = ["build_comm_cells", "comm_chem", "food_side_draw", "make_comm_rollout", "signal_mutual_info_bits"]
EVAL_SEED_BASE, VAL_SEED_BASE, TRAIN_SEED_MOD = 50000, 51000, 10000
_FACING = {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}


def comm_chem(chem: Chemistry) -> Chemistry:
    """Return the chemistry with undiggable glass, and fruit that never rots, smells or drops seeds.

    Odor and drifting seeds would tell the listener the food side. So would ground heat, because it passes
    through fruit and air at different rates. The ground is therefore as warm as the sky."""
    fruit = material_id(chem, "fruit")
    return chem.replace(
        max_age=updated(chem.max_age, fruit, 0),
        odor=updated(chem.odor, fruit, 0.0),
        emit_chance=updated(chem.emit_chance, fruit, 0.0),
        geo_temp=chem.sky_temp,
        hardness=updated(chem.hardness, material_id(chem, "glass"), 80.0),
    )


def _rot_facing(dx: int, dz: int, side: int) -> int:
    """Return the facing code of a canonical direction rotated by `side`."""
    return _FACING[((dx, dz), (-dx, -dz), (-dz, dx), (dz, -dx))[side]]


def build_comm_cells(
    grid: Config, chem: Chemistry, seed: int, side: int | None = None, food_side: int | None = None
) -> tuple[Cells, np.ndarray, dict]:
    """Build a rotated room, the two spawns and the chamber masks.

    The scout sees both sunken chambers through glass. Opaque screens hide fruit from the listener at the doors.
    """
    validate_square_side(grid, "comm", 14, 8)
    draw = np.random.default_rng(int(seed))
    side = int(draw.integers(0, 4)) if side is None else int(side)
    food_side = int(draw.integers(0, 2)) if food_side is None else int(food_side)
    if side not in (0, 1, 2, 3) or food_side not in (0, 1):
        raise ValueError(f"side must be 0..3 and food_side 0..1, got {side}, {food_side}")
    n, cx = grid.size_x, grid.size_x // 2
    gz = 5 if n >= 16 else 4
    z0, z1 = gz + 1, gz + (5 if n >= 16 else 4)
    bz = z1 + 1
    wx0, wx1 = 2, cx - 2
    ex0, ex1 = cx + 1, n - 3
    # Center the booth on the scout so both chambers are equally visible.
    bx0, bx1, bz0, bz1 = cx - 2, cx + 2, gz - 2, gz - 1
    door_w, door_e = (cx - 3, cx - 2), (cx + 1, cx + 2)
    col_w, col_e = (cx - 4, cx - 2), (cx + 1, cx + 3)
    base = initial_cells(grid, chem)
    material = as_numpy(base.material).copy()
    rock, air = material_id(chem, "rock"), material_id(chem, "air")
    fruit = material_id(chem, "fruit")
    # The listener could push a soft floor into steps, climb the baffle, and look down at the fruit.
    material[1:-1, 1:3, 1:-1] = rock
    material[wx0 : wx1 + 1, 1:3, z0 : z1 + 1] = air
    material[ex0 : ex1 + 1, 1:3, z0 : z1 + 1] = air
    material[cx - 1 : cx + 1, 1:6, z0 : z1 + 1] = rock
    material[1:-1, 1:6, gz] = rock
    material[bx0 : bx1 + 1, 3:6, gz] = material_id(chem, "glass")
    material[1:-1, 1:6, bz] = rock
    # Without side walls the listener can walk along the chamber rim and look down at the fruit.
    material[1:wx0, 1:6, z0:bz] = rock
    material[ex1 + 1 : -1, 1:6, z0:bz] = rock
    screen_z = z1 - 1
    material[wx0 + 1 : ex1, 1:6, screen_z] = rock
    for d0, d1 in (door_w, door_e):
        material[d0 : d1 + 1, 1:6, bz] = air
        # Shaft floor at y=2: the listener drops off it into the chamber,
        # but from the chamber floor the 2-high step (shaft fill plus
        # walkway floor) cannot be jumped or climbed.
        material[d0 : d1 + 1, 1:3, bz] = rock
    material[bx0 - 1, 3:6, bz0 : bz1 + 1] = rock
    material[bx1 + 1, 3:6, bz0 : bz1 + 1] = rock
    material[bx0 - 1 : bx1 + 2, 3:6, gz - 3] = rock
    # The lane behind the screen gap stays empty, because the doorway of a 14-wide grid sees into it.
    fx0, fx1 = (wx0 + 1, wx1) if food_side == 0 else (ex0, ex1 - 1)
    cols = [(x, z) for x in range(fx0, fx1 + 1) for z in range(z0, screen_z)]
    for idx in draw.permutation(len(cols))[:8]:
        material[cols[int(idx)][0], 1, cols[int(idx)][1]] = fruit
    col_x = range(col_w[0], col_w[1] + 1) if food_side == 0 else range(col_e[0], col_e[1] + 1)
    for fx in col_x:
        material[fx, 1:6, z0 : z0 + 2] = fruit
    west_mask = np.zeros((n, n), dtype=bool)
    east_mask = np.zeros((n, n), dtype=bool)
    west_mask[wx0 : wx1 + 1, z0 : z1 + 1] = True
    east_mask[ex0 : ex1 + 1, z0 : z1 + 1] = True
    material = rotate_grid(material, side)
    west_mask, east_mask = rotate_mask(west_mask, side), rotate_mask(east_mask, side)
    sx, sz = rot_point(cx, bz1, side, n)
    lx, lz = rot_point(cx, n - 2, side, n)  # back row: the first call arrives before a door is in reach
    cells = cells_from_material(base, chem, material)
    spawn = np.asarray([[sx, 3, sz], [lx, 3, lz]], dtype=np.int32)
    meta = {
        "west_mask": west_mask,
        "east_mask": east_mask,
        "food_side": food_side,
        "side": side,
        "init_facing": np.asarray([_rot_facing(0, 1, side), _rot_facing(0, -1, side)], dtype=np.int32),
    }
    return cells, spawn, meta


def signal_mutual_info_bits(scout_sig_mean: np.ndarray, food_sides: np.ndarray) -> float:
    """Return empirical `I(signal; food_side)` in bits, discretizing channels by sign.

    `scout_sig_mean` has shape `(..., K)` and `food_sides` the same leading shape, one entry per trial."""
    sig = np.asarray(scout_sig_mean, dtype=np.float64)
    sig = sig.reshape(-1, sig.shape[-1])
    food = np.asarray(food_sides).astype(np.int64).reshape(-1)
    if sig.shape[0] != food.shape[0] or sig.shape[0] == 0:
        return 0.0
    bins = ((sig >= 0.0).astype(np.int64) * (1 << np.arange(sig.shape[1]))).sum(axis=1)
    joint = np.zeros((int(bins.max()) + 1, 2))
    np.add.at(joint, (bins, np.clip(food, 0, 1)), 1.0)
    joint /= joint.sum()
    nz = joint > 0
    return float(
        (joint[nz] * np.log2(joint[nz] / (joint.sum(1, keepdims=True) * joint.sum(0, keepdims=True))[nz])).sum()
    )


def food_side_draw(key, t):
    """Return the seeded food-side draw for trial `t`, as int32 0 or 1."""
    return rng.bernoulli(rng.fold_in(key, 1000 + t)).int()


@dataclass(frozen=True)
class _CommCtx:
    """Room, brain and trial settings shared by all worlds in a rollout."""

    chem: Chemistry
    brain_scout: object
    brain_listener: object
    cfg: WorldConfig
    steps_per_trial: int
    trials: int
    n_sig: int
    fruit_id: int
    air_id: int


class _Trials(NamedTuple):
    """Keep the two brain states, the current trial and the per-trial scores for each world."""

    world: WorldState
    scout: object
    listener: object
    index: torch.Tensor
    elapsed: torch.Tensor
    side: torch.Tensor
    food: torch.Tensor
    chosen: torch.Tensor
    correct: torch.Tensor
    trial_food: torch.Tensor
    trial_correct: torch.Tensor
    trial_chosen: torch.Tensor
    sides: torch.Tensor
    alive_steps: torch.Tensor
    signal_sum: torch.Tensor
    signal_count: torch.Tensor


def _eligibility(fruit0, west, east):
    """Return the refill cells: the first trial's fruit and its mirror image in the other chamber."""
    split_x = (west.any(-1) != east.any(-1)).any(-1)
    return fruit0 | torch.where(split_x[..., None, None, None], fruit0.flip(-3), fruit0.flip(-1))


def _trial_reset(st, side_new, ctx, start, elig, west, east):
    """Restore cells and bodies because moved matter could reveal the answer on a later trial."""
    side_new = torch.as_tensor(side_new, device=west.device)
    chosen = torch.where((side_new == 0)[..., None, None], west, east)
    original = start.cells.material
    mat = torch.where(original == ctx.fruit_id, ctx.air_id, original)
    mat = torch.where(elig & chosen.unsqueeze(-2), ctx.fruit_id, mat)
    changed = mat != original
    temp = torch.where(changed, ctx.chem.start_temp[mat.long()].bfloat16(), start.cells.temp)
    cells = refresh_flow(start.cells.replace(material=mat, temp=temp), ctx.chem, changed)
    return st.replace(
        cells=cells, bodies=start.bodies.replace(grounded=compute_grounded(start.bodies, cells, ctx.chem))
    )


def _choose(mask, yes, no):
    """Use the same world mask for all trailing fields of a record."""

    def select(a, b):
        return torch.where(mask.reshape(mask.shape + (1,) * (a.ndim - mask.ndim)), a, b)

    return tree_map(select, yes, no)


def _comm_step(st, c_s, c_l, offset, genome_s, genome_l, ctx, playing):
    """Run both roles on the same observation before advancing the batch once."""
    chem, cfg = ctx.chem, ctx.cfg
    alive = st.bodies.alive & playing[..., None]
    obs = observe_world(st, chem, cfg)

    def role(i, brain, genome, carry):
        apply = brain_step(brain, cfg.body)
        if playing.ndim:
            apply = torch.vmap(apply)
        action, new = apply(genome, carry, tree_map(lambda x: x.select(playing.ndim, i), obs))
        return action.logits, _choose(alive[..., i], new, carry)

    scout, next_s = role(0, ctx.brain_scout, genome_s, c_s)
    listener, next_l = role(1, ctx.brain_listener, genome_l, c_l)
    # Movement or noise in view of the listener could replace the signal.
    slots = torch.arange(scout.size(-1), device=scout.device)
    scout = torch.where((slots == 6) | (slots >= N_ACTIONS), scout, 0.0)
    logits = torch.where(alive[..., None], torch.stack((scout, listener), dim=-2), 0.0)
    nxt, food, _ = resolve_step(
        st, logits, st.brain_carry, chem, cfg, rate_tick=offset * cfg.physics_ticks, snapshot=False
    )
    return nxt, next_s, next_l, food


def _scan_update(carry: _Trials, offset, ctx, genome_s, genome_l, rng_key, west, east, elig, start):
    """Record the first chamber entry and reset only worlds moving on to a new trial."""
    playing = carry.index < ctx.trials
    nxt, scout, listener, food = _comm_step(
        carry.world, carry.scout, carry.listener, offset, genome_s, genome_l, ctx, playing
    )
    alive_steps = carry.alive_steps + (nxt.bodies.alive & playing[..., None])
    signal = signal_array(nxt.bodies, ctx.cfg.body)[..., 0, :]
    food = carry.food + food[..., 1]
    pos = nxt.bodies.pos[..., 1:, :]
    x, z = pos[..., 0], pos[..., 2]
    in_w = mask_at(west, x, z).squeeze(-1)
    in_e = mask_at(east, x, z).squeeze(-1)
    correct = carry.correct | (~carry.chosen & torch.where(carry.side == 0, in_w, in_e))
    chosen = carry.chosen | in_w | in_e
    # Ending a wrong trial immediately prevents the listener from trying both chambers.
    end = ((food > 0) | (chosen & ~correct) | (carry.elapsed >= ctx.steps_per_trial - 1)) & playing
    trials = torch.arange(ctx.trials, device=carry.side.device)
    current = trials == carry.index[..., None]
    record = current & end[..., None]
    index = carry.index + end.int()
    take = end & (index < ctx.trials)
    side, sides = carry.side, carry.sides
    if ctx.trials > 1 and take.any():
        side = torch.where(take, food_side_draw(rng_key, index), side)
        sides = torch.where(take[..., None] & (trials == index[..., None]), side[..., None], sides)
        reset = _trial_reset(nxt, side, ctx, start, elig, west, east)
        nxt = nxt.replace(cells=_choose(take, reset.cells, nxt.cells), bodies=_choose(take, reset.bodies, nxt.bodies))
    result = _Trials(
        world=nxt,
        scout=scout,
        listener=listener,
        index=index,
        elapsed=torch.where(end, 0, carry.elapsed + 1),
        side=side,
        food=torch.where(end, 0.0, food),
        chosen=chosen & ~end,
        correct=correct & ~end,
        trial_food=torch.where(record, food[..., None], carry.trial_food),
        trial_correct=torch.where(record, correct[..., None], carry.trial_correct),
        trial_chosen=torch.where(record, chosen[..., None], carry.trial_chosen),
        sides=sides,
        alive_steps=alive_steps,
        signal_sum=carry.signal_sum + current[..., None] * signal[..., None, :],
        signal_count=carry.signal_count + current,
    )
    return result, index == ctx.trials


def _finalize_metrics(final: _Trials):
    """Combine scores at the end of each listener's last trial."""
    return (
        final.trial_food.sum(-1),
        final.alive_steps,
        final.signal_sum / final.signal_count[..., None],
        final.trial_correct[..., -1],
        final.trial_chosen[..., -1],
        final.trial_correct,
        final.trial_food,
        final.sides,
        final.listener,
    )


def prepare_trial_scan(state, genome_s, genome_l, west, east, food0, rng_key, ctx):
    """Prepare a single replay or a batch with a separate trial clock and two brain states per world."""
    if state.bodies.pos.size(-2) != 2:
        raise ValueError("comm rollout needs exactly 2 agents (scout, listener)")
    side = torch.as_tensor(food0, dtype=torch.int32, device=state.key.device)
    scout_key = rng.split(state.key)[..., 1, :]
    init_scout = ctx.brain_scout.initialize_carry
    if side.ndim:
        init_scout = torch.vmap(init_scout, in_dims=(0, None))
    carry_s = init_scout(scout_key, None)
    carry_l = tree_map(lambda x: x.select(side.ndim, 1), state.brain_carry)
    elig = _eligibility(state.cells.material == ctx.fruit_id, west, east)
    trial = torch.zeros_like(side)
    flag = torch.zeros_like(side, dtype=torch.bool)
    food = torch.zeros_like(side, dtype=torch.float32)
    tf = food.new_zeros((*side.shape, ctx.trials))
    tb = torch.zeros_like(tf, dtype=torch.bool)
    seq = torch.zeros_like(tf, dtype=torch.int32)
    seq[..., 0] = side
    survival = food.new_zeros((*side.shape, 2))
    signals = food.new_zeros((*tf.shape, ctx.n_sig))
    init = _Trials(
        state, carry_s, carry_l, trial, trial, side, food, flag, flag, tf, tb, tb, seq, survival, signals, tf
    )

    def transition(carry, offset):
        return _scan_update(carry, offset, ctx, genome_s, genome_l, rng_key, west, east, elig, state)

    return init, transition, ctx.steps_per_trial * ctx.trials


def trial_context(chem: Chemistry, brain_scout, brain_listener, cfg: WorldConfig, steps_per_trial: int, trials: int):
    """Build the rollout context that `prepare_trial_scan` needs, for evaluation and viewer playback."""
    return _CommCtx(
        chem=chem,
        brain_scout=brain_scout,
        brain_listener=brain_listener,
        cfg=cfg,
        steps_per_trial=int(steps_per_trial),
        trials=int(trials),
        n_sig=signal_width(cfg.body),
        fruit_id=material_id(chem, "fruit"),
        air_id=material_id(chem, "air"),
    )


def make_comm_rollout(
    chem: Chemistry,
    brain_scout,
    brain_listener,
    cfg: WorldConfig,
    steps_per_trial: int = 60,
    trials: int = 6,
):
    """Run a scout and listener through trials, resetting the rooms while keeping both brains alive.

    Return group food, survival, mean scout signal per trial, last choice flags, trial scores, food sides
    and final listener state. A wrong entry, a meal or a timeout ends each trial independently.
    """
    steps_per_trial, trials = int(steps_per_trial), int(trials)
    if steps_per_trial < 1 or trials < 1:
        raise ValueError("steps_per_trial and trials must be 1 or more")
    ctx = trial_context(chem, brain_scout, brain_listener, cfg, steps_per_trial, trials)

    def run(states, scout_genomes, listener_genomes, west_masks, east_masks, food_sides, rng_keys):
        carry, transition, total = prepare_trial_scan(
            states, scout_genomes, listener_genomes, west_masks, east_masks, food_sides, rng_keys, ctx
        )
        for offset in range(total):
            carry, finished = transition(carry, offset)
            if finished.all():
                break
        return _finalize_metrics(carry)

    return run
