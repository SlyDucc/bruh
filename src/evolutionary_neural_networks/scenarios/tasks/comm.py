"""Communication two-room task (ADR 0013 Stage C1). Scout sees fruit through
glass; listener behind a baffle hears only the signal. Lives are several trials; carries persist.
Layout rotates by `side` quarter turns. Material names live only here.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.io import BrainObs
from evolutionary_neural_networks.matter.agents.actions import apply_actions
from evolutionary_neural_networks.matter.agents.bodies import apply_body_effects, compute_grounded, resolve_burial
from evolutionary_neural_networks.matter.agents.senses import sense_all
from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.fluids.flow import refresh_flow
from evolutionary_neural_networks.matter.step import pass_rates_for_ticks, run_ticks
from evolutionary_neural_networks.matter.world import WorldConfig, WorldState
from evolutionary_neural_networks.scenarios.environments.ecosystem import material_id
from evolutionary_neural_networks.scenarios.tasks.grid_ops import (
    cells_from_material,
    rot_point,
    rotate_grid,
    rotate_mask,
    validate_square_side,
)

__all__ = ["build_comm_cells", "comm_chem", "food_side_draw", "make_comm_rollout", "signal_mutual_info_bits"]
EVAL_SEED_BASE, VAL_SEED_BASE, TRAIN_SEED_MOD = 50000, 51000, 10000
_FACING = {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}


def comm_chem(chem: Chemistry) -> Chemistry:
    """Return the chemistry with rot-free fruit and undiggable glass."""
    return chem.replace(
        max_age=chem.max_age.at[material_id(chem, "fruit")].set(0),
        hardness=chem.hardness.at[material_id(chem, "glass")].set(80.0),
    )


def _layout(grid: Config) -> tuple:
    """Return canonical (side 0) ranges; exact brief layout at 16 wide, compressed at 14."""
    n, cx = grid.size_x, grid.size_x // 2
    gz = 5 if n >= 16 else 4
    z0, z1 = gz + 1, gz + (5 if n >= 16 else 4)
    return (
        cx,
        gz,
        z0,
        z1,
        z1 + 1,
        z1 + 2,
        2,
        cx - 2,
        cx + 1,
        n - 3,
        cx - 2,
        cx + 1,
        gz - 2,
        gz - 1,
        (3, 4),
        (n - 5, n - 4),
        (cx - 4, cx - 2),
        (cx + 2, cx + 4),
    )


def _rot_facing(dx: int, dz: int, side: int) -> int:
    """Return the facing code of a canonical direction rotated by `side`."""
    return _FACING[((dx, dz), (-dx, -dz), (-dz, dx), (dz, -dx))[side]]


def build_comm_cells(
    grid: Config, chem: Chemistry, seed: int, side: int | None = None, food_side: int | None = None
) -> tuple[Cells, np.ndarray, dict]:
    """Build one rotated comm world. Canonical: scout booth south (glass at z=5), two sunken
    chambers split by a rock center wall, opaque baffle with two doorways, raised walkway.
    Fruit only in the `food_side` chamber (8 scatter + columns behind glass).
    Returns `(cells, spawn (2, 3) int32, meta)`."""
    validate_square_side(grid, "comm", 14, 8)
    rng = np.random.default_rng(int(seed))
    side = int(rng.integers(0, 4)) if side is None else int(side)
    food_side = int(rng.integers(0, 2)) if food_side is None else int(food_side)
    if side not in (0, 1, 2, 3) or food_side not in (0, 1):
        raise ValueError(f"side must be 0..3 and food_side 0..1, got {side}, {food_side}")
    n = grid.size_x
    (cx, gz, z0, z1, bz, walk_z0, wx0, wx1, ex0, ex1, bx0, bx1, bz0, bz1, door_w, door_e, col_w, col_e) = _layout(grid)
    material = np.array(initial_cells(grid, chem).material)
    soil, rock, air = material_id(chem, "soil"), material_id(chem, "rock"), material_id(chem, "air")
    fruit = material_id(chem, "fruit")
    material[1:-1, 1:3, 1:-1] = soil
    material[wx0 : wx1 + 1, 1:3, z0 : z1 + 1] = air
    material[ex0 : ex1 + 1, 1:3, z0 : z1 + 1] = air
    material[cx - 1 : cx + 1, 1:6, z0 : z1 + 1] = rock
    material[1:-1, 1:6, gz] = rock
    material[bx0 : bx1 + 1, 3:6, gz] = material_id(chem, "glass")
    material[wx0 : ex1 + 1, 1:6, bz] = rock
    for d0, d1 in (door_w, door_e):
        material[d0 : d1 + 1, 1:6, bz] = air
        # Shaft floor at y=2: the listener drops off it into the chamber,
        # but from the chamber floor the 2-high step (shaft fill plus
        # walkway floor) cannot be jumped or climbed.
        material[d0 : d1 + 1, 2, bz] = rock
    material[bx0 - 1, 3:6, bz0 : bz1 + 1] = rock
    material[bx1 + 1, 3:6, bz0 : bz1 + 1] = rock
    material[bx0 - 1 : bx1 + 2, 3:6, gz - 3] = rock
    fx0, fx1 = (wx0, wx1) if food_side == 0 else (ex0, ex1)
    cols = [(x, z) for x in range(fx0, fx1 + 1) for z in range(z0, z1 + 1)]
    for idx in rng.permutation(len(cols))[:8]:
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
    lx, lz = rot_point(cx, walk_z0, side, n)
    cells = cells_from_material(initial_cells(grid, chem), chem, material)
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
    """Return empirical `I(signal; food_side)` in bits, discretizing channels by sign."""
    sig = np.asarray(scout_sig_mean, dtype=np.float64)
    food = np.asarray(food_sides).astype(np.int64).reshape(-1)
    if sig.ndim != 2 or sig.shape[0] != food.shape[0] or sig.shape[0] == 0:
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
    return jax.random.bernoulli(jax.random.fold_in(key, 1000 + t), 0.5).astype(jnp.int32)


@dataclass(frozen=True)
class _CommCtx:
    """Trace-time context shared by the comm rollout helpers."""

    chem: Chemistry
    brain_scout: object
    brain_listener: object
    cfg: WorldConfig
    steps_per_trial: int
    trials: int
    n_sig: int
    fruit_id: int
    air_id: int


def _eligibility(fruit0, west, east):
    """Return `(elig, any3)`: refill-eligible fruit cells and chamber mask3d."""
    xs = jnp.arange(west.shape[0], dtype=jnp.float32)[:, None]
    zs = jnp.arange(west.shape[1], dtype=jnp.float32)[None, :]

    def cent(mask, vals):
        return (mask * vals).sum() / jnp.maximum(mask.sum().astype(jnp.float32), 1.0)

    use_x = jnp.abs(cent(west, xs) - cent(east, xs)) >= jnp.abs(cent(west, zs) - cent(east, zs))
    flipped = jnp.where(use_x, jnp.flip(fruit0, axis=0), jnp.flip(fruit0, axis=2))
    elig = fruit0 | flipped
    for _ax in (0, 2):  # scout-axis mirror is grid flip rolled by one; union covers both
        elig = elig | jnp.roll(flipped, 1, axis=_ax) | jnp.roll(flipped, -1, axis=_ax)
    any3 = jnp.broadcast_to((west | east)[:, None, :], fruit0.shape)
    return elig, any3


def _trial_reset(st, side_new, ctx, template, spawn_pos, init_facing, elig, any3, west, east):
    """Reset bodies to spawn and refill fruit for `side_new`; carries persist."""
    chosen3 = jnp.broadcast_to(jnp.where(side_new == 0, west, east)[:, None, :], elig.shape)
    mat = jnp.where((st.cells.material == ctx.fruit_id) & any3, jnp.uint8(ctx.air_id), st.cells.material)
    mat = jnp.where(elig & chosen3, jnp.uint8(ctx.fruit_id), mat)
    temp = jnp.where(any3, ctx.chem.start_temp[mat].astype(jnp.bfloat16), st.cells.temp)
    cells = st.cells.replace(material=mat, temp=temp, age=jnp.where(any3, jnp.zeros_like(st.cells.age), st.cells.age))
    cells = refresh_flow(cells, ctx.chem, (mat != st.cells.material) | (temp != st.cells.temp))
    fresh = template.replace(pos=spawn_pos, facing=init_facing, alive=jnp.ones_like(template.alive))
    if hasattr(template, "signal"):
        fresh = fresh.replace(signal=jnp.zeros_like(template.signal))
    return st.replace(cells=cells, bodies=fresh.replace(grounded=compute_grounded(fresh, cells, ctx.chem)))


def _comm_step(st, c_s, c_l, offset, genome_s, genome_l, ctx):
    """Advance one comm tick with scout/listener brains; return food and alive."""
    chem, cfg = ctx.chem, ctx.cfg
    alive = st.bodies.alive
    spatial, scalar, aim = sense_all(st.cells, st.bodies, chem, cfg.body)
    obs = BrainObs(spatial, scalar, aim, st.last_reward_delta, jnp.zeros((2,), jnp.bool_))
    act_s, next_s = ctx.brain_scout.apply(genome_s, c_s, jax.tree.map(lambda x: x[0], obs))
    act_l, next_l = ctx.brain_listener.apply(genome_l, c_l, jax.tree.map(lambda x: x[1], obs))
    width = max(int(act_s.logits.shape[0]), int(act_l.logits.shape[0]))
    pad = lambda lg: lg if int(lg.shape[0]) >= width else jnp.pad(lg, (0, width - int(lg.shape[0])))  # noqa: E731
    logits = jnp.where(alive[:, None], jnp.stack([pad(act_s.logits), pad(act_l.logits)]), 0.0)
    next_s = jax.tree.map(lambda n_, o: jnp.where(alive[0], n_, o), next_s, c_s)
    next_l = jax.tree.map(lambda n_, o: jnp.where(alive[1], n_, o), next_l, c_l)
    next_key, act_key, phys_key = jax.random.split(st.key, 3)
    e_b, h_b = st.bodies.energy, st.bodies.health
    cells1, bodies1, expected = apply_actions(st.cells, st.bodies, logits, chem, cfg.body, act_key)
    food = jnp.where(bodies1.health < h_b, 0.0, jnp.maximum(bodies1.energy - e_b + expected, jnp.float32(0.0)))
    rates = pass_rates_for_ticks(cfg.physics_ticks) if cfg.use_pass_rates else None
    cells2 = run_ticks(
        cells1, chem, phys_key, st.tick, cfg.physics_ticks, rates=rates, rate_tick=offset * cfg.physics_ticks
    )
    bodies2, crush = resolve_burial(bodies1, cells2, chem, cfg.body)
    bodies3, reward = apply_body_effects(bodies2, cells2, chem, cfg.body, e_b, h_b, expected, crush)
    new_state = WorldState(
        cells=cells2,
        bodies=bodies3,
        brain_carry=st.brain_carry,
        last_reward_delta=reward,
        tick=st.tick + jnp.asarray(cfg.physics_ticks, jnp.int32),
        step=st.step + jnp.asarray(1, jnp.int32),
        key=next_key,
    )
    return new_state, next_s, next_l, food.astype(jnp.float32), bodies3.alive


def _scan_update(
    carry, offset, ctx, genome_s, genome_l, rng_key, west, east, elig, any3, template, spawn_pos, init_facing
):
    """Advance one scan step; seal choice at entry and reset ended trials."""
    cur, c_s, c_l, tidx, sit, side, acc, chosen, correct, tf, tc, tch, seq, alive_sum, sig_sum = carry
    nxt, c_s, c_l, food, alive_now = _comm_step(cur, c_s, c_l, offset, genome_s, genome_l, ctx)
    sig = nxt.bodies.signal[0, : ctx.n_sig] if hasattr(nxt.bodies, "signal") else jnp.zeros((ctx.n_sig,), jnp.float32)
    acc = acc + food[1]
    pos = nxt.bodies.pos[1]
    in_w = west[jnp.clip(pos[0], 0, west.shape[0] - 1), jnp.clip(pos[2], 0, west.shape[1] - 1)]
    in_e = east[jnp.clip(pos[0], 0, west.shape[0] - 1), jnp.clip(pos[2], 0, west.shape[1] - 1)]
    entered = in_w | in_e
    entered_correct = (in_w & (side == 0)) | (in_e & (side == 1))
    first_entry = entered & ~chosen
    chosen, correct = chosen | entered, correct | (first_entry & entered_correct)
    end = ((acc >= 1.0) | (sit >= ctx.steps_per_trial - 1)) & (tidx < ctx.trials)
    idx, nidx = jnp.clip(tidx, 0, ctx.trials - 1), tidx + 1
    tf = tf.at[idx].set(jnp.where(end, acc, tf[idx]))
    tc = tc.at[idx].set(jnp.where(end, correct, tc[idx]))
    tch = tch.at[idx].set(jnp.where(end, chosen, tch[idx]))
    drawn = food_side_draw(rng_key, nidx)
    take = end & (nidx < ctx.trials)
    nclip = jnp.clip(nidx, 0, ctx.trials - 1)
    seq = seq.at[nclip].set(jnp.where(take, drawn, seq[nclip]))
    side_next = jnp.where(take, drawn, side)
    reset = lambda st: _trial_reset(st, side_next, ctx, template, spawn_pos, init_facing, elig, any3, west, east)  # noqa: E731
    nxt = jax.lax.cond(end, reset, lambda st: st, nxt)
    zero_b = jnp.zeros((), jnp.bool_)
    tidx2, sit2 = jnp.where(end, nidx, tidx), jnp.where(end, jnp.int32(0), sit + 1)
    acc2, ch2, co2 = (
        jnp.where(end, jnp.float32(0.0), acc),
        jnp.where(end, zero_b, chosen),
        jnp.where(end, zero_b, correct),
    )
    al2, sg2 = alive_sum + alive_now.astype(jnp.float32), sig_sum + sig.astype(jnp.float32)
    return (nxt, c_s, c_l, tidx2, sit2, side_next, acc2, ch2, co2, tf, tc, tch, seq, al2, sg2), None


def _finalize_metrics(final, total):
    """Return rollout metrics from the scanned final carry."""
    tf, tc, tch, seq = final[9], final[10], final[11], final[12]
    return tf.sum(), final[13], final[14] / jnp.float32(total), tc[-1], tch[-1], tc, tf, seq, final[2]


def prepare_trial_scan(state, genome_s, genome_l, west, east, food0, rng_key, ctx):
    """Share the initial carry and trial transition between evaluation and playback."""
    if int(state.bodies.pos.shape[0]) != 2:
        raise ValueError("comm rollout needs exactly 2 agents (scout, listener)")
    spawn_pos, init_facing = state.bodies.pos, state.bodies.facing
    template = state.bodies  # fresh bodies at spawn: zero inventory, full energy/health
    carry_s = ctx.brain_scout.initialize_carry(jax.random.split(state.key, 2)[1], None)
    carry_l = jax.tree.map(lambda x: x[1], state.brain_carry)
    fruit0 = state.cells.material == ctx.fruit_id
    elig, any3 = _eligibility(fruit0, west, east)
    side0 = food0.astype(jnp.int32)
    zero_b = jnp.zeros((), jnp.bool_)
    zf, zb = jnp.zeros((ctx.trials,), jnp.float32), jnp.zeros((ctx.trials,), jnp.bool_)
    seq0 = jnp.zeros((ctx.trials,), jnp.int32).at[0].set(side0)
    init = (
        state,
        carry_s,
        carry_l,
        jnp.int32(0),
        jnp.int32(0),
        side0,
        jnp.float32(0.0),
        zero_b,
        zero_b,
        zf,
        zb,
        zb,
        seq0,
        jnp.zeros((2,), jnp.float32),
        jnp.zeros((ctx.n_sig,), jnp.float32),
    )
    total = ctx.steps_per_trial * ctx.trials

    def scan_body(carry, offset):
        return _scan_update(
            carry, offset, ctx, genome_s, genome_l, rng_key, west, east, elig, any3, template, spawn_pos, init_facing
        )

    return init, scan_body, total


def _one_world(state, genome_s, genome_l, west, east, food0, rng_key, ctx):
    init, scan_body, total = prepare_trial_scan(state, genome_s, genome_l, west, east, food0, rng_key, ctx)
    final, _ = jax.lax.scan(scan_body, init, jnp.arange(total, dtype=jnp.int32), unroll=1)
    return _finalize_metrics(final, total)


def trial_context(chem: Chemistry, brain_scout, brain_listener, cfg: WorldConfig, steps_per_trial: int, trials: int):
    """Build the rollout context that `prepare_trial_scan` needs, for evaluation and viewer playback."""
    return _CommCtx(
        chem=chem,
        brain_scout=brain_scout,
        brain_listener=brain_listener,
        cfg=cfg,
        steps_per_trial=int(steps_per_trial),
        trials=int(trials),
        n_sig=max(1, int(getattr(cfg.body, "signal_channels", 0) or 0)),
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
    rng_keys=None,
):
    """Return a jitted multi-trial rollout returning `(group_food, alive_steps, scout_sig_mean,
    chose_correct, chose_any, trial_correct, trial_food, food_side_seq, final_listener_carry)`.
    Scout brain drives agent 0, listener agent 1 (listener carry from `state.brain_carry[1]`;
    scout carry inits from `state.key`). Choice seals at first chamber entry; the first eat
    (`trial_food >= 1`: one fruit nets 60, while a non-eating step's food is a ~1e-6 residual)
    or timeout ends a trial: bodies reset, fruit refills for the redrawn side
    (`food_side_draw(rng_keys[w], t)`), carries persist."""
    steps_per_trial, trials = int(steps_per_trial), int(trials)
    if steps_per_trial < 1 or trials < 1:
        raise ValueError("steps_per_trial and trials must be 1 or more")
    if trials > 1 and rng_keys is None:
        raise ValueError("rng_keys is required when trials > 1")
    rng_arr = None if rng_keys is None else jnp.asarray(rng_keys)
    ctx = trial_context(chem, brain_scout, brain_listener, cfg, steps_per_trial, trials)

    def one_world(state, genome_s, genome_l, west, east, food0, rng_key):
        return _one_world(state, genome_s, genome_l, west, east, food0, rng_key, ctx)

    @jax.jit
    def run(states, scout_genomes, listener_genomes, west_masks, east_masks, food_sides):
        keys = rng_arr if rng_arr is not None else jnp.zeros((int(states.bodies.pos.shape[0]), 2), jnp.uint32)
        return jax.vmap(one_world, in_axes=(0, 0, 0, 0, 0, 0, 0))(
            states, scout_genomes, listener_genomes, west_masks, east_masks, food_sides, keys
        )

    return run
