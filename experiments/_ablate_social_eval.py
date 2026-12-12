"""Trace recording and social ablation evaluation for `ablate_social.py`.

Runs clonal group episodes that log message streams, food and bot
directions, and neighbour distances, then summarises them into the
ADR 0005 metrics (shuffled-message ablation, mutual information,
and group geometry) used by the `ablate_social.py` report.
"""

from __future__ import annotations

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.bench.arena import SEED_OFFSET, Arena
from evolutionary_neural_networks.brains import growing
from evolutionary_neural_networks.brains.reference import food_grid


@dataclasses.dataclass(frozen=True)
class _TraceCtx:
    """Static per-arena values shared by the traced episode functions."""

    arena: Arena
    cfg: dict
    k: int
    c: int
    cell: float
    world_size: float
    half: float
    vis_cells: float
    scout_vis_cells: float
    hear_cells: float
    has_cues: bool
    dx_g: jax.Array
    dy_g: jax.Array
    group: dict


def _make_ctx(arena: Arena, genome: dict) -> _TraceCtx:
    """Build the trace context from the arena config and genome template."""
    cfg = arena.config
    k = arena.num_alive
    cell = float(cfg["CELL_SIZE"])
    world_size = float(cfg["MAP_SIZE"]) * cell
    r = int(cfg["TERRAIN_VIEW_RANGE"])
    r_vis = int(cfg.get("VISION_RANGE", 0))
    r_scout = int(cfg.get("SCOUT_VISION_RANGE", 0))
    vis_cells = (float(r_vis) + 0.5) if r_vis > 0 else float(r) + 0.5
    scout_vis_cells = (float(r_scout) + 0.5) if r_scout > 0 else vis_cells
    offsets = jnp.arange(-r, r + 1)
    dy_g, dx_g = jnp.meshgrid(offsets, offsets, indexing="ij")
    group = jax.tree.map(lambda x: jnp.broadcast_to(x, (k, *jnp.shape(x))), genome)
    return _TraceCtx(
        arena=arena,
        cfg=cfg,
        k=k,
        c=growing.growing_msg_channels(cfg),
        cell=cell,
        world_size=world_size,
        half=0.5 * world_size,
        vis_cells=vis_cells,
        scout_vis_cells=scout_vis_cells,
        hear_cells=float(cfg.get("HEAR_RANGE", 0.0)),
        has_cues=bool(cfg.get("FOOD_CUES", False)),
        dx_g=dx_g,
        dy_g=dy_g,
        group=group,
    )


def _init_group_state(ctx: _TraceCtx, key):
    """Initialise a world state with the first k slots alive as clonal group members."""
    ws = ctx.arena.world.initialize(key)
    a = ws.agent_states
    n = a.alive.shape[0]
    alive = jnp.arange(n) < ctx.k
    idx = jnp.minimum(jnp.arange(n), ctx.k - 1)
    gp = jax.tree.map(lambda x: x[idx], ctx.group)
    a = a.replace(alive=alive, energy=jnp.where(alive, ctx.cfg["INITIAL_ENERGY"], 0.0), genome_params=gp)
    return ws.replace(agent_states=a, t=jnp.int32(ws.t))


def _one_obs(ctx: _TraceCtx, ws, i):
    """Return food and predator quadrants (0 none, 1..4) for agent i in state `ws`."""
    st = jax.tree.map(lambda x: x[i], ws.agent_states)
    obs, _ = ctx.arena.world.agent.collect_obs(st, i, ws)
    fg = food_grid(obs, ctx.cfg)
    best_idx = jnp.argmax(fg)
    best_val = fg.reshape(-1)[best_idx]
    fx = ctx.dx_g.reshape(-1)[best_idx]
    fy = ctx.dy_g.reshape(-1)[best_idx]
    # 0 = no food in view; 1..4 = quadrant (+/+, -/+, +/-, -/-)
    quad = jnp.where(
        best_val > 1.0,
        1 + (fx < 0).astype(jnp.int32) + 2 * (fy < 0).astype(jnp.int32),
        jnp.int32(0),
    )
    # Predator direction if living bots exist (0 = none/out of sight, 1..4 = quadrant)
    if ws.bot_states.alive.shape[0] > 0:
        bdx = (ws.bot_states.pos_x - st.pos_x + ctx.half) % ctx.world_size - ctx.half
        bdy = (ws.bot_states.pos_y - st.pos_y + ctx.half) % ctx.world_size - ctx.half
        bdist = jnp.hypot(bdx, bdy) + (1.0 - ws.bot_states.alive) * 1e6
        bi = jnp.argmin(bdist)
        my_vis = jnp.where(i == 0, ctx.scout_vis_cells, ctx.vis_cells)
        b_near = bdist[bi] <= (my_vis * ctx.cell)
        bquad = jnp.where(
            b_near,
            1 + (bdx[bi] < 0).astype(jnp.int32) + 2 * (bdy[bi] < 0).astype(jnp.int32),
            jnp.int32(0),
        )
    else:
        bquad = jnp.int32(0)
    return quad, bquad


def _step_trace(ctx: _TraceCtx, ws, _):
    """One traced life step: observe quadrants, step the world, record the trace tuple."""
    k, c = ctx.k, ctx.c
    f_quad, b_quad = jax.vmap(lambda i: _one_obs(ctx, ws, i))(jnp.arange(k))
    pol_bin = (ws.base_terrain.bits[2, 0] > 0.0).astype(jnp.int32)
    ws, metrics = ctx.arena.world.step(ws, None)
    s = ws.agent_states
    # Pairwise distances among slots 0..k-1 (cells)
    px = s.pos_x[:k]
    py = s.pos_y[:k]
    dx = (px[:, None] - px[None, :] + ctx.half) % ctx.world_size - ctx.half
    dy = (py[:, None] - py[None, :] + ctx.half) % ctx.world_size - ctx.half
    dist_c = jnp.hypot(dx, dy) / ctx.cell
    al = s.alive[:k]
    valid_pair = al[:, None] & al[None, :] & (~jnp.eye(k, dtype=bool))
    nn_dist = jnp.where(valid_pair, dist_c, jnp.inf).min(axis=1)
    has_ally = jnp.any(valid_pair, axis=1)
    msg_out = s.self_message[:k, :c]
    other_in = s.other_message[:k, :c]
    hit_val = s.last_action[:k, 4]  # Action.to_repr index 4 is hit
    pred_kills = metrics.get("pred_kills", jnp.asarray(0.0, jnp.float32))
    pred_dmg = metrics.get("pred_damage", jnp.asarray(0.0, jnp.float32))
    traces = (
        metrics["eat_gain"][:k],
        al.astype(jnp.float32),
        msg_out,
        other_in,
        f_quad,
        b_quad,
        jnp.where(has_ally, nn_dist, -1.0),
        hit_val,
        pred_kills,
        pred_dmg,
        pol_bin,
    )
    return ws, traces


def _run_trace(ctx: _TraceCtx, key):
    """Run one seed's traced episode and return the per-step trace leaves."""
    _, traces = jax.lax.scan(functools.partial(_step_trace, ctx), _init_group_state(ctx, key), None, ctx.arena.steps)
    return traces  # each leaf has shape (steps, k, ...)


def _run_traces(ctx: _TraceCtx, seeds: list[int], batch: int) -> list:
    """Run traced episodes over batched seeds and merge the 11 trace leaves."""
    run_vmap = jax.jit(jax.vmap(functools.partial(_run_trace, ctx)))
    outs = []
    for start in range(0, len(seeds), batch):
        part = seeds[start : start + batch]
        keys = jnp.stack([jax.random.PRNGKey(SEED_OFFSET + s) for s in part])
        outs.append([np.asarray(x) for x in jax.device_get(run_vmap(keys))])
    return [np.concatenate([o[i] for o in outs], axis=0) for i in range(11)]


def _shuffled_step(ctx: _TraceCtx, ws, msgs_t):
    """One shuffled-message step: overwrite messages with yoked values, then step."""
    s_msg_t, o_msg_t = msgs_t
    sm = ws.agent_states.self_message.at[: ctx.k, : ctx.c].set(s_msg_t)
    om = ws.agent_states.other_message.at[: ctx.k, : ctx.c].set(o_msg_t)
    ws = ws.replace(agent_states=ws.agent_states.replace(self_message=sm, other_message=om))
    ws, metrics = ctx.arena.world.step(ws, None)
    return ws, (metrics["eat_gain"][: ctx.k], ws.agent_states.alive[: ctx.k].astype(jnp.float32))


def _run_shuffled_trace(ctx: _TraceCtx, key, sh_self, sh_other):
    """Run one seed with messages replayed from the next seed and return food/alive sums."""
    scan = jax.lax.scan(functools.partial(_shuffled_step, ctx), _init_group_state(ctx, key), (sh_self, sh_other))
    _, (f_sh, al_sh) = scan
    return f_sh.sum(axis=0), al_sh.sum(axis=0)


def _run_shuffled(ctx: _TraceCtx, seeds: list[int], batch: int, msg_out, other_in):
    """Replay recorded messages rolled by one seed and return per-episode food and alive arrays."""
    shifted_self = jnp.asarray(np.roll(msg_out, 1, axis=0))
    shifted_other = jnp.asarray(np.roll(other_in, 1, axis=0))
    orig_collect = ctx.arena.world.agent.collect_obs
    sh_vmap = jax.jit(jax.vmap(functools.partial(_run_shuffled_trace, ctx)))
    sh_foods, sh_alives = [], []
    for start in range(0, len(seeds), batch):
        part = seeds[start : start + batch]
        keys = jnp.stack([jax.random.PRNGKey(SEED_OFFSET + s) for s in part])
        f_part, al_part = jax.device_get(
            sh_vmap(keys, shifted_self[start : start + batch], shifted_other[start : start + batch])
        )
        sh_foods.append(np.asarray(f_part))
        sh_alives.append(np.asarray(al_part))
    ctx.arena.world.agent.collect_obs = orig_collect
    return np.concatenate(sh_foods, axis=0), np.concatenate(sh_alives, axis=0)


def _wrap_msg_zero(arena: Arena) -> None:
    """Replaces arena.world.agent.collect_obs so received self/other messages are zeroed."""
    cfg = arena.config
    self_msg_off = 4 + int(cfg["ACTION_REP_SIZE"]) + int(cfg["ID_SIZE"])
    other_msg_off = self_msg_off + int(cfg["MESSAGE_SIZE"])
    c = growing.growing_msg_channels(cfg)
    orig_collect = arena.world.agent.collect_obs

    def collect_msg_zero(own_state, own_idx, world_state):
        obs, infos = orig_collect(own_state, own_idx, world_state)
        self_obs = obs.self.at[other_msg_off : other_msg_off + c].set(0.0)
        agents = obs.agents.at[:, self_msg_off:other_msg_off].set(0.0)
        # Re-hide invisible silent neighbours (energy == 0 -> log(1e-4)): zero dx/dy if only detectable via call.
        seen = (jnp.exp(agents[:, 0]) - 1e-4) > 1e-3
        agents = agents.at[:, 2].set(jnp.where(seen, agents[:, 2], 0.0))
        agents = agents.at[:, 3].set(jnp.where(seen, agents[:, 3], 0.0))
        return dataclasses.replace(obs, **{"self": self_obs, "agents": agents}), infos

    arena.world.agent.collect_obs = collect_msg_zero
    arena._run = jax.jit(jax.vmap(arena._run_one))
    arena._run_grp = jax.jit(jax.vmap(arena._run_group))


def _mutual_info_bits(x: np.ndarray, y: np.ndarray, n_x: int, n_y: int) -> tuple[float, float]:
    """Empirical MI in bits (Miller-Madow corrected) and a permutation-shuffled null estimate."""
    n = len(x)
    if n < 10:
        return 0.0, 0.0

    def _raw_mi(xv, yv):
        joint = np.zeros((n_x, n_y), dtype=np.float64)
        np.add.at(joint, (xv, yv), 1.0)
        p_xy = joint / n
        p_x = p_xy.sum(axis=1, keepdims=True)
        p_y = p_xy.sum(axis=0, keepdims=True)
        nz = p_xy > 0
        mi = float(np.sum(p_xy[nz] * np.log2(p_xy[nz] / (p_x * p_y)[nz])))
        # Miller-Madow finite-sample correction
        df = max(0, int(nz.sum()) - int((p_x > 0).sum()) - int((p_y > 0).sum()) + 1)
        return max(0.0, mi - df / (2.0 * n * np.log(2.0)))

    rng = np.random.default_rng(0)
    return _raw_mi(x, y), _raw_mi(x, rng.permutation(y))


def _msg_bins(m_live, c: int):
    """Discretise the two message channels into 9 bins (-0.1/0.1 thresholds)."""
    b0 = np.where(m_live[:, 0] < -0.1, 0, np.where(m_live[:, 0] > 0.1, 2, 1))
    b1 = np.where(m_live[:, 1] < -0.1, 0, np.where(m_live[:, 1] > 0.1, 2, 1)) if c > 1 else np.zeros_like(b0)
    return b0 * 3 + b1


def _geometry_mi(ctx: _TraceCtx, alive, nn_dist, msg_out, f_quad, b_quad, pol_bin) -> dict:
    """Compute neighbour geometry and message mutual information over living steps."""
    live_mask = alive > 0.5
    has_ally_mask = live_mask & (nn_dist >= 0.0)
    mean_nn = float(nn_dist[has_ally_mask].mean()) if has_ally_mask.any() else float("nan")
    frac_vis = float((nn_dist[has_ally_mask] <= ctx.vis_cells).mean()) if has_ally_mask.any() else 0.0
    frac_hear = (
        float((nn_dist[has_ally_mask] <= ctx.hear_cells).mean())
        if (has_ally_mask.any() and ctx.hear_cells > 0)
        else 0.0
    )
    # Discretize msg_out (2 channels -> 3x3 = 9 bins) and compute Miller-Madow MI + shuffled-null MI.
    m_live = msg_out[live_mask]
    msg_bin = _msg_bins(m_live, ctx.c)
    mi_food, mi_food_null = _mutual_info_bits(msg_bin, f_quad[live_mask], n_x=9, n_y=5)
    mi_pred, mi_pred_null = _mutual_info_bits(msg_bin, b_quad[live_mask], n_x=9, n_y=5)
    if ctx.has_cues:
        live0 = alive[:, :, 0] > 0.5
        m0 = msg_out[:, :, 0, :][live0]
        mi_pol, mi_pol_null = _mutual_info_bits(_msg_bins(m0, ctx.c), pol_bin[live0], n_x=9, n_y=2)
    else:
        mi_pol, mi_pol_null = 0.0, 0.0
    return {
        "nn_dist_cells": mean_nn,
        "frac_in_vision": frac_vis,
        "frac_in_hearing": frac_hear,
        "mi_food_bits": mi_food,
        "mi_food_null_bits": mi_food_null,
        "mi_pred_bits": mi_pred,
        "mi_pred_null_bits": mi_pred_null,
        "mi_polarity_bits": mi_pol,
        "mi_polarity_null_bits": mi_pol_null,
        "msg_std": float(np.std(m_live)) if len(m_live) > 0 else 0.0,
    }


def _episode_summary(ctx: _TraceCtx, merged: list, food_shuffled, alive_shuffled) -> dict:
    """Reduce merged trace leaves and shuffled sums into the per-genome metric dict."""
    eat, alive, msg_out, other_in, f_quad, b_quad, nn_dist, hit_val, pred_kills, pred_dmg, pol_bin = merged
    _ = other_in
    geo = _geometry_mi(ctx, alive, nn_dist, msg_out, f_quad, b_quad, pol_bin)
    live_mask = alive > 0.5
    eat_ep = eat.sum(axis=1)  # (S, k)
    alive_ep = alive.sum(axis=1)  # (S, k)
    k = ctx.k
    return {
        "food_full": float(eat_ep.mean()),
        "food_shuffled": float(food_shuffled.mean()),
        "steps_alive": float(alive_ep.mean()),
        "role0_food_full": float(eat_ep[:, 0].mean()),
        "role1_food_full": float(eat_ep[:, 1:].mean()) if k > 1 else float("nan"),
        "role0_food_shuffled": float(food_shuffled[:, 0].mean()),
        "role1_food_shuffled": float(food_shuffled[:, 1:].mean()) if k > 1 else float("nan"),
        "role0_alive_full": float(alive_ep[:, 0].mean()),
        "role1_alive_full": float(alive_ep[:, 1:].mean()) if k > 1 else float("nan"),
        "role0_alive_shuffled": float(alive_shuffled[:, 0].mean()),
        "role1_alive_shuffled": float(alive_shuffled[:, 1:].mean()) if k > 1 else float("nan"),
        **geo,
        "hit_mean": float(hit_val[live_mask].mean()) if live_mask.any() else 0.0,
        "pred_kills_per_ep": float(pred_kills.sum(axis=1).mean()),
        "pred_damage_per_ep": float(pred_dmg.sum(axis=1).mean()),
    }


def _record_and_eval_episode(arena: Arena, genome: dict, seeds: list[int], *, batch: int = 64) -> dict:
    """Runs clonal group episodes and logs message streams, food/bot directions, and neighbour distances."""
    ctx = _make_ctx(arena, genome)
    merged = _run_traces(ctx, seeds, batch)
    food_shuffled, alive_shuffled = _run_shuffled(ctx, seeds, batch, merged[2], merged[3])
    return _episode_summary(ctx, merged, food_shuffled, alive_shuffled)
