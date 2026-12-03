"""Social complexity metrics and message ablations for ADR 0005 (`coop-v1`, `pred-v1`).

Computes all five ADR 0005 metrics on held-out benchmark seeds `0..seeds-1` for top-K `growing` elites:
1. Message ablation drop: `full` vs `msg_zero` (received messages zeroed) and `msg_shuffled` (messages yoked from
   another seed), plus `learning_off`.
2. Signal-world mutual information: `I(msg; food_dir)` (and `I(msg; predator_dir)` when bots exist) in bits, with
   Miller-Madow correction and permutation-shuffled null baseline.
3. Group geometry: mean nearest-neighbour distance (cells) and fraction of living steps with >=1 ally inside
   vision (`r_vis`) and hearing (`r_hear`) range.
4. Cooperative gain vs solo: exact same checkpoint scored in the group benchmark vs its solo `-ctrl` benchmark.
5. Unconfounded social brain delta: active connections, hidden neurons, and social-I/O synapse counts against the
   matched-input control run (`--ctrl`).

Usage:
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 .venv/bin/python experiments/ablate_social.py \
        --coop runs/es-grow-coop1-.../genomes-best.npz \
        --ctrl runs/es-grow-coop1-ctrl-.../genomes-best.npz \
        --benchmark coop-v1 --ctrl-benchmark coop-v1-ctrl --seeds 32 --top 8
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks import snapshot
from evolutionary_neural_networks.bench.arena import SEED_OFFSET, Arena
from evolutionary_neural_networks.brains import growing
from evolutionary_neural_networks.brains.reference import food_grid


def _load_top(path: str, top_k: int) -> tuple[dict, dict, dict]:
    data = snapshot.load_genomes(path)
    gp = jax.tree.map(
        lambda a: jnp.asarray(a[:top_k]), growing.upgrade_genome(data["genome_params"]["params"]["growing"])
    )
    return gp, data["config"], data.get("meta", {})


def _social_wiring_stats(gp: dict, cfg: dict) -> dict[str, float]:
    """Counts total active connections, hidden neurons, and synapses touching social inputs/outputs."""
    n_out = growing.growing_n_outputs(cfg)
    conns, hid = growing.network_size(gp, n_out=n_out)
    cm = np.asarray(gp["conn_mask"])  # (K, M, N_nodes)
    nm = np.asarray(gp["node_mask"])  # (K, M)
    h_max = nm.shape[-1] - n_out
    n_in = cm.shape[-1] - nm.shape[-1]
    src = np.concatenate([np.ones((*nm.shape[:-1], n_in), dtype=np.float32), (nm > 0.5).astype(np.float32)], axis=-1)
    eff = (cm > 0.5).astype(np.float32) * (nm > 0.5).astype(np.float32)[:, :, None] * src[:, None, :]
    # Base inputs: 0..base_in-1; social inputs: base_in..soc_end-1; pred (+4), carry (+3), asym_cue (+2) at tail.
    has_pred = growing.predators_enabled(cfg)
    has_carry = growing.carry_enabled(cfg)
    has_asym = growing.asym_cue_enabled(cfg)
    base_in = (2 * int(cfg["VISION_RANGE"]) + 1) ** 2 + 2 if growing.crop_vision_enabled(cfg) else 83
    tail_in = (4 if has_pred else 0) + (3 if has_carry else 0) + (2 if has_asym else 0)
    soc_end = n_in - tail_in
    pred_start = soc_end
    pred_end = pred_start + (4 if has_pred else 0)
    tail_out = (1 if has_pred else 0) + (1 if has_carry else 0)
    msg_end = h_max + n_out - tail_out
    hit_end = msg_end + (1 if has_pred else 0)
    from_social_in = eff[:, :, base_in:soc_end].sum(axis=(1, 2))
    from_pred_in = eff[:, :, pred_start:pred_end].sum(axis=(1, 2)) if has_pred else np.zeros(len(conns))
    to_msg_out = eff[:, h_max + 4 : msg_end, :].sum(axis=(1, 2))
    to_hit_out = eff[:, msg_end:hit_end, :].sum(axis=(1, 2)) if has_pred else np.zeros(len(conns))
    return {
        "conns_mean": float(np.mean(conns)),
        "conns_min": float(np.min(conns)),
        "conns_max": float(np.max(conns)),
        "hidden_mean": float(np.mean(hid)),
        "hidden_min": float(np.min(hid)),
        "hidden_max": float(np.max(hid)),
        "from_social_in_mean": float(np.mean(from_social_in)),
        "from_pred_in_mean": float(np.mean(from_pred_in)),
        "to_msg_out_mean": float(np.mean(to_msg_out)),
        "to_hit_out_mean": float(np.mean(to_hit_out)),
    }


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


def _record_and_eval_episode(arena: Arena, genome: dict, seeds: list[int], *, batch: int = 64) -> dict:
    """Runs clonal group episodes and logs message streams, food/bot directions, and neighbour distances."""
    k = arena.num_alive
    cfg = arena.config
    cell = float(cfg["CELL_SIZE"])
    world_size = float(cfg["MAP_SIZE"]) * cell
    half = 0.5 * world_size
    r = int(cfg["TERRAIN_VIEW_RANGE"])
    r_vis = int(cfg.get("VISION_RANGE", 0))
    r_scout = int(cfg.get("SCOUT_VISION_RANGE", 0))
    vis_cells = (float(r_vis) + 0.5) if r_vis > 0 else float(r) + 0.5
    scout_vis_cells = (float(r_scout) + 0.5) if r_scout > 0 else vis_cells
    hear_cells = float(cfg.get("HEAR_RANGE", 0.0))
    has_cues = bool(cfg.get("FOOD_CUES", False))
    c = growing.growing_msg_channels(cfg)
    self_msg_off = 4 + int(cfg["ACTION_REP_SIZE"]) + int(cfg["ID_SIZE"])
    other_msg_off = self_msg_off + int(cfg["MESSAGE_SIZE"])
    offsets = jnp.arange(-r, r + 1)
    dy_g, dx_g = jnp.meshgrid(offsets, offsets, indexing="ij")

    group = jax.tree.map(lambda x: jnp.broadcast_to(x, (k, *jnp.shape(x))), genome)

    def run_trace(key):
        ws = arena.world.initialize(key)
        a = ws.agent_states
        n = a.alive.shape[0]
        alive = jnp.arange(n) < k
        idx = jnp.minimum(jnp.arange(n), k - 1)
        gp = jax.tree.map(lambda x: x[idx], group)
        a = a.replace(alive=alive, energy=jnp.where(alive, cfg["INITIAL_ENERGY"], 0.0), genome_params=gp)
        ws = ws.replace(agent_states=a, t=jnp.int32(ws.t))

        def step_fn(ws, _):
            # Inspect observations for living agents 0..k-1 before stepping.
            def one_obs(i):
                st = jax.tree.map(lambda x: x[i], ws.agent_states)
                obs, _ = arena.world.agent.collect_obs(st, i, ws)
                fg = food_grid(obs, cfg)
                best_idx = jnp.argmax(fg)
                best_val = fg.reshape(-1)[best_idx]
                fx = dx_g.reshape(-1)[best_idx]
                fy = dy_g.reshape(-1)[best_idx]
                # 0 = no food in view; 1..4 = quadrant (+/+, -/+, +/-, -/-)
                quad = jnp.where(
                    best_val > 1.0,
                    1 + (fx < 0).astype(jnp.int32) + 2 * (fy < 0).astype(jnp.int32),
                    jnp.int32(0),
                )
                # Predator direction if living bots exist (0 = none/out of sight, 1..4 = quadrant)
                if ws.bot_states.alive.shape[0] > 0:
                    bdx = (ws.bot_states.pos_x - st.pos_x + half) % world_size - half
                    bdy = (ws.bot_states.pos_y - st.pos_y + half) % world_size - half
                    bdist = jnp.hypot(bdx, bdy) + (1.0 - ws.bot_states.alive) * 1e6
                    bi = jnp.argmin(bdist)
                    my_vis = jnp.where(i == 0, scout_vis_cells, vis_cells)
                    b_near = bdist[bi] <= (my_vis * cell)
                    bquad = jnp.where(
                        b_near,
                        1 + (bdx[bi] < 0).astype(jnp.int32) + 2 * (bdy[bi] < 0).astype(jnp.int32),
                        jnp.int32(0),
                    )
                else:
                    bquad = jnp.int32(0)
                return quad, bquad

            f_quad, b_quad = jax.vmap(one_obs)(jnp.arange(k))
            pol_bin = (ws.base_terrain.bits[2, 0] > 0.0).astype(jnp.int32)
            ws, metrics = arena.world.step(ws, None)
            s = ws.agent_states
            # Pairwise distances among slots 0..k-1 (cells)
            px = s.pos_x[:k]
            py = s.pos_y[:k]
            dx = (px[:, None] - px[None, :] + half) % world_size - half
            dy = (py[:, None] - py[None, :] + half) % world_size - half
            dist_c = jnp.hypot(dx, dy) / cell
            al = s.alive[:k]
            valid_pair = al[:, None] & al[None, :] & (~jnp.eye(k, dtype=bool))
            nn_dist = jnp.where(valid_pair, dist_c, jnp.inf).min(axis=1)
            has_ally = jnp.any(valid_pair, axis=1)
            msg_out = s.self_message[:k, :c]
            other_in = s.other_message[:k, :c]
            hit_val = s.last_action[:k, 4]  # Action.to_repr index 4 is hit
            pred_kills = metrics.get("pred_kills", jnp.asarray(0.0, jnp.float32))
            pred_dmg = metrics.get("pred_damage", jnp.asarray(0.0, jnp.float32))
            return ws, (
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

        _, traces = jax.lax.scan(step_fn, ws, None, arena.steps)
        return traces  # each leaf has shape (steps, k, ...)

    run_vmap = jax.jit(jax.vmap(run_trace))
    outs = []
    for start in range(0, len(seeds), batch):
        part = seeds[start : start + batch]
        keys = jnp.stack([jax.random.PRNGKey(SEED_OFFSET + s) for s in part])
        outs.append([np.asarray(x) for x in jax.device_get(run_vmap(keys))])
    merged = [np.concatenate([o[i] for o in outs], axis=0) for i in range(11)]
    eat, alive, msg_out, other_in, f_quad, b_quad, nn_dist, hit_val, pred_kills, pred_dmg, pol_bin = merged

    # Also run message-shuffled ablation: replay recorded (msg_out, other_in) from seed (s + 1) % S into seed s.
    shifted_self = jnp.asarray(np.roll(msg_out, 1, axis=0))
    shifted_other = jnp.asarray(np.roll(other_in, 1, axis=0))
    orig_collect = arena.world.agent.collect_obs

    def run_shuffled(key, sh_self, sh_other):
        ws = arena.world.initialize(key)
        a = ws.agent_states
        n = a.alive.shape[0]
        al0 = jnp.arange(n) < k
        idx = jnp.minimum(jnp.arange(n), k - 1)
        gp = jax.tree.map(lambda x: x[idx], group)
        a = a.replace(alive=al0, energy=jnp.where(al0, cfg["INITIAL_ENERGY"], 0.0), genome_params=gp)
        ws = ws.replace(agent_states=a, t=jnp.int32(ws.t))

        def step_sh(ws, msgs_t):
            s_msg_t, o_msg_t = msgs_t
            # Overwrite agent states' self_message[:k, :c] and other_message[:k, :c] with yoked seed's messages.
            sm = ws.agent_states.self_message.at[:k, :c].set(s_msg_t)
            om = ws.agent_states.other_message.at[:k, :c].set(o_msg_t)
            ws = ws.replace(agent_states=ws.agent_states.replace(self_message=sm, other_message=om))
            ws, metrics = arena.world.step(ws, None)
            return ws, (metrics["eat_gain"][:k], ws.agent_states.alive[:k].astype(jnp.float32))

        _, (f_sh, al_sh) = jax.lax.scan(step_sh, ws, (sh_self, sh_other))
        return f_sh.sum(axis=0), al_sh.sum(axis=0)

    sh_vmap = jax.jit(jax.vmap(run_shuffled))
    sh_foods, sh_alives = [], []
    for start in range(0, len(seeds), batch):
        part = seeds[start : start + batch]
        keys = jnp.stack([jax.random.PRNGKey(SEED_OFFSET + s) for s in part])
        f_part, al_part = jax.device_get(
            sh_vmap(keys, shifted_self[start : start + batch], shifted_other[start : start + batch])
        )
        sh_foods.append(np.asarray(f_part))
        sh_alives.append(np.asarray(al_part))
    food_shuffled = np.concatenate(sh_foods, axis=0)
    alive_shuffled = np.concatenate(sh_alives, axis=0)
    arena.world.agent.collect_obs = orig_collect

    # Geometry & MI over living steps
    live_mask = alive > 0.5
    has_ally_mask = live_mask & (nn_dist >= 0.0)
    mean_nn = float(nn_dist[has_ally_mask].mean()) if has_ally_mask.any() else float("nan")
    frac_vis = float((nn_dist[has_ally_mask] <= vis_cells).mean()) if has_ally_mask.any() else 0.0
    frac_hear = (
        float((nn_dist[has_ally_mask] <= hear_cells).mean()) if (has_ally_mask.any() and hear_cells > 0) else 0.0
    )

    # Discretize msg_out (2 channels -> 3x3 = 9 bins) and compute Miller-Madow MI + shuffled-null MI.
    m_live = msg_out[live_mask]
    b0 = np.where(m_live[:, 0] < -0.1, 0, np.where(m_live[:, 0] > 0.1, 2, 1))
    b1 = np.where(m_live[:, 1] < -0.1, 0, np.where(m_live[:, 1] > 0.1, 2, 1)) if c > 1 else np.zeros_like(b0)
    msg_bin = b0 * 3 + b1
    mi_food, mi_food_null = _mutual_info_bits(msg_bin, f_quad[live_mask], n_x=9, n_y=5)
    mi_pred, mi_pred_null = _mutual_info_bits(msg_bin, b_quad[live_mask], n_x=9, n_y=5)
    if has_cues:
        live0 = alive[:, :, 0] > 0.5
        m0 = msg_out[:, :, 0, :][live0]
        m0_b0 = np.where(m0[:, 0] < -0.1, 0, np.where(m0[:, 0] > 0.1, 2, 1))
        m0_b1 = np.where(m0[:, 1] < -0.1, 0, np.where(m0[:, 1] > 0.1, 2, 1)) if c > 1 else np.zeros_like(m0_b0)
        mi_pol, mi_pol_null = _mutual_info_bits(m0_b0 * 3 + m0_b1, pol_bin[live0], n_x=9, n_y=2)
    else:
        mi_pol, mi_pol_null = 0.0, 0.0
    msg_std = float(np.std(m_live)) if len(m_live) > 0 else 0.0
    _ = (self_msg_off, other_msg_off)

    eat_ep = eat.sum(axis=1)  # (S, k)
    alive_ep = alive.sum(axis=1)  # (S, k)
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
        "nn_dist_cells": mean_nn,
        "frac_in_vision": frac_vis,
        "frac_in_hearing": frac_hear,
        "mi_food_bits": mi_food,
        "mi_food_null_bits": mi_food_null,
        "mi_pred_bits": mi_pred,
        "mi_pred_null_bits": mi_pred_null,
        "mi_polarity_bits": mi_pol,
        "mi_polarity_null_bits": mi_pol_null,
        "msg_std": msg_std,
        "hit_mean": float(hit_val[live_mask].mean()) if live_mask.any() else 0.0,
        "pred_kills_per_ep": float(pred_kills.sum(axis=1).mean()),
        "pred_damage_per_ep": float(pred_dmg.sum(axis=1).mean()),
    }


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


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--coop", required=True, help="path to cooperative checkpoint (genomes-best.npz)")
    p.add_argument("--ctrl", default=None, help="optional path to matched-input solo control checkpoint")
    p.add_argument("--benchmark", default="coop-v1")
    p.add_argument("--ctrl-benchmark", default="coop-v1-ctrl")
    p.add_argument("--seeds", type=int, default=32)
    p.add_argument("--top", type=int, default=8)
    p.add_argument("--out", default=None, help="optional JSON output path")
    args = p.parse_args(argv)

    seeds = list(range(args.seeds))
    gp_coop, cfg_coop, meta_coop = _load_top(args.coop, args.top)
    wiring_coop = _social_wiring_stats(gp_coop, cfg_coop)

    def _pack(ar: Arena, tmpl: dict, gp: dict) -> list[dict]:
        return [ar.genome("growing", tmpl, {"growing": jax.tree.map(lambda x, k=i: x[k], gp)}) for i in range(args.top)]

    # 1. Full, learning_off, and msg_zero on group benchmark
    ar_full = Arena(cfg_coop, ("growing",), steps=400, benchmark=args.benchmark)
    tmpl = ar_full.template(jax.random.PRNGKey(0))
    gs_on = _pack(ar_full, tmpl, gp_coop)
    gs_off = _pack(ar_full, tmpl, growing.learning_off(gp_coop))

    k = ar_full.num_alive
    res_on = ar_full.run_group([[g] * k for g in gs_on], seeds, batch=128)
    res_off = ar_full.run_group([[g] * k for g in gs_off], seeds, batch=128)

    ar_zero = Arena(cfg_coop, ("growing",), steps=400, benchmark=args.benchmark)
    _wrap_msg_zero(ar_zero)
    res_zero = ar_zero.run_group([[g] * k for g in gs_on], seeds, batch=128)

    # 2. Trace-based metrics (shuffled messages, MI, group geometry) across top genomes
    trace_rows = [_record_and_eval_episode(ar_full, gs_on[i], seeds, batch=32) for i in range(args.top)]
    mean_trace = {key: float(np.nanmean([r[key] for r in trace_rows])) for key in trace_rows[0]}

    # 3. Same coop checkpoint scored solo on ctrl benchmark
    ar_solo = Arena(cfg_coop, ("growing",), steps=400, benchmark=args.ctrl_benchmark)
    gs_solo = _pack(ar_solo, ar_solo.template(jax.random.PRNGKey(0)), gp_coop)
    res_solo = ar_solo.run(gs_solo, seeds, batch=256)

    report: dict = {
        "benchmark": args.benchmark,
        "ctrl_benchmark": args.ctrl_benchmark,
        "coop_path": args.coop,
        "coop_best_gen": int(meta_coop.get("best_generation", meta_coop.get("generation", -1))) + 1,
        "num_alive": k,
        "seeds": args.seeds,
        "top": args.top,
        "food_full": float(res_on.food.mean()),
        "food_learning_off": float(res_off.food.mean()),
        "food_msg_zero": float(res_zero.food.mean()),
        "food_msg_shuffled": mean_trace["food_shuffled"],
        "msg_zero_drop": float(res_on.food.mean() - res_zero.food.mean()),
        "msg_shuffled_drop": float(res_on.food.mean() - mean_trace["food_shuffled"]),
        "steps_alive_group": float(res_on.steps_alive.mean()),
        "food_same_genome_solo": float(res_solo.food.mean()),
        "steps_alive_same_genome_solo": float(res_solo.steps_alive.mean()),
        "group_total_food": float(res_on.food.mean() * k),
        "mi_food_bits": mean_trace["mi_food_bits"],
        "mi_food_null_bits": mean_trace["mi_food_null_bits"],
        "mi_pred_bits": mean_trace["mi_pred_bits"],
        "mi_pred_null_bits": mean_trace["mi_pred_null_bits"],
        "mi_polarity_bits": mean_trace["mi_polarity_bits"],
        "mi_polarity_null_bits": mean_trace["mi_polarity_null_bits"],
        "role0_food_full": float(res_on.food[:, 0].mean()),
        "role0_food_msg_zero": float(res_zero.food[:, 0].mean()),
        "role0_food_msg_shuffled": mean_trace["role0_food_shuffled"],
        "role0_steps_alive_full": float(res_on.steps_alive[:, 0].mean()),
        "role0_steps_alive_msg_zero": float(res_zero.steps_alive[:, 0].mean()),
        "role0_steps_alive_msg_shuffled": mean_trace["role0_alive_shuffled"],
        "role1_food_full": float(res_on.food[:, 1:].mean()) if k > 1 else float("nan"),
        "role1_food_msg_zero": float(res_zero.food[:, 1:].mean()) if k > 1 else float("nan"),
        "role1_food_msg_shuffled": mean_trace["role1_food_shuffled"],
        "role1_msg_zero_drop": float(res_on.food[:, 1:].mean() - res_zero.food[:, 1:].mean()) if k > 1 else 0.0,
        "role1_msg_shuffled_drop": (
            float(res_on.food[:, 1:].mean() - mean_trace["role1_food_shuffled"]) if k > 1 else 0.0
        ),
        "role1_steps_alive_full": float(res_on.steps_alive[:, 1:].mean()) if k > 1 else float("nan"),
        "role1_steps_alive_msg_zero": float(res_zero.steps_alive[:, 1:].mean()) if k > 1 else float("nan"),
        "role1_steps_alive_msg_shuffled": mean_trace["role1_alive_shuffled"],
        "msg_std": mean_trace["msg_std"],
        "nn_dist_cells": mean_trace["nn_dist_cells"],
        "frac_in_vision": mean_trace["frac_in_vision"],
        "frac_in_hearing": mean_trace["frac_in_hearing"],
        "hit_mean": mean_trace["hit_mean"],
        "pred_kills_per_ep": mean_trace["pred_kills_per_ep"],
        "pred_damage_per_ep": mean_trace["pred_damage_per_ep"],
        "wiring_coop": wiring_coop,
    }

    if args.ctrl:
        gp_ctrl, cfg_ctrl, meta_ctrl = _load_top(args.ctrl, args.top)
        wiring_ctrl = _social_wiring_stats(gp_ctrl, cfg_ctrl)
        ar_c = Arena(cfg_ctrl, ("growing",), steps=400, benchmark=args.ctrl_benchmark)
        tc = ar_c.template(jax.random.PRNGKey(0))
        gc_on = _pack(ar_c, tc, gp_ctrl)
        gc_off = _pack(ar_c, tc, growing.learning_off(gp_ctrl))
        rc_on = ar_c.run(gc_on, seeds, batch=256)
        rc_off = ar_c.run(gc_off, seeds, batch=256)
        # Also test ctrl genomes inside the group benchmark!
        ar_cg = Arena(cfg_ctrl, ("growing",), steps=400, benchmark=args.benchmark)
        gcg = _pack(ar_cg, ar_cg.template(jax.random.PRNGKey(0)), gp_ctrl)
        rcg = ar_cg.run_group([[g] * k for g in gcg], seeds, batch=128)
        report["ctrl"] = {
            "path": args.ctrl,
            "best_gen": int(meta_ctrl.get("best_generation", meta_ctrl.get("generation", -1))) + 1,
            "food_solo_on": float(rc_on.food.mean()),
            "food_solo_off": float(rc_off.food.mean()),
            "food_in_group": float(rcg.food.mean()),
            "wiring_ctrl": wiring_ctrl,
            "social_brain_conns_delta": wiring_coop["conns_mean"] - wiring_ctrl["conns_mean"],
            "social_brain_hidden_delta": wiring_coop["hidden_mean"] - wiring_ctrl["hidden_mean"],
        }

    print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
