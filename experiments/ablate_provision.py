"""Behavioral, causal, and open-world costly-reproduction audit for `provision-v1` (cap + carry + death penalty).

Evaluates top-K elites on held-out seeds across:
  1. Group arena performance (food, survival, both-alive rate, carry pickups/drops, near-peer provisioning drops).
  2. Causal knockouts: `carry_off` (push/carry output weights zeroed), `learning_off`, `msg_zero`, and `solo` transfer.
  3. Open-world costly-reproduction rollout (MAX_ENERGY=104, REPRODUCE_THRESHOLD=96, REPRODUCE_COST=76, DEATH_PENALTY=8)
     measuring real births, deaths, persistence, and carrying over 1,500 steps.
"""

from __future__ import annotations

import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks import snapshot
from evolutionary_neural_networks.bench.arena import SEED_OFFSET, Arena
from evolutionary_neural_networks.brains.growing import (
    CARRY_LOGIT,
    growing_output_logits,
    learning_off,
)
from evolutionary_neural_networks.world.setup import build_world


def carry_off(params: dict, cfg: dict) -> dict:
    """Zeros all incoming weights to the CARRY_LOGIT output node so pickup/drop never triggers (causal knockout)."""
    out_logits = growing_output_logits(cfg)
    if CARRY_LOGIT not in out_logits:
        return dict(params)
    c_idx = out_logits.index(CARRY_LOGIT)
    h_max = int(cfg.get("GROW_HIDDEN_MAX", 64))
    row = h_max + c_idx
    out = dict(params)
    out["w0"] = out["w0"].at[..., row, :].set(0.0)
    out["conn_mask"] = out["conn_mask"].at[..., row, :].set(0.0)
    return out


def msg_zero(params: dict, cfg: dict) -> dict:
    """Zeros incoming weights to message output logits (causal signaling knockout)."""
    from evolutionary_neural_networks.brains.growing import MESSAGE_OTHER_LOGIT

    out_logits = growing_output_logits(cfg)
    h_max = int(cfg.get("GROW_HIDDEN_MAX", 64))
    out = dict(params)
    w0 = out["w0"]
    cm = out["conn_mask"]
    for i, lg in enumerate(out_logits):
        if lg >= MESSAGE_OTHER_LOGIT:
            row = h_max + i
            w0 = w0.at[..., row, :].set(0.0)
            cm = cm.at[..., row, :].set(0.0)
    out["w0"] = w0
    out["conn_mask"] = cm
    return out


def _eval_carry_traces(ar: Arena, genomes: list[dict], seeds: list[int], batch: int = 64) -> dict:
    """Runs `ar._step_fast` on clonal groups and logs food, survival, and exact carry/provisioning events."""
    allow_carry = bool(ar.config.get("ALLOW_CARRY", False))
    k = ar.num_alive
    cell = float(ar.config["CELL_SIZE"])
    world_size = float(ar.config["MAP_SIZE"]) * cell
    half = 0.5 * world_size
    init_e = float(ar.config["INITIAL_ENERGY"])

    def _one(genome, key):
        ws = ar.world.initialize(key)
        a = ws.agent_states
        n = a.alive.shape[0]
        alive = jnp.arange(n) < k
        grp_g = jax.tree.map(lambda x: jnp.broadcast_to(x, (k, *jnp.shape(x))), genome)
        a = a.replace(alive=alive, energy=jnp.where(alive, init_e, 0.0), genome_params=None)
        ws = ws.replace(agent_states=a, t=jnp.int32(ws.t))

        def body(ws, _):
            s0 = ws.agent_states
            al0 = s0.alive[:k]
            amt0 = s0.id[:k, -2]
            e0 = s0.energy[:k]
            px0 = s0.pos_x[:k]
            py0 = s0.pos_y[:k]
            ws, eat_k = ar._step_fast(ws, grp_g)
            s1 = ws.agent_states
            al1 = s1.alive[:k]
            amt1 = s1.id[:k, -2]
            if allow_carry:
                picked = al0 & (amt0 <= 1e-3) & (amt1 > 1e-3)
                dropped = al0 & (amt0 > 1e-3) & (amt1 <= 1e-3)
                carrying = al0 & (amt0 > 1e-3)
            else:
                picked = jnp.zeros((k,), jnp.bool_)
                dropped = jnp.zeros((k,), jnp.bool_)
                carrying = jnp.zeros((k,), jnp.bool_)
            if k > 1:
                dx = (px0[None, :] - px0[:, None] + half) % world_size - half
                dy = (py0[None, :] - py0[:, None] + half) % world_size - half
                dist_cells = jnp.hypot(dx, dy) / cell
                other_mask = (jnp.arange(k)[None, :] != jnp.arange(k)[:, None]) & al0[None, :]
                near_peer = (other_mask & (dist_cells <= 3.0)).any(axis=1)
                near_low_peer = (other_mask & (dist_cells <= 3.0) & (e0[None, :] < 48.0)).any(axis=1)
                drop_near = dropped & near_peer
                drop_low = dropped & near_low_peer
            else:
                drop_near = jnp.zeros((k,), jnp.bool_)
                drop_low = jnp.zeros((k,), jnp.bool_)
            return ws, (
                eat_k,
                al1.astype(jnp.float32),
                picked.astype(jnp.float32),
                dropped.astype(jnp.float32),
                carrying.astype(jnp.float32),
                drop_near.astype(jnp.float32),
                drop_low.astype(jnp.float32),
            )

        ws, (eat_t, al_t, pick_t, drop_t, carry_t, dnear_t, dlow_t) = jax.lax.scan(body, ws, None, ar.steps)
        all_alive_end = ws.agent_states.alive[:k].all().astype(jnp.float32)
        return (
            eat_t.sum(axis=0).mean(),
            al_t.sum(axis=0).mean(),
            all_alive_end,
            pick_t.sum(),
            drop_t.sum(),
            carry_t.sum() / jnp.maximum(al_t.sum(), 1.0),
            dnear_t.sum(),
            dlow_t.sum(),
        )

    fn = jax.jit(jax.vmap(_one))
    jobs = [(g, s) for g in range(len(genomes)) for s in seeds]
    outs = []
    for start in range(0, len(jobs), batch):
        part = jobs[start : start + batch]
        padded = part + [part[-1]] * (batch - len(part))
        g_batch = jax.tree.map(lambda *xs: jnp.stack(xs), *(genomes[g] for g, _ in padded))
        keys = jnp.stack([jax.random.PRNGKey(SEED_OFFSET + s) for _, s in padded])
        res = jax.device_get(fn(g_batch, keys))
        outs.append([np.asarray(r)[: len(part)] for r in res])
    cols = [np.concatenate([o[i] for o in outs]).astype(np.float64) for i in range(8)]
    tot_drops = float(cols[4].sum())
    return {
        "food": float(cols[0].mean()),
        "steps_alive": float(cols[1].mean()),
        "all_alive_end_frac": float(cols[2].mean()),
        "pickups_per_ep": float(cols[3].mean()),
        "drops_per_ep": float(cols[4].mean()),
        "carry_alive_frac": float(cols[5].mean()),
        "drop_near_peer_frac": float(cols[6].sum() / max(tot_drops, 1.0)),
        "drop_near_low_e_peer_frac": float(cols[7].sum() / max(tot_drops, 1.0)),
    }


def _open_world_rollout(cfg: dict, top_gp: dict, seeds: list[int], steps: int = 1200) -> dict:
    """Drops top-K elites into a 64-slot open food world with costly reproduction (cap=104, thresh=96, cost=76)."""
    ow_cfg = dict(cfg)
    ow_cfg.update(
        {
            "MAP_SIZE": 32,
            "NUM_AGENTS": 64,
            "MIN_AGENTS": 16,
            "NO_BIRTHS": False,
            "ACT_SLOTS": 0,
            "FOOD_INITIAL_CELLS": 96,
            "FOOD_SPAWN_PER_STEP": 3,
            "FOOD_AMOUNT": 32.0,
            "FOOD_MAX_PER_CELL": 128.0,
            "FOOD_DECAY": 0.015,
            "FOOD_PATCHES": 3,
            "FOOD_PATCH_RADIUS": 2.0,
            "FOOD_PATCH_MOVE_EVERY": 120.0,
            "FOOD_PATCH_MIN_DISTANCE": 8.0,
            "MAX_ENERGY": 104.0,
            "REPRODUCE_THRESHOLD": 96.0,
            "REPRODUCE_COST": 76.0,
            "DEATH_PENALTY": float(cfg.get("DEATH_PENALTY", 8.0)),
            "RESEED": "evolved",
        }
    )
    allow_carry = bool(ow_cfg.get("ALLOW_CARRY", False))
    world = build_world(ow_cfg, food=True, shares={"growing": 1.0})
    k_elites = int(top_gp["w0"].shape[0])

    def _run_seed(key):
        ws = world.initialize(key)
        # Seed all 64 slots from top_gp (modulo k_elites) so initial 16 living agents are the evolved elites.
        idx = jnp.arange(ow_cfg["NUM_AGENTS"]) % k_elites
        gp_all = jax.tree.map(lambda a: a[idx], top_gp)
        full_gp = {**ws.agent_states.genome_params, "params": {"growing": gp_all}}
        ws = ws.replace(agent_states=ws.agent_states.replace(genome_params=full_gp))

        def body(ws, _):
            amt0 = ws.agent_states.id[:, -2]
            al0 = ws.agent_states.alive
            ws, metrics = world.step(ws, None)
            al1 = ws.agent_states.alive
            amt1 = ws.agent_states.id[:, -2]
            births = metrics.get("num_new_childs", jnp.int32(0)).astype(jnp.float32)
            reseeds = metrics.get("num_new_random", jnp.int32(0)).astype(jnp.float32)
            deaths = metrics.get("num_died", jnp.int32(0)).astype(jnp.float32)
            carrying = (al0 & (amt0 > 1e-3)).sum().astype(jnp.float32) if allow_carry else jnp.asarray(0.0, jnp.float32)
            picks = (
                (al0 & (amt0 <= 1e-3) & (amt1 > 1e-3)).sum().astype(jnp.float32)
                if allow_carry
                else jnp.asarray(0.0, jnp.float32)
            )
            return ws, (al1.sum().astype(jnp.float32), births, reseeds, deaths, carrying, picks)

        _, (pop_t, births_t, reseeds_t, deaths_t, carry_t, picks_t) = jax.lax.scan(body, ws, None, steps)
        return (
            pop_t[steps // 3 :].mean(),
            pop_t[-1],
            births_t.sum(),
            reseeds_t.sum(),
            deaths_t.sum(),
            (reseeds_t.sum() > 0).astype(jnp.float32),
            carry_t.sum() / jnp.maximum(pop_t.sum(), 1.0),
            picks_t.sum(),
        )

    fn = jax.jit(jax.vmap(_run_seed))
    keys = jnp.stack([jax.random.PRNGKey(SEED_OFFSET + 9000 + s) for s in seeds])
    res = [np.asarray(x, dtype=np.float64) for x in jax.device_get(fn(keys))]
    return {
        "mean_pop_late": float(res[0].mean()),
        "final_pop": float(res[1].mean()),
        "total_births": float(res[2].mean()),
        "total_reseeds": float(res[3].mean()),
        "total_deaths": float(res[4].mean()),
        "extinction_reseed_frac": float(res[5].mean()),
        "carry_alive_frac": float(res[6].mean()),
        "pickups_total": float(res[7].mean()),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--genomes", required=True)
    p.add_argument("--seeds", type=int, default=32)
    p.add_argument("--top", type=int, default=8)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--open-world-seeds", type=int, default=8)
    p.add_argument("--open-world-steps", type=int, default=1200)
    args = p.parse_args(argv)

    d = snapshot.load_genomes(args.genomes)
    cfg = d["config"]
    gp = d["genome_params"]["params"]["growing"]
    k = min(args.top, int(gp["w0"].shape[0]))
    top_gp = jax.tree.map(lambda a: jnp.asarray(a[:k]), gp)
    seeds = list(range(args.seeds))

    allow_carry = bool(cfg.get("ALLOW_CARRY", False))
    bench_grp = "provision-v1" if allow_carry else "provision-v1-nocarry"
    ar_grp = Arena(cfg, ("growing",), benchmark=bench_grp, num_alive=2)
    ar_solo = Arena(cfg, ("growing",), benchmark=bench_grp, num_alive=1)
    tpl = ar_grp.template(jax.random.PRNGKey(0))

    def _wrap(params_batch):
        return [
            ar_grp.genome(
                "growing",
                {**tpl, "params": {**tpl["params"], "growing": jax.tree.map(lambda a, i=i: a[i], params_batch)}},
            )
            for i in range(k)
        ]

    g_live = _wrap(top_gp)
    g_coff = _wrap(carry_off(top_gp, ar_grp.config))
    g_moff = _wrap(msg_zero(top_gp, ar_grp.config))
    g_loff = _wrap(learning_off(top_gp))

    out = {
        "genomes": args.genomes,
        "allow_carry": allow_carry,
        "max_energy": float(cfg.get("MAX_ENERGY", 0.0)),
        "death_penalty": float(cfg.get("DEATH_PENALTY", 0.0)),
        "top": k,
        "seeds": args.seeds,
        "group_live": _eval_carry_traces(ar_grp, g_live, seeds, batch=args.batch),
        "group_carry_off": _eval_carry_traces(ar_grp, g_coff, seeds, batch=args.batch) if allow_carry else None,
        "group_msg_zero": _eval_carry_traces(ar_grp, g_moff, seeds, batch=args.batch),
        "group_learning_off": _eval_carry_traces(ar_grp, g_loff, seeds, batch=args.batch),
        "solo_live": _eval_carry_traces(ar_solo, g_live, seeds, batch=args.batch),
        "open_world_costly_repro": _open_world_rollout(
            ar_grp.config, top_gp, list(range(args.open_world_seeds)), steps=args.open_world_steps
        ),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
