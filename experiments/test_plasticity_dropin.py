"""Specialized unseen drop-in plasticity proof test (mid-life reversal worlds).

Drops any already-evolved `growing` genome checkpoint into two unseen mid-life reversal worlds
(`reversal-cue-v1`: food/poison polarity flips at step 200; `reversal-flip-v1`: motor axes flip at step 200)
and compares:
  1. Live plastic agent (pre 0..200 vs post 200..400 food, survival, and poison-bite fraction)
  2. `learning_off` (eta = 0 from step 0)
  3. `hormones_off` (if GROW_HORMONES > 0)
  4. Step-199 frozen weight transplant (live learning in 0..199, then weights frozen at step 200 reversal)
  5. Scripted adaptive `forager` reference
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
    hormones_off,
    learning_off,
    pc_off,
    phasic_off,
    retina_off,
    stdp_off,
)


def _eval_dropin(ar: Arena, genomes: list[dict], seeds: list[int], *, freeze_at: int | None = None, batch: int = 64):
    """Runs `genomes` on `seeds` in `ar`, returning per-step `(eat, alive, edible, poison)`."""
    cell = float(ar.config["CELL_SIZE"])
    size = int(ar.config["MAP_SIZE"])
    eat_rate = float(ar.config["EAT_RATE"])
    has_cues = bool(ar.config.get("FOOD_CUES", False))
    steps = ar.steps

    def one(g, key):
        ws = ar.world.initialize(key)
        a = ws.agent_states
        alive0 = jnp.arange(a.alive.shape[0]) == 0
        ws = ws.replace(
            agent_states=a.replace(
                alive=alive0, energy=jnp.where(alive0, ar.config["INITIAL_ENERGY"], 0.0), genome_params=None
            ),
            t=jnp.int32(ws.t),
        )
        g_live = jax.tree.map(lambda x: jnp.broadcast_to(x, (1, *jnp.shape(x))), g)
        if freeze_at is not None and "growing" in g["params"]:
            g_frz_inner = learning_off(g["params"]["growing"])
            g_frz = {**g, "params": {**g["params"], "growing": g_frz_inner}}
            g_frz_b = jax.tree.map(lambda x: jnp.broadcast_to(x, (1, *jnp.shape(x))), g_frz)
        else:
            g_frz_b = g_live

        def body(ws, step_i):
            use_frz = (freeze_at is not None) and (step_i >= freeze_at)
            ag = jax.tree.map(lambda f, lv: jnp.where(use_frz, f, lv), g_frz_b, g_live)
            st = jax.tree.map(lambda x: x[0], ws.agent_states)
            g0 = jax.tree.map(lambda x: x[0], ag)
            obs, _ = ar.world.agent.collect_obs(st, jnp.int32(0), ws)
            act, _ = ar.world.agent.network.apply(g0, st.hidden_state_params, obs)
            gx = (st.pos_x // cell).astype(jnp.int32)
            gy = (st.pos_y // cell).astype(jnp.int32)
            raw = jnp.where(st.alive, eat_rate * ws.terrain.energy_amt[gx, gy] * act.eat, 0.0)
            if has_cues:
                eg = ws.terrain.energy_gain[gx % size, gy % size]
                cc = jnp.where(eg >= 1.5, -1.0, jnp.where(eg >= 0.5, 1.0, 0.0))
                is_p = (cc * ws.base_terrain.bits[2, 0]) < 0.0
                ed = jnp.where((~is_p) & (raw > 0.5), raw, 0.0)
                po = jnp.where(is_p & (raw > 0.5), raw, 0.0)
            else:
                ed = raw
                po = jnp.asarray(0.0, jnp.float32)
            ws_n, eat_k = ar._step_fast(ws, ag)
            return ws_n, (eat_k[0], st.alive.astype(jnp.float32), ed, po)

        _, (eat, alive, ed, po) = jax.lax.scan(body, ws, jnp.arange(steps))
        return eat, alive, ed, po

    fn = jax.jit(jax.vmap(one))
    jobs = [(g_i, s) for g_i in range(len(genomes)) for s in seeds]
    outs = []
    for start in range(0, len(jobs), batch):
        part = jobs[start : start + batch]
        padded = part + [part[-1]] * (batch - len(part))
        gb = jax.tree.map(lambda *xs: jnp.stack(xs), *(genomes[gi] for gi, _ in padded))
        kb = jnp.stack([jax.random.PRNGKey(SEED_OFFSET + s) for _, s in padded])
        res = jax.device_get(fn(gb, kb))
        outs.append([np.asarray(r)[: len(part)] for r in res])
    eat, alive, ed, po = [np.concatenate([o[i] for o in outs], axis=0) for i in range(4)]
    pre = slice(0, steps // 2)
    post = slice(steps // 2, steps)
    out = {
        "total_food": float(eat.sum(axis=1).mean()),
        "pre_food": float(eat[:, pre].sum(axis=1).mean()),
        "post_food": float(eat[:, post].sum(axis=1).mean()),
        "pre_alive_end": float(alive[:, steps // 2 - 1].mean()),
        "post_alive_steps": float(alive[:, post].sum(axis=1).mean()),
    }
    if has_cues:
        e_pre, p_pre = float(ed[:, pre].sum()), float(po[:, pre].sum())
        e_post, p_post = float(ed[:, post].sum()), float(po[:, post].sum())
        out["pre_poison_frac"] = p_pre / max(e_pre + p_pre, 1e-6)
        out["post_poison_frac"] = p_post / max(e_post + p_post, 1e-6)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--genomes", required=True, help="path to growing genomes .npz checkpoint")
    p.add_argument("--seeds", type=int, default=32)
    p.add_argument("--top", type=int, default=8)
    p.add_argument("--batch", type=int, default=64)
    args = p.parse_args(argv)

    d = snapshot.load_genomes(args.genomes)
    cfg = d["config"]
    gp = d["genome_params"]["params"]["growing"]
    k = min(args.top, int(gp["w0"].shape[0]))
    seeds = list(range(args.seeds))
    has_hormones = int(cfg.get("GROW_HORMONES", 0)) > 0
    has_phasic = bool(cfg.get("GROW_HORMONES_PHASIC", False)) and has_hormones
    has_stdp = bool(cfg.get("GROW_STDP", False))
    has_retina = bool(cfg.get("GROW_RETINA", False))
    has_pc = bool(cfg.get("GROW_PREDICTIVE", False))

    results: dict = {"genomes": args.genomes, "top": k, "seeds": args.seeds, "benchmarks": {}}
    for bench in ("reversal-cue-v1", "reversal-flip-v1"):
        ar = Arena(cfg, ("growing",), benchmark=bench)
        tpl = ar.template(jax.random.PRNGKey(0))

        def _wrap(params_batch, ar=ar, tpl=tpl):
            return [
                ar.genome(
                    "growing",
                    {**tpl, "params": {**tpl["params"], "growing": jax.tree.map(lambda a, i=i: a[i], params_batch)}},
                )
                for i in range(k)
            ]

        g_live = _wrap(gp)
        g_loff = _wrap(learning_off(gp))
        arm_res = {
            "live": _eval_dropin(ar, g_live, seeds, batch=args.batch),
            "freeze_at_200": _eval_dropin(ar, g_live, seeds, freeze_at=200, batch=args.batch),
            "learning_off": _eval_dropin(ar, g_loff, seeds, batch=args.batch),
            "forager": _eval_dropin(ar, [ar.genome("forager", tpl)], seeds, batch=args.batch),
        }
        if has_hormones:
            arm_res["hormones_off"] = _eval_dropin(ar, _wrap(hormones_off(gp)), seeds, batch=args.batch)
        if has_phasic:
            arm_res["phasic_off"] = _eval_dropin(ar, _wrap(phasic_off(gp)), seeds, batch=args.batch)
        if has_stdp:
            arm_res["stdp_off"] = _eval_dropin(ar, _wrap(stdp_off(gp)), seeds, batch=args.batch)
        if has_retina:
            arm_res["retina_off"] = _eval_dropin(ar, _wrap(retina_off(gp)), seeds, batch=args.batch)
        if has_pc:
            arm_res["pc_off"] = _eval_dropin(ar, _wrap(pc_off(gp)), seeds, batch=args.batch)
        results["benchmarks"][bench] = arm_res
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
