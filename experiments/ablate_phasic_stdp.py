"""Causal ablation, polarity split, and 4-quadrant audit for phasic-hormone + STDP `GrowingBrain` checkpoints."""

from __future__ import annotations

import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks import snapshot
from evolutionary_neural_networks.bench.arena import SEED_OFFSET, Arena
from evolutionary_neural_networks.brains.growing import (
    hormone_weight_count,
    hormones_off,
    learning_off,
    network_size,
    phasic_off,
    retina_off,
    stdp_off,
)


def _summarize_genes(gp: dict, k: int) -> dict:
    sub = jax.tree.map(lambda x: np.asarray(x)[:k], gp)
    sub_j = jax.tree.map(jnp.asarray, sub)
    conns, hidden = network_size(sub_j)
    nm = sub["node_mask"] > 0.5
    out = {
        "conns_mean": float(np.mean(conns)),
        "hidden_mean": float(np.mean(hidden)),
        "hormone_weights_mean": float(np.mean(hormone_weight_count(sub_j))),
        "eta_median": float(np.median(np.exp(sub["log_eta"]))),
    }
    if "hormone_logit_decay" in sub:
        hd = 1.0 / (1.0 + np.exp(-sub["hormone_logit_decay"]))
        out["hormone_decay_mean"] = [round(float(x), 4) for x in hd.mean(axis=0)]
    for hk in ("hormone_rec_phasic_plast", "hormone_rec_phasic_bias", "hormone_rec_plast", "hormone_rec_bias"):
        if hk in sub:
            vals = sub[hk] * nm[:, None, :]
            out[f"{hk}_rms"] = float(np.sqrt(np.mean(vals**2)))
            out[f"{hk}_active"] = float(np.mean(((np.abs(sub[hk]) > 0.05) & nm[:, None, :]).sum(axis=(1, 2))))
    if "stdp_f" in sub:
        sf = sub["stdp_f"] * nm
        out["stdp_f_rms"] = float(np.sqrt(np.mean(sf**2)))
        out["stdp_f_active"] = float(np.mean(((np.abs(sub["stdp_f"]) > 0.05) & nm).sum(axis=1)))
    if "ret_w0" in sub:
        out["ret_w0_mean"] = [round(float(x), 3) for x in sub["ret_w0"].mean(axis=0)]
        out["ret_a_mean"] = float(np.mean(sub["ret_a"]))
        out["ret_b_mean"] = float(np.mean(sub["ret_b"]))
        out["ret_eta_median"] = float(np.median(np.exp(sub["ret_log_eta"])))
        out["ret_trace_median"] = float(np.median(1.0 / (1.0 + np.exp(-sub["ret_logit_trace"]))))
        out["ret_decay_median"] = float(np.median(np.exp(sub["ret_log_decay"])))
    return out


def _polarity_and_quadrant(cfg: dict, gp: dict, k: int, seeds: list[int], batch: int) -> dict:
    """Checks cue-rand-v1 by polarity (edible > poison vs <) and flip-v1 by all 4 motor quadrants."""
    out: dict = {}

    # 1. cue-rand-v1 polarity split.
    ar_c = Arena(cfg, ("growing",), steps=400, benchmark="cue-rand-v1")
    tpl_c = ar_c.template(jax.random.PRNGKey(0))
    gs_c = [
        ar_c.genome(
            "growing",
            {**tpl_c, "params": {**tpl_c["params"], "growing": jax.tree.map(lambda a, i=i: jnp.asarray(a[i]), gp)}},
        )
        for i in range(k)
    ]
    res_c = ar_c.run(gs_c, seeds, batch=batch)
    food_c = np.asarray(res_c.food).reshape(k, len(seeds))
    pol_pos, pol_neg = [], []
    for s_i, s in enumerate(seeds):
        ws0 = ar_c.world.initialize(jax.random.PRNGKey(SEED_OFFSET + s))
        eg_a = float(ws0.base_terrain.bits[2, 4])
        eg_b = float(ws0.base_terrain.bits[2, 5])
        sign = float(ws0.base_terrain.bits[2, 0])
        c_ed = eg_a if sign > 0 else eg_b
        c_po = eg_b if sign > 0 else eg_a
        if c_ed > c_po:
            pol_pos.append(s_i)
        else:
            pol_neg.append(s_i)
    out["cue_rand_polarity"] = {
        "n_ed_gt_po": len(pol_pos),
        "n_ed_lt_po": len(pol_neg),
        "food_ed_gt_po": float(food_c[:, pol_pos].mean()) if pol_pos else float("nan"),
        "food_ed_lt_po": float(food_c[:, pol_neg].mean()) if pol_neg else float("nan"),
    }

    # 2. flip-v1 4-quadrant split.
    ar_f = Arena(cfg, ("growing",), steps=400, benchmark="flip-v1")
    tpl_f = ar_f.template(jax.random.PRNGKey(0))
    gs_f = [
        ar_f.genome(
            "growing",
            {**tpl_f, "params": {**tpl_f["params"], "growing": jax.tree.map(lambda a, i=i: jnp.asarray(a[i]), gp)}},
        )
        for i in range(k)
    ]
    res_f = ar_f.run(gs_f, seeds, batch=batch)
    food_f = np.asarray(res_f.food).reshape(k, len(seeds))
    quads: dict[str, list[int]] = {"++": [], "+-": [], "-+": [], "--": []}
    for s_i, s in enumerate(seeds):
        ws0 = ar_f.world.initialize(jax.random.PRNGKey(SEED_OFFSET + s))
        sx = "+" if float(ws0.base_terrain.bits[2, 1]) >= 0 else "-"
        sy = "+" if float(ws0.base_terrain.bits[2, 2]) >= 0 else "-"
        quads[sx + sy].append(s_i)
    out["flip_quadrants"] = {
        q: {"n": len(idxs), "food": float(food_f[:, idxs].mean()) if idxs else float("nan")}
        for q, idxs in quads.items()
    }
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--genomes", required=True, help="path to growing genomes .npz checkpoint")
    p.add_argument(
        "--benchmarks",
        default="food-v1,patch-v3,water-v3,cue-rand-v1,flip-v1,water-64-v2",
        help="comma-separated list of arenas for causal knockouts",
    )
    p.add_argument("--seeds", type=int, default=32)
    p.add_argument("--top", type=int, default=8)
    p.add_argument("--batch", type=int, default=128)
    args = p.parse_args(argv)

    d = snapshot.load_genomes(args.genomes)
    cfg = d["config"]
    gp = d["genome_params"]["params"]["growing"]
    k = min(args.top, int(gp["w0"].shape[0]))
    seeds = list(range(args.seeds))

    report: dict = {
        "genomes": args.genomes,
        "top": k,
        "seeds": args.seeds,
        "evolved_genes": _summarize_genes(gp, k),
        "knockouts": {},
    }

    conds = [("full", lambda g: g)]
    if bool(cfg.get("GROW_HORMONES_PHASIC", False)):
        conds.append(("phasic_off", phasic_off))
    if bool(cfg.get("GROW_STDP", False)):
        conds.append(("stdp_off", stdp_off))
    if bool(cfg.get("GROW_RETINA", False)):
        conds.append(("retina_off", retina_off))
    if int(cfg.get("GROW_HORMONES", 0)) > 0:
        conds.append(("hormones_off", hormones_off))
    conds.append(("learning_off", learning_off))

    for bname in [b.strip() for b in args.benchmarks.split(",") if b.strip()]:
        ar = Arena(cfg, ("growing",), steps=400, benchmark=bname)
        tpl = ar.template(jax.random.PRNGKey(0))
        b_out = {}
        for cname, xform in conds:
            gs = [
                ar.genome(
                    "growing",
                    {
                        **tpl,
                        "params": {
                            **tpl["params"],
                            "growing": xform(jax.tree.map(lambda a, i=i: jnp.asarray(a[i]), gp)),
                        },
                    },
                )
                for i in range(k)
            ]
            res = ar.run(gs, seeds, batch=args.batch)
            b_out[cname] = {"food": float(res.food.mean()), "steps_alive": float(res.steps_alive.mean())}
        full_food = b_out["full"]["food"]
        for cname, _ in conds[1:]:
            b_out[cname]["delta_vs_full"] = b_out[cname]["food"] - full_food
        report["knockouts"][bname] = b_out

    report["diagnostics"] = _polarity_and_quadrant(cfg, gp, k, seeds, args.batch)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
