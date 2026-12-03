"""ADR 0004 measurement and causal ablation suite for predictive-coding `GrowingBrain` checkpoints.

Measures all four ADR 0004 criteria on held-out seeds (default 0..31, top-8 elites):
  1. Within-life prediction error (`pc_err_mse`) trajectory across step windows (both all living steps
     and strict within-survivors alive through step 399 to rule out survivor bias), plus loop alignment
     cosine similarity `cos(Q, P_h^T)` across active hidden neurons.
  2. Held-out food scores across training and transfer arenas (`patch-v3`, `food-v1`, `water-64-v2`, etc.).
  3. Sparse-food survival steps (`food-v1`, checking the ADR 0004 >50-step threshold).
  4. Causal knockouts on the exact same genomes: `FULL`, `pc_off`, `pc_f_only_off`, `hebb_off`, `learning_off`.
"""

from __future__ import annotations

import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks import snapshot
from evolutionary_neural_networks.bench.arena import SEED_OFFSET, Arena
from evolutionary_neural_networks.brains.growing import learning_off, network_size, pc_off


def _hebb_off(params: dict) -> dict:
    """Disables M(t) Hebbian plasticity, decay, and RigL growth/pruning while leaving ADR 0004 PC active."""
    out = {
        **params,
        "log_eta": jnp.full_like(params["log_eta"], -jnp.inf),
        "log_decay": jnp.full_like(params["log_decay"], -jnp.inf),
    }
    if "log_theta_grow" in out:
        out["log_theta_grow"] = jnp.full_like(out["log_theta_grow"], jnp.inf)
    if "log_prune_thresh" in out:
        out["log_prune_thresh"] = jnp.full_like(out["log_prune_thresh"], -jnp.inf)
    return out


def _pc_f_only_off(params: dict) -> dict:
    """Disables hidden weight updates (`eta_f`) and homeostasis (`eta_homeo`) while P/Q still track x."""
    out = dict(params)
    for k in ("pc_log_eta_f", "pc_log_homeo"):
        if k in out:
            out[k] = jnp.full_like(out[k], -jnp.inf)
    return out


def _trace_pc_episode(ar: Arena, genomes: list[dict], seeds: list[int], *, batch: int = 64) -> dict:
    """Runs `genomes` on `seeds` in `ar` and records per-step `pc_err_mse`, `alive`, and `cos(Q, P_h^T)`."""
    steps = ar.steps
    h_max = int(ar.config.get("GROW_HIDDEN_MAX", 64))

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
        g_b = jax.tree.map(lambda x: jnp.broadcast_to(x, (1, *jnp.shape(x))), g)

        def body(ws, _):
            alive_pre = ws.agent_states.alive[0].astype(jnp.float32)
            ws_n, eat_k = ar._step_fast(ws, g_b)
            c = jax.tree.map(lambda x: x[0], ws_n.agent_states.hidden_state_params["growing"])
            err_mse = c["pc_err_mse"]
            nm_h = c["node_mask"][:h_max].astype(jnp.float32)  # (h_max,)
            p_h = c["pc_P"][:, :h_max] * nm_h[None, :]  # (n_in, h_max)
            q_m = c["pc_Q"] * nm_h[:, None]  # (h_max, n_in)
            num = jnp.sum(q_m * p_h.T)
            den = jnp.sqrt(jnp.sum(q_m**2) * jnp.sum(p_h**2)) + 1e-12
            cos_qp = jnp.where(nm_h.sum() > 0.5, num / den, 0.0)
            p_norm = jnp.sqrt(jnp.sum(p_h**2))
            return ws_n, (eat_k[0], alive_pre, err_mse, cos_qp, p_norm)

        _, (eat, alive, err_mse, cos_qp, p_norm) = jax.lax.scan(body, ws, None, length=steps)
        return eat, alive, err_mse, cos_qp, p_norm

    fn = jax.jit(jax.vmap(one))
    jobs = [(gi, s) for gi in range(len(genomes)) for s in seeds]
    outs = []
    for start in range(0, len(jobs), batch):
        part = jobs[start : start + batch]
        padded = part + [part[-1]] * (batch - len(part))
        gb = jax.tree.map(lambda *xs: jnp.stack(xs), *(genomes[gi] for gi, _ in padded))
        kb = jnp.stack([jax.random.PRNGKey(SEED_OFFSET + s) for _, s in padded])
        res = jax.device_get(fn(gb, kb))
        outs.append([np.asarray(r)[: len(part)] for r in res])
    eat, alive, err_mse, cos_qp, p_norm = [np.concatenate([o[i] for o in outs], axis=0) for i in range(5)]

    windows = [("s1_50", 1, 50), ("s50_100", 50, 100), ("s100_200", 100, 200), ("s200_400", 200, steps)]
    all_err = {}
    for name, a, b in windows:
        m = alive[:, a:b] > 0.5
        all_err[name] = float(err_mse[:, a:b][m].mean()) if m.any() else float("nan")

    surv = alive[:, -1] > 0.5
    surv_err = {}
    if surv.any():
        for name, a, b in windows:
            surv_err[name] = float(err_mse[surv, a:b].mean())
        surv_ratio = surv_err["s200_400"] / max(surv_err["s1_50"], 1e-12)
    else:
        surv_ratio = float("nan")

    cos_steps = {}
    for t in (1, 10, 50, 100, 200, steps - 1):
        m = alive[:, t] > 0.5
        cos_steps[f"t{t}"] = float(cos_qp[m, t].mean()) if m.any() else float("nan")

    return {
        "n_episodes": int(alive.shape[0]),
        "n_survivors": int(surv.sum()),
        "food_mean": float(eat.sum(axis=1).mean()),
        "steps_alive_mean": float(alive.sum(axis=1).mean()),
        "err_mse_all_living": all_err,
        "err_mse_survivors_only": surv_err,
        "err_ratio_s200_400_over_s1_50_survivors": float(surv_ratio),
        "loop_align_cos_qp": cos_steps,
        "p_h_norm_t399": float(p_norm[surv, -1].mean()) if surv.any() else float(p_norm[:, -1].mean()),
    }


def _summarize_genes(gp: dict, k: int) -> dict:
    sub = jax.tree.map(lambda x: np.asarray(x)[:k], gp)
    conns, hidden = network_size(jax.tree.map(jnp.asarray, sub))
    out = {
        "conns_mean": float(np.mean(conns)),
        "hidden_mean": float(np.mean(hidden)),
        "eta_median": float(np.median(np.exp(sub["log_eta"]))),
        "decay_median": float(np.median(np.exp(sub["log_decay"]))),
    }
    for key, label in (
        ("pc_log_eta_p", "pc_eta_p"),
        ("pc_log_eta_f", "pc_eta_f"),
        ("pc_log_eta_q", "pc_eta_q"),
        ("pc_log_decay", "pc_decay"),
        ("pc_log_homeo", "pc_homeo"),
    ):
        if key in sub:
            out[f"{label}_median"] = float(np.median(np.exp(sub[key])))
            out[f"{label}_mean"] = float(np.mean(np.exp(sub[key])))
    if "pc_logit_target" in sub:
        sig = 1.0 / (1.0 + np.exp(-sub["pc_logit_target"]))
        out["pc_target_act_median"] = float(np.median(sig))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--genomes", required=True, help="path to predictive-coding growing genomes .npz")
    p.add_argument(
        "--benchmarks",
        default="patch-v3,food-v1,water-64-v2",
        help="comma-separated list of arenas to evaluate knockouts on",
    )
    p.add_argument("--trace-bench", default="patch-v3", help="arena for within-life err_mse & loop alignment trace")
    p.add_argument("--seeds", type=int, default=32)
    p.add_argument("--top", type=int, default=8)
    p.add_argument("--batch", type=int, default=64)
    args = p.parse_args(argv)

    d = snapshot.load_genomes(args.genomes)
    cfg = d["config"]
    if not bool(cfg.get("GROW_PREDICTIVE", False)):
        raise ValueError(f"{args.genomes} does not have GROW_PREDICTIVE=True in config")
    gp = d["genome_params"]["params"]["growing"]
    k = min(args.top, int(gp["w0"].shape[0]))
    seeds = list(range(args.seeds))

    report: dict = {
        "genomes": args.genomes,
        "top": k,
        "seeds": args.seeds,
        "evolved_genes": _summarize_genes(gp, k),
        "trace": {},
        "knockouts": {},
    }

    # 1. Within-life error trajectory & loop alignment on trace-bench (and food-v1 if distinct).
    trace_benches = [args.trace_bench]
    if "food-v1" not in trace_benches:
        trace_benches.append("food-v1")
    for bname in trace_benches:
        ar = Arena(cfg, ("growing",), steps=400, benchmark=bname)
        tpl = ar.template(jax.random.PRNGKey(0))
        gs = [
            ar.genome(
                "growing",
                {**tpl, "params": {**tpl["params"], "growing": jax.tree.map(lambda a, i=i: jnp.asarray(a[i]), gp)}},
            )
            for i in range(k)
        ]
        report["trace"][bname] = _trace_pc_episode(ar, gs, seeds, batch=args.batch)

    # 2. Causal knockouts across benchmarks.
    conds = [
        ("full", lambda g: g),
        ("pc_off", pc_off),
        ("pc_f_only_off", _pc_f_only_off),
        ("hebb_off", _hebb_off),
        ("learning_off", learning_off),
    ]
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
            b_out[cname] = {
                "food": float(res.food.mean()),
                "steps_alive": float(res.steps_alive.mean()),
            }
        full_food = b_out["full"]["food"]
        for cname in ("pc_off", "pc_f_only_off", "hebb_off", "learning_off"):
            b_out[cname]["delta_vs_full"] = b_out[cname]["food"] - full_food
        report["knockouts"][bname] = b_out

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
