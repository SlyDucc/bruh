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

Episode tracing and evaluation live in `_ablate_social_eval.py`; this
module owns the CLI, wiring stats, and report assembly.

Usage:
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 .venv/bin/python experiments/ablate_social.py \
        --coop runs/es-grow-coop1-.../genomes-best.npz \
        --ctrl runs/es-grow-coop1-ctrl-.../genomes-best.npz \
        --benchmark coop-v1 --ctrl-benchmark coop-v1-ctrl --seeds 32 --top 8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from _ablate_social_eval import _record_and_eval_episode, _wrap_msg_zero

from evolutionary_neural_networks import snapshot
from evolutionary_neural_networks.bench.arena import Arena
from evolutionary_neural_networks.brains import growing


def _load_top(path: str, top_k: int) -> tuple[dict, dict, dict]:
    """Load the top-k growing genome params, config, and metadata from a checkpoint."""
    data = snapshot.load_genomes(path)
    gp = jax.tree.map(
        lambda a: jnp.asarray(a[:top_k]), growing.upgrade_genome(data["genome_params"]["params"]["growing"])
    )
    return gp, data["config"], data.get("meta", {})


def _best_gen(meta: dict) -> int:
    """Return the 1-based best generation recorded in checkpoint metadata."""
    return int(meta.get("best_generation", meta.get("generation", -1))) + 1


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


def _parse_args(argv=None) -> argparse.Namespace:
    """Parse the `ablate_social.py` command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--coop", required=True, help="path to cooperative checkpoint (genomes-best.npz)")
    p.add_argument("--ctrl", default=None, help="optional path to matched-input solo control checkpoint")
    p.add_argument("--benchmark", default="coop-v1")
    p.add_argument("--ctrl-benchmark", default="coop-v1-ctrl")
    p.add_argument("--seeds", type=int, default=32)
    p.add_argument("--top", type=int, default=8)
    p.add_argument("--out", default=None, help="optional JSON output path")
    return p.parse_args(argv)


def _pack(ar: Arena, tmpl: dict, gp: dict, top: int) -> list[dict]:
    """Pack the top-k genome params into per-elite arena genome dicts."""
    return [ar.genome("growing", tmpl, {"growing": jax.tree.map(lambda x, k=i: x[k], gp)}) for i in range(top)]


def _run_group_ablations(cfg_coop: dict, gp_coop: dict, benchmark: str, seeds: list[int], top: int):
    """Run full, learning-off, and message-zeroed group scores for the coop elites."""
    ar_full = Arena(cfg_coop, ("growing",), steps=400, benchmark=benchmark)
    tmpl = ar_full.template(jax.random.PRNGKey(0))
    gs_on = _pack(ar_full, tmpl, gp_coop, top)
    gs_off = _pack(ar_full, tmpl, growing.learning_off(gp_coop), top)
    k = ar_full.num_alive
    res_on = ar_full.run_group([[g] * k for g in gs_on], seeds, batch=128)
    res_off = ar_full.run_group([[g] * k for g in gs_off], seeds, batch=128)
    ar_zero = Arena(cfg_coop, ("growing",), steps=400, benchmark=benchmark)
    _wrap_msg_zero(ar_zero)
    res_zero = ar_zero.run_group([[g] * k for g in gs_on], seeds, batch=128)
    return ar_full, gs_on, k, res_on, res_off, res_zero


def _mean_trace(trace_rows: list[dict]) -> dict:
    """Average each trace metric over the top-k per-genome rows, ignoring NaNs."""
    return {key: float(np.nanmean([r[key] for r in trace_rows])) for key in trace_rows[0]}


def _base_report(args, meta_coop, k, res_on, res_off, res_zero, res_solo, mean_trace) -> dict:
    """Assemble the benchmark, food, and mutual-information fields of the report."""
    return {
        "benchmark": args.benchmark,
        "ctrl_benchmark": args.ctrl_benchmark,
        "coop_path": args.coop,
        "coop_best_gen": _best_gen(meta_coop),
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
    }


def _role_report(k, res_on, res_zero, mean_trace) -> dict:
    """Assemble the role-0 and role-1 food and survival fields of the report."""
    return {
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
    }


def _tail_report(mean_trace, wiring_coop) -> dict:
    """Assemble the message, geometry, hit, and wiring fields closing the report."""
    return {
        "msg_std": mean_trace["msg_std"],
        "nn_dist_cells": mean_trace["nn_dist_cells"],
        "frac_in_vision": mean_trace["frac_in_vision"],
        "frac_in_hearing": mean_trace["frac_in_hearing"],
        "hit_mean": mean_trace["hit_mean"],
        "pred_kills_per_ep": mean_trace["pred_kills_per_ep"],
        "pred_damage_per_ep": mean_trace["pred_damage_per_ep"],
        "wiring_coop": wiring_coop,
    }


def _ctrl_report(args, wiring_coop, seeds: list[int], k: int) -> dict:
    """Score the matched-input ctrl checkpoint solo and in the group benchmark."""
    gp_ctrl, cfg_ctrl, meta_ctrl = _load_top(args.ctrl, args.top)
    wiring_ctrl = _social_wiring_stats(gp_ctrl, cfg_ctrl)
    ar_c = Arena(cfg_ctrl, ("growing",), steps=400, benchmark=args.ctrl_benchmark)
    tc = ar_c.template(jax.random.PRNGKey(0))
    gc_on = _pack(ar_c, tc, gp_ctrl, args.top)
    gc_off = _pack(ar_c, tc, growing.learning_off(gp_ctrl), args.top)
    rc_on = ar_c.run(gc_on, seeds, batch=256)
    rc_off = ar_c.run(gc_off, seeds, batch=256)
    # Also test ctrl genomes inside the group benchmark!
    ar_cg = Arena(cfg_ctrl, ("growing",), steps=400, benchmark=args.benchmark)
    gcg = _pack(ar_cg, ar_cg.template(jax.random.PRNGKey(0)), gp_ctrl, args.top)
    rcg = ar_cg.run_group([[g] * k for g in gcg], seeds, batch=128)
    return {
        "path": args.ctrl,
        "best_gen": _best_gen(meta_ctrl),
        "food_solo_on": float(rc_on.food.mean()),
        "food_solo_off": float(rc_off.food.mean()),
        "food_in_group": float(rcg.food.mean()),
        "wiring_ctrl": wiring_ctrl,
        "social_brain_conns_delta": wiring_coop["conns_mean"] - wiring_ctrl["conns_mean"],
        "social_brain_hidden_delta": wiring_coop["hidden_mean"] - wiring_ctrl["hidden_mean"],
    }


def main(argv=None) -> int:
    """Run the social ablations and trace metrics, print the JSON report, and write it if asked."""
    args = _parse_args(argv)
    seeds = list(range(args.seeds))
    gp_coop, cfg_coop, meta_coop = _load_top(args.coop, args.top)
    wiring_coop = _social_wiring_stats(gp_coop, cfg_coop)
    # 1. Full, learning_off, and msg_zero on group benchmark
    ar_full, gs_on, k, res_on, res_off, res_zero = _run_group_ablations(
        cfg_coop, gp_coop, args.benchmark, seeds, args.top
    )
    # 2. Trace-based metrics (shuffled messages, MI, group geometry) across top genomes
    trace_rows = [_record_and_eval_episode(ar_full, gs_on[i], seeds, batch=32) for i in range(args.top)]
    mean_trace = _mean_trace(trace_rows)
    # 3. Same coop checkpoint scored solo on ctrl benchmark
    ar_solo = Arena(cfg_coop, ("growing",), steps=400, benchmark=args.ctrl_benchmark)
    gs_solo = _pack(ar_solo, ar_solo.template(jax.random.PRNGKey(0)), gp_coop, args.top)
    res_solo = ar_solo.run(gs_solo, seeds, batch=256)
    report: dict = {
        **_base_report(args, meta_coop, k, res_on, res_off, res_zero, res_solo, mean_trace),
        **_role_report(k, res_on, res_zero, mean_trace),
        **_tail_report(mean_trace, wiring_coop),
    }
    if args.ctrl:
        report["ctrl"] = _ctrl_report(args, wiring_coop, seeds, k)
    print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
