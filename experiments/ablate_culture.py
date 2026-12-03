"""ADR 0005 Step 5: 2-generation cultural transmission and cross-fostering proof test (`culture-v1`).

Evaluates naive newborn learners (fresh `initialize_carry`, zero Lamarckian weight copying) in 4 arms on
identical held-out seeds and random cue polarities:
  1. `cross_foster_forager`: newborn placed with a knowledgeable `forager` demonstrator (Population B habit)
  2. `two_gen_conspecific`: newborn placed with an evolved conspecific demonstrator after 200 solo steps
  3. `solo_orphan`: newborn alone after identical 200-step world warmup
  4. `cross_foster_imitation_off`: same as arm 1 with `imitation_off(params)` (imitation M(t) weights zeroed)
"""

from __future__ import annotations

import argparse
import json

import jax
import numpy as np

from evolutionary_neural_networks import snapshot
from evolutionary_neural_networks.bench.arena import Arena
from evolutionary_neural_networks.brains.growing import imitation_off, learning_off, retina_off


def _summarize(res) -> dict:
    f = res.learner_food_t
    al = res.learner_alive_t
    p = res.learner_poison_t
    bins = [(0, 50), (50, 150), (150, f.shape[1])]
    rate_by_bin = {f"{a}-{b}": float(f[:, a:b].sum() / max(float(al[:, a:b].sum()), 1.0)) for a, b in bins}
    any_bite = (f > 0.0) | (p > 0.5)
    has_bite = any_bite.any(axis=1)
    first_t = np.argmax(any_bite, axis=1)
    first_is_poison = p[np.arange(p.shape[0]), first_t] > 0.5
    first_poison_frac = float(first_is_poison[has_bite].mean()) if has_bite.any() else float("nan")
    tot_edible = float((f > 0.0).sum())
    tot_poison = float((p > 0.5).sum())
    return {
        "learner_food": float(res.learner_food.mean()),
        "learner_steps_alive": float(res.learner_steps_alive.mean()),
        "demo_food": float(res.demo_food.mean()),
        "demo_steps_alive": float(res.demo_steps_alive.mean()),
        "poison_bites": float(p.sum(axis=1).mean()),
        "early_poison_bites_0_50": float(p[:, :50].sum(axis=1).mean()),
        "poison_bite_frac": float(tot_poison / max(tot_edible + tot_poison, 1.0)),
        "first_bite_poison_frac": first_poison_frac,
        "food_per_alive_step": rate_by_bin,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--genomes", required=True, help="path to culture-v1 growing genomes .npz checkpoint")
    p.add_argument("--seeds", type=int, default=32)
    p.add_argument("--top", type=int, default=8)
    p.add_argument("--demo-steps", type=int, default=200)
    p.add_argument("--learn-steps", type=int, default=400)
    p.add_argument("--batch", type=int, default=64)
    args = p.parse_args(argv)

    d = snapshot.load_genomes(args.genomes)
    cfg = d["config"]
    gp = d["genome_params"]["params"]["growing"]
    k = min(args.top, int(gp["w0"].shape[0]))
    seeds = list(range(args.seeds))

    ar = Arena(cfg, ("growing",), benchmark="culture-v1")
    tpl = ar.template(jax.random.PRNGKey(0))
    forager_g = ar.genome("forager", tpl)

    def _wrap(params_batch):
        return [
            ar.genome(
                "growing",
                {**tpl, "params": {**tpl["params"], "growing": jax.tree.map(lambda a, i=i: a[i], params_batch)}},
            )
            for i in range(k)
        ]

    g_live = _wrap(gp)
    g_imoff = _wrap(imitation_off(gp))
    g_roff = _wrap(retina_off(gp))
    g_loff = _wrap(learning_off(gp))

    kw = dict(demo_steps=args.demo_steps, learn_steps=args.learn_steps, batch=args.batch)
    r_foster = ar.run_two_gen([(forager_g, g) for g in g_live], seeds, solo_orphan=False, **kw)
    r_consp = ar.run_two_gen([(g, g) for g in g_live], seeds, solo_orphan=False, **kw)
    r_consp_imoff = ar.run_two_gen(
        [(g_d, g_l) for g_d, g_l in zip(g_live, g_imoff, strict=True)], seeds, solo_orphan=False, **kw
    )
    r_orphan = ar.run_two_gen([(forager_g, g) for g in g_live], seeds, solo_orphan=True, **kw)
    r_imoff = ar.run_two_gen([(forager_g, g) for g in g_imoff], seeds, solo_orphan=False, **kw)
    r_roff = ar.run_two_gen([(forager_g, g) for g in g_roff], seeds, solo_orphan=False, **kw)
    r_loff = ar.run_two_gen([(forager_g, g) for g in g_loff], seeds, solo_orphan=False, **kw)

    def _mean_key(name: str) -> float:
        return float(np.asarray(gp[name][:k]).mean()) if name in gp else 0.0

    out = {
        "genomes": args.genomes,
        "top": k,
        "seeds": args.seeds,
        "grow_retina": bool(cfg.get("GROW_RETINA", False)),
        "imitation_w_mean": _mean_key("imitation_w"),
        "social_eat_w_mean": _mean_key("social_eat_w"),
        "ret_soc_eat_w_mean": _mean_key("ret_soc_eat_w"),
        "ret_soc_de_w_mean": _mean_key("ret_soc_de_w"),
        "ret_eta_mean": float(np.exp(np.asarray(gp["ret_log_eta"][:k])).mean()) if "ret_log_eta" in gp else 0.0,
        "ret_trace_mean": float((1.0 / (1.0 + np.exp(-np.asarray(gp["ret_logit_trace"][:k])))).mean())
        if "ret_logit_trace" in gp
        else 0.0,
        "ret_decay_mean": float(np.exp(np.asarray(gp["ret_log_decay"][:k])).mean()) if "ret_log_decay" in gp else 0.0,
        "cross_foster_forager": _summarize(r_foster),
        "cross_foster_imitation_off": _summarize(r_imoff),
        "cross_foster_retina_off": _summarize(r_roff),
        "cross_foster_learning_off": _summarize(r_loff),
        "two_gen_conspecific": _summarize(r_consp),
        "two_gen_conspecific_imitation_off": _summarize(r_consp_imoff),
        "solo_orphan": _summarize(r_orphan),
        "foster_vs_orphan_gain": float(r_foster.learner_food.mean() - r_orphan.learner_food.mean()),
        "imitation_ablation_drop": float(r_foster.learner_food.mean() - r_imoff.learner_food.mean()),
        "conspecific_imitation_drop": float(r_consp.learner_food.mean() - r_consp_imoff.learner_food.mean()),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
