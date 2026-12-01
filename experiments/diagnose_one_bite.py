"""Diagnoses why HebbianBrain + ES fails to learn cue associations (ADR 0003, mail 018).

    XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 .venv/bin/python experiments/diagnose_one_bite.py

Runs two controlled diagnostics on a minimal 1-bite 2-choice cue task (exact discrete energy changes, exact
HebbianBrain update equations including Oja):
1. Existence test via rank-normalized antithetic OpenAI-ES (NES): searches directly for ANY genome that solves
   the 1-bite task across 7 brain variants:
   - baseline:       exact HebbianBrain inputs [c_L*amt_L, c_R*amt_R, logE/5, 1] and M(t) = tanh((dE - base) / 8)
   - no_travel_neg:  baseline inputs, M(t) ignores small non-eating travel drops (dE > -1.4 when dE < base)
   - raw_dE_M:       baseline inputs, fixed neutral baseline M(t) = tanh((dE + 0.25) / 8)
   - dE_act:         adds [tanh(dE / 8), last_action] to inputs(obs)
   - dE_act_static:  dE_act with learning off and inherited wr_0 (pure recurrent meta-RL control)
   - 2chan:          separate [amt_L, amt_R, c_L, c_R, logE/5, 1] (no colour*amount ambiguity)
   - 2chan_dE_act:   separate [amt_L, amt_R, c_L, c_R, logE/5, tanh(dE/8), last_action, 1]
   Evaluates every winner with learning ON and OFF, and splits random-colour seeds into opposite-sign vs same-sign.
2. Optimizer / selection-noise test: runs our exact arena truncation ES (32 elites of 256) with 8 vs 32 vs 64
   seeds per generation, mut_std 0.03 vs 0.05, and elite re-scoring on the same minimal task.
"""

from __future__ import annotations

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.hebbian import (
    BASELINE_RATE,
    INIT_WEIGHT_STD,
    M_SCALE,
    OJA_START,
    RETAIN_MAX,
    W_MAX,
    _eligibility,
    _oja_shrink,
    _rule,
)


def _sample_episode(rng, task: str):
    """Draws (c_good, c_bad) in [-1, 1] for one synthetic episode."""
    r1, r2, r_coin = jax.random.split(rng, 3)
    if task == "fixed_sign":
        pol = jnp.where(jax.random.bernoulli(r_coin), 1.0, -1.0)
        return pol, -pol
    span = 0.75
    ua = jax.random.uniform(r1, (32,), minval=-span, maxval=span)
    ub = jax.random.uniform(r2, (32,), minval=-span, maxval=span)
    ca = jnp.where(ua >= 0.0, ua + 0.25, ua - 0.25)
    cb = jnp.where(ub >= 0.0, ub + 0.25, ub - 0.25)
    ok = jnp.abs(ca - cb) >= 0.5
    pick = jnp.where(ok.any(), jnp.argmax(ok), jnp.argmax(jnp.abs(ca - cb)))
    a, b = ca[pick], cb[pick]
    swap = jax.random.bernoulli(r_coin)
    return jnp.where(swap, a, b), jnp.where(swap, b, a)


def init_syn_genome(rng, n_in: int, hidden: int = 16, n_out: int = 1, *, oja: float = OJA_START, wr_init: bool = False):
    """Initializes a HebbianBrain-shaped genome for the minimal synthetic task."""
    k1, k2, kr, kk, kw1, kw2, kwr = jax.random.split(rng, 7)

    def layer(key, n, noise=True):
        g = {
            "abcde": 0.3 * jax.random.normal(key, (5, n)),
            "log_eta": jnp.asarray(np.log(0.1), jnp.float32),
            "logit_trace": jnp.asarray(2.0, jnp.float32),
            "log_decay": jnp.asarray(np.log(1e-3), jnp.float32),
            "oja": jnp.full((n,), oja, jnp.float32),
        }
        if noise:
            g["log_noise"] = jnp.asarray(np.log(0.1), jnp.float32)
        return g

    g = {
        "w1_0": INIT_WEIGHT_STD * jax.random.normal(kw1, (hidden, n_in)),
        "w2_0": INIT_WEIGHT_STD * jax.random.normal(kw2, (n_out, hidden)),
        "l1": layer(k1, hidden, noise=True),
        "l2": layer(k2, n_out, noise=True),
        "lr": layer(kr, hidden, noise=False),
        "retain": jax.random.uniform(kk, (hidden,), minval=0.0, maxval=0.9),
    }
    if wr_init:
        g["wr_0"] = INIT_WEIGHT_STD * jax.random.normal(kwr, (hidden, hidden))
    return g


def _syn_learning_off(params: dict) -> dict:
    out = dict(params)
    for layer in ("l1", "l2", "lr"):
        g = dict(out[layer])
        g["log_eta"] = jnp.full_like(g["log_eta"], -jnp.inf)
        g["log_decay"] = jnp.full_like(g["log_decay"], -jnp.inf)
        out[layer] = g
    return out


def make_syn_rollout(
    *,
    task: str = "fixed_sign",
    variant: str = "baseline",
    steps: int = 20,
    flip_step: int = 10,
    poison_ratio: float = 0.25,
    travel_steps: int = 0,
    hidden: int = 16,
):
    """Builds jitted vmapped rollouts (exact discrete energy) returning (acc_pre, acc_post, score, opp_sign)."""
    n_in = {
        "baseline": 4,
        "no_travel_neg": 4,
        "raw_dE_M": 4,
        "dE_act": 6,
        "dE_act_static": 6,
        "2chan": 6,
        "2chan_dE_act": 8,
    }[variant]

    def run_one(genome, key):
        k_ep, k_brain, k_steps = jax.random.split(key, 3)
        c_good0, c_bad0 = _sample_episode(k_ep, task)
        opp_sign = (c_good0 * c_bad0) < 0.0
        period = travel_steps + 1
        step_keys = jax.random.split(k_steps, steps * period)

        abcde1, eta1, trace1, decay1, noise1 = _rule(genome["l1"])
        abcde2, eta2, trace2, decay2, noise2 = _rule(genome["l2"])
        abcder, etar, tracer, decayr, _ = _rule(genome["lr"])
        if variant == "dE_act_static":
            eta1 = eta2 = etar = jnp.asarray(0.0, jnp.float32)
            decay1 = decay2 = decayr = jnp.asarray(0.0, jnp.float32)
        retain = jnp.clip(genome["retain"], 0.0, RETAIN_MAX)

        w1_0 = jnp.clip(genome["w1_0"], -W_MAX, W_MAX)
        w2_0 = jnp.clip(genome["w2_0"], -W_MAX, W_MAX)
        wr_0 = jnp.clip(genome["wr_0"], -W_MAX, W_MAX) if "wr_0" in genome else jnp.zeros((hidden, hidden))

        carry0 = {
            "w1": w1_0,
            "w2": w2_0,
            "wr": wr_0,
            "e1": jnp.zeros((hidden, n_in)),
            "e2": jnp.zeros((1, hidden)),
            "er": jnp.zeros((hidden, hidden)),
            "h": jnp.zeros((hidden,)),
            "energy": jnp.asarray(32.0, jnp.float32),
            "last_energy": jnp.asarray(32.0, jnp.float32),
            "baseline": jnp.asarray(-0.25, jnp.float32),
            "started": jnp.asarray(0.0, jnp.float32),
            "last_act": jnp.asarray(0.0, jnp.float32),
            "rng": k_brain,
        }

        def body(carry, t):
            ks = step_keys[t]
            choice_idx = t // period
            in_travel = (t % period) < travel_steps
            flipped = (flip_step > 0) & (choice_idx >= flip_step)
            c_good = jnp.where(flipped, c_bad0, c_good0)
            c_bad = jnp.where(flipped, c_good0, c_bad0)

            k_side, k_amt = jax.random.split(ks)
            good_left = jax.random.bernoulli(k_side)
            c_l = jnp.where(good_left, c_good, c_bad)
            c_r = jnp.where(good_left, c_bad, c_good)
            amts = jax.random.uniform(k_amt, (2,), minval=0.4, maxval=1.0)
            amt_l, amt_r = amts[0], amts[1]

            energy = carry["energy"]
            d_energy = energy - carry["last_energy"]
            if variant == "raw_dE_M":
                m = jnp.tanh((d_energy + 0.25) / M_SCALE) * carry["started"]
                baseline = carry["baseline"]
            elif variant == "no_travel_neg":
                diff = d_energy - carry["baseline"]
                diff = jnp.where((diff < 0.0) & (d_energy > -1.4), 0.0, diff)
                m = jnp.tanh(diff / M_SCALE) * carry["started"]
                baseline = carry["baseline"] + BASELINE_RATE * (d_energy - carry["baseline"]) * carry["started"]
            else:
                m = jnp.tanh((d_energy - carry["baseline"]) / M_SCALE) * carry["started"]
                baseline = carry["baseline"] + BASELINE_RATE * (d_energy - carry["baseline"]) * carry["started"]

            w1 = jnp.clip((1.0 - decay1) * carry["w1"] + eta1 * m * carry["e1"], -W_MAX, W_MAX)
            w2 = jnp.clip((1.0 - decay2) * carry["w2"] + eta2 * m * carry["e2"], -W_MAX, W_MAX)
            wr = jnp.clip((1.0 - decayr) * carry["wr"] + etar * m * carry["er"], -W_MAX, W_MAX)

            log_e = jnp.log(jnp.maximum(energy, 1.0)) / 5.0
            d_e_in = jnp.tanh(d_energy / M_SCALE) * carry["started"]
            if variant in ("baseline", "no_travel_neg", "raw_dE_M"):
                x = jnp.array([c_l * amt_l, c_r * amt_r, log_e, 1.0])
            elif variant in ("dE_act", "dE_act_static"):
                x = jnp.array([c_l * amt_l, c_r * amt_r, log_e, d_e_in, carry["last_act"], 1.0])
            elif variant == "2chan":
                x = jnp.array([amt_l, amt_r, c_l, c_r, log_e, 1.0])
            elif variant == "2chan_dE_act":
                x = jnp.array([amt_l, amt_r, c_l, c_r, log_e, d_e_in, carry["last_act"], 1.0])
            else:
                raise ValueError(variant)

            rng, k1, k2 = jax.random.split(carry["rng"], 3)
            h_prev = carry["h"]
            n1 = noise1 * jax.random.normal(k1, (hidden,))
            h = retain * h_prev + (1.0 - retain) * jnp.tanh(w1 @ x + wr @ h_prev + n1)
            n2 = noise2 * jax.random.normal(k2, (1,))
            y = jnp.tanh(w2 @ h + n2)

            w1 = w1 * _oja_shrink(genome["l1"], eta1, h)
            w2 = w2 * _oja_shrink(genome["l2"], eta2, y)
            wr = wr * _oja_shrink(genome["lr"], etar, h)

            e1 = trace1 * carry["e1"] + _eligibility(abcde1, x, h, n1)
            e2 = trace2 * carry["e2"] + _eligibility(abcde2, h, y, n2)
            er = tracer * carry["er"] + _eligibility(abcder, h_prev, h, n1)

            act = y[0]
            picked_left = act > 0.0
            correct = (picked_left == good_left).astype(jnp.float32)
            food_gain = 6.4 * jnp.where(good_left, amt_l, amt_r)
            poison_loss = poison_ratio * 6.4 * jnp.where(good_left, amt_r, amt_l)
            bite_dE = jnp.where(picked_left == good_left, food_gain, -poison_loss) - 0.35
            step_dE = jnp.where(in_travel, -0.75, bite_dE)
            new_energy = jnp.clip(energy + step_dE, 1.0, 128.0)

            new_carry = {
                "w1": w1,
                "w2": w2,
                "wr": wr,
                "e1": e1,
                "e2": e2,
                "er": er,
                "h": h,
                "energy": new_energy,
                "last_energy": energy,
                "baseline": baseline,
                "started": jnp.ones(()),
                "last_act": jnp.where(in_travel, carry["last_act"], act),
                "rng": rng,
            }
            return new_carry, (correct, ~in_travel, choice_idx)

        _, (corr, is_choice, cidx) = jax.lax.scan(body, carry0, jnp.arange(steps * period))
        pre_end = flip_step if flip_step > 0 else steps
        pre_mask = is_choice & (cidx >= 1) & (cidx < pre_end)
        post_mask = is_choice & (cidx >= pre_end + 1) & (cidx < steps) if flip_step > 0 else jnp.zeros_like(pre_mask)
        acc_pre = (corr * pre_mask).sum() / jnp.maximum(pre_mask.sum(), 1.0)
        acc_post = (corr * post_mask).sum() / jnp.maximum(post_mask.sum(), 1.0)
        score = 0.5 * (acc_pre + acc_post) if flip_step > 0 else acc_pre
        return acc_pre, acc_post, score, opp_sign

    return n_in, jax.jit(jax.vmap(run_one, in_axes=(None, 0))), jax.jit(jax.vmap(run_one, in_axes=(0, 0)))


def _eval_summary(eval_one, params, flip_step: int) -> dict[str, float]:
    val_keys = jax.random.split(jax.random.PRNGKey(999), 256)
    pre, post, sc, opp = jax.device_get(eval_one(params, val_keys))
    pre, post, sc, opp = np.asarray(pre), np.asarray(post), np.asarray(sc), np.asarray(opp)
    pre_off, post_off, sc_off, _ = jax.device_get(eval_one(_syn_learning_off(params), val_keys))
    return {
        "pre": float(pre.mean()),
        "post": float(post.mean()) if flip_step > 0 else float("nan"),
        "score": float(sc.mean()),
        "score_off": float(np.asarray(sc_off).mean()),
        "pre_opp": float(pre[opp].mean()) if opp.any() else float("nan"),
        "pre_same": float(pre[~opp].mean()) if (~opp).any() else float("nan"),
    }


def train_openai_es(
    task: str,
    variant: str,
    *,
    flip_step: int,
    travel_steps: int,
    poison_ratio: float = 0.25,
    steps_opt: int = 500,
    half_pop: int = 128,
    seeds_per_step: int = 32,
    sigma: float = 0.15,
    lr: float = 0.05,
):
    """Rank-normalized antithetic OpenAI-ES (fast black-box existence test with exact discrete rewards)."""
    wr_init = variant == "dE_act_static"
    n_in, eval_one, eval_flat = make_syn_rollout(
        task=task,
        variant=variant,
        flip_step=flip_step,
        travel_steps=travel_steps,
        poison_ratio=poison_ratio,
    )
    center = init_syn_genome(jax.random.PRNGKey(0), n_in, wr_init=wr_init)
    leaves0, treedef = jax.tree.flatten(center)
    shapes = [x.shape for x in leaves0]
    sizes = [int(np.prod(s)) for s in shapes]
    offsets = np.cumsum([0, *sizes])
    dim = int(offsets[-1])
    theta = jnp.concatenate([x.reshape(-1) for x in leaves0])

    def unflatten(vec):
        parts = [vec[offsets[i] : offsets[i + 1]].reshape(shapes[i]) for i in range(len(shapes))]
        return jax.tree.unflatten(treedef, parts)

    pop_size = 2 * half_pop
    pi = jnp.repeat(jnp.arange(pop_size), seeds_per_step)
    si = jnp.tile(jnp.arange(seeds_per_step), pop_size)

    @jax.jit
    def step_fn(theta, m, v, t, rng):
        r_eps, r_seed = jax.random.split(rng)
        eps = jax.random.normal(r_eps, (half_pop, dim))
        all_eps = jnp.concatenate([eps, -eps], axis=0)
        pop_vecs = theta[None, :] + sigma * all_eps
        pop_trees = jax.vmap(unflatten)(pop_vecs)
        s_keys = jax.random.split(r_seed, seeds_per_step)
        _, _, sc, _ = eval_flat(jax.tree.map(lambda x: x[pi], pop_trees), s_keys[si])
        fit = sc.reshape(pop_size, seeds_per_step).mean(axis=1)
        # Centered rank shaping in [-0.5, 0.5]
        ranks = jnp.argsort(jnp.argsort(fit)).astype(jnp.float32) / (pop_size - 1) - 0.5
        grad = -(ranks @ all_eps) / (pop_size * sigma)
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad * grad
        m_hat = m / (1.0 - 0.9**t)
        v_hat = v / (1.0 - 0.999**t)
        theta = theta - lr * m_hat / (jnp.sqrt(v_hat) + 1e-8)
        return theta, m, v

    m = jnp.zeros_like(theta)
    v = jnp.zeros_like(theta)
    rng = jax.random.PRNGKey(1)
    for t in range(1, steps_opt + 1):
        rng, k = jax.random.split(rng)
        theta, m, v = step_fn(theta, m, v, jnp.asarray(t, jnp.float32), k)

    return _eval_summary(eval_one, unflatten(theta), flip_step)


def train_truncation_es(
    task: str,
    variant: str,
    *,
    flip_step: int,
    travel_steps: int,
    poison_ratio: float = 0.25,
    generations: int = 400,
    pop_size: int = 256,
    elites: int = 32,
    seeds_per_gen: int = 8,
    mut_std: float = 0.03,
    rescore_elites: bool = False,
):
    """Truncation ES (same algorithm as es/search.py) on the minimal 1-bite task."""
    wr_init = variant == "dE_act_static"
    n_in, eval_one, eval_flat = make_syn_rollout(
        task=task,
        variant=variant,
        flip_step=flip_step,
        travel_steps=travel_steps,
        poison_ratio=poison_ratio,
    )
    rng = jax.random.PRNGKey(0)
    rng, k_init = jax.random.split(rng)
    pop = jax.vmap(lambda k: init_syn_genome(k, n_in, wr_init=wr_init))(jax.random.split(k_init, pop_size))

    def mutate(key, g):
        leaves, treedef = jax.tree.flatten(g)
        ks = jax.random.split(key, len(leaves))
        return jax.tree.unflatten(
            treedef, [x + mut_std * jax.random.normal(k, x.shape) for x, k in zip(leaves, ks, strict=True)]
        )

    @jax.jit
    def es_step(pop, rng):
        r_s, r_t, r_p, r_m, r_re = jax.random.split(rng, 5)
        s_keys = jax.random.split(r_s, seeds_per_gen)
        pi = jnp.repeat(jnp.arange(pop_size), seeds_per_gen)
        si = jnp.tile(jnp.arange(seeds_per_gen), pop_size)
        _, _, sc, _ = eval_flat(jax.tree.map(lambda x: x[pi], pop), s_keys[si])
        score = sc.reshape(pop_size, seeds_per_gen).mean(axis=1)
        order = jnp.argsort(-(score + 1e-6 * jax.random.uniform(r_t, (pop_size,))))
        if rescore_elites:
            cand = order[: 2 * elites]
            re_keys = jax.random.split(r_re, seeds_per_gen)
            cpi = jnp.repeat(cand, seeds_per_gen)
            csi = jnp.tile(jnp.arange(seeds_per_gen), 2 * elites)
            _, _, sc2, _ = eval_flat(jax.tree.map(lambda x: x[cpi], pop), re_keys[csi])
            sc2 = sc2.reshape(2 * elites, seeds_per_gen).mean(axis=1)
            el_idx = cand[jnp.argsort(-sc2)[:elites]]
        else:
            el_idx = order[:elites]
        parents = jax.tree.map(lambda x: x[el_idx], pop)
        pick = jax.random.randint(r_p, (pop_size - elites,), 0, elites)
        chosen = jax.tree.map(lambda x: x[pick], parents)
        kids = jax.vmap(mutate)(jax.random.split(r_m, pop_size - elites), chosen)
        new_pop = jax.tree.map(lambda a, b: jnp.concatenate([a, b], axis=0), parents, kids)
        return new_pop, el_idx[0]

    best_idx = 0
    for _ in range(generations):
        rng, k = jax.random.split(rng)
        pop, best_idx = es_step(pop, k)

    top = jax.tree.map(lambda x: x[int(best_idx)], pop)
    return _eval_summary(eval_one, top, flip_step)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nes-steps", type=int, default=500)
    p.add_argument("--es-gens", type=int, default=400)
    args = p.parse_args(argv)
    t0 = time.perf_counter()
    print(f"Devices: {jax.devices()}\n")

    print("=== PART 1: Existence test via Antithetic OpenAI-ES (exact discrete rewards) ===")
    print("Metric: post-bite accuracy (chance = 0.50, optimal = 1.00)\n")
    configs = [
        ("fixed_sign", 10, 0, 0.25, "Fixed +1/-1, mid-life flip, 0 travel, mild poison (0.25)"),
        ("fixed_sign", 10, 4, 0.25, "Fixed +1/-1, mid-life flip, 4 travel (dE=-0.75), mild poison (0.25)"),
        ("fixed_sign", 10, 4, 1.00, "Fixed +1/-1, mid-life flip, 4 travel (dE=-0.75), full poison (1.00)"),
        ("rand_colour", 0, 0, 0.25, "Random colours [-1,-0.25]U[0.25,1], 0 travel, mild poison (0.25)"),
        ("rand_colour", 0, 4, 0.25, "Random colours [-1,-0.25]U[0.25,1], 4 travel, mild poison (0.25)"),
    ]
    variants = ("baseline", "no_travel_neg", "raw_dE_M", "dE_act", "dE_act_static", "2chan", "2chan_dE_act")
    for task, flip, travel, pr, title in configs:
        print(f"--- {title} ---")
        for var in variants:
            res = train_openai_es(
                task, var, flip_step=flip, travel_steps=travel, poison_ratio=pr, steps_opt=args.nes_steps
            )
            if flip > 0:
                print(
                    f"  {var:14s}: pre={res['pre']:.3f}  post={res['post']:.3f}  "
                    f"mean={res['score']:.3f}  off={res['score_off']:.3f}"
                )
            else:
                print(
                    f"  {var:14s}: all={res['pre']:.3f}  off={res['score_off']:.3f}  "
                    f"(opp={res['pre_opp']:.3f}, same={res['pre_same']:.3f})"
                )
        print()

    print("=== PART 2: Arena Truncation ES (32 elites of 256) selection-noise & variant test ===")
    es_cases = [
        ("fixed_sign", 10, 0, 0.25, "baseline", 8, 0.03, False),
        ("fixed_sign", 10, 0, 0.25, "baseline", 8, 0.05, False),
        ("fixed_sign", 10, 0, 0.25, "baseline", 32, 0.05, False),
        ("fixed_sign", 10, 0, 0.25, "baseline", 64, 0.05, False),
        ("fixed_sign", 10, 0, 0.25, "baseline", 16, 0.05, True),
        ("fixed_sign", 10, 4, 0.25, "baseline", 32, 0.05, False),
        ("fixed_sign", 10, 4, 0.25, "no_travel_neg", 32, 0.05, False),
        ("fixed_sign", 10, 4, 0.25, "dE_act", 32, 0.05, False),
        ("fixed_sign", 10, 4, 0.25, "dE_act_static", 32, 0.05, False),
        ("rand_colour", 0, 0, 0.25, "baseline", 32, 0.05, False),
        ("rand_colour", 0, 0, 0.25, "dE_act", 32, 0.05, False),
        ("rand_colour", 0, 0, 0.25, "2chan_dE_act", 32, 0.05, False),
        ("rand_colour", 0, 4, 0.25, "2chan_dE_act", 32, 0.05, False),
    ]
    for task, flip, travel, pr, var, n_seeds, mut, rescore in es_cases:
        res = train_truncation_es(
            task,
            var,
            flip_step=flip,
            travel_steps=travel,
            poison_ratio=pr,
            generations=args.es_gens,
            seeds_per_gen=n_seeds,
            mut_std=mut,
            rescore_elites=rescore,
        )
        tag = f"{task:11s} tr={travel} {var:14s} s={n_seeds:2d} m={mut:.2f}" + (" +re" if rescore else "    ")
        if flip > 0:
            print(f"  {tag}: pre={res['pre']:.3f}  post={res['post']:.3f}  off={res['score_off']:.3f}")
        else:
            print(
                f"  {tag}: all={res['pre']:.3f}  off={res['score_off']:.3f}  "
                f"(opp={res['pre_opp']:.3f}, same={res['pre_same']:.3f})"
            )

    print(f"\nDone in {time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
