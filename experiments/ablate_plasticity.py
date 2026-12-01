"""Dissects what drives the learning-on vs learning-off gap in evolved Hebbian genomes.

    XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 .venv/bin/python experiments/ablate_plasticity.py \
        runs/es-patch-fresh-20261201-140006/genomes.npz --benchmark patch-v1

Tests three groups of hypotheses on the top genomes of a genome file:
1. Parameter ablations: learning_off, retain=0 (leak memory), per-layer plasticity (l1, l2, lr alone and without lr),
   decay-only (eta=0, decay kept), and noise-off (log_noise=-inf).
2. Weight-freezing and cross-seed transplant controls: capture (w1, w2, wr) at step t (50, 100, 200) during a live
   rollout, then replay with learning_off using either the same seed's frozen weights (all weights, or wr only) or a
   different seed's transplanted weights. If cross-seed transplanted weights match live learning, plasticity is doing
   ontogenetic self-assembly rather than episode-specific adaptation.
3. Modulator controls: replace M(t) with M(t) recorded from a different seed (yoked-M), negated M(t), or constant
   +/-0.5 M(t). Separates contingent reward-modulated credit assignment from unconditioned Hebbian drift.

Also reports weight-change diagnostics: ||w(t) - w_0||, fraction saturated at W_MAX, and cross-seed cosine similarity
of weight changes (high similarity across different seeds indicates seed-independent self-assembly).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import jax
import jax.numpy as jnp
import numpy as np
from agent_brains.brain import logits_to_actions  # JaxLife

from evolutionary_neural_networks import snapshot
from evolutionary_neural_networks.bench.arena import BENCHMARKS, SEED_OFFSET, STEPS, Arena, food_spawned
from evolutionary_neural_networks.bench.score import paired, summarize
from evolutionary_neural_networks.brains.actions import action_logits_size
from evolutionary_neural_networks.brains.hebbian import (
    BASELINE_RATE,
    M_SCALE,
    OUTPUT_LOGITS,
    REPRODUCE_SIGNAL,
    REPRODUCED,
    RETAIN_MAX,
    W_MAX,
    HebbianBrain,
    _eligibility,
    _oja_shrink,
    _rule,
    learning_off,
)
from evolutionary_neural_networks.es.search import VAL_SEED_START, run_only


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("genomes", help="genome file (.npz) to analyze")
    p.add_argument("--benchmark", default=None, help="benchmark name (default: meta['benchmark'] or food-v1)")
    p.add_argument("--top", type=int, default=8, help="number of top genomes from the file to score")
    p.add_argument("--seeds", type=int, default=32, help="number of seeds (0..seeds-1, or --val-seeds)")
    p.add_argument("--val-seeds", action="store_true", help="use validation seeds VAL_SEED_START+ instead of 0..")
    p.add_argument("--steps", type=int, default=STEPS, help="steps per arena")
    p.add_argument("--snap-steps", default="50,100,200", help="comma-separated steps for weight freeze/transplant")
    p.add_argument("--out", default=None, help="optional JSON output path")
    return p.parse_args(argv)


def _freeze_layers(params: dict, layers: tuple[str, ...], *, keep_decay: bool = False) -> dict:
    out = dict(params)
    for layer in layers:
        if layer in out:
            g = dict(out[layer])
            g["log_eta"] = jnp.full_like(g["log_eta"], -jnp.inf)
            if not keep_decay:
                g["log_decay"] = jnp.full_like(g["log_decay"], -jnp.inf)
            out[layer] = g
    return out


def _no_retain(params: dict) -> dict:
    return {**params, "retain": jnp.zeros_like(params["retain"])}


def _no_noise(params: dict) -> dict:
    out = dict(params)
    for layer in ("l1", "l2"):
        if layer in out and "log_noise" in out[layer]:
            out[layer] = {**out[layer], "log_noise": jnp.full_like(out[layer]["log_noise"], -jnp.inf)}
    return out


def _no_oja(params: dict) -> dict:
    out = dict(params)
    for layer in ("l1", "l2", "lr"):
        if layer in out and "oja" in out[layer]:
            out[layer] = {**out[layer], "oja": jnp.zeros_like(out[layer]["oja"])}
    return out


class _ControlledHebbian(HebbianBrain):
    """HebbianBrain with optional M(t) intervention and step/modulator tracking in carry."""

    def __init__(self, config: dict, mode: str = "record", hidden: int = 32):
        super().__init__(config, hidden=hidden)
        self.mode = mode  # "record", "yoked", "negated", "const_neg", "const_pos"

    def initialize_carry(self, rng, input_shape):
        carry = super().initialize_carry(rng, input_shape)
        return {**carry, "last_m": jnp.zeros(()), "step": jnp.int32(0)}

    def apply(self, genome, carry, obs):
        abcde1, eta1, trace1, decay1, noise1 = _rule(genome["l1"])
        abcde2, eta2, trace2, decay2, noise2 = _rule(genome["l2"])
        abcder, etar, tracer, decayr, _ = _rule(genome["lr"])
        retain = jnp.clip(genome["retain"], 0.0, RETAIN_MAX)

        energy = jnp.exp(obs.self[0])
        d_energy = energy - carry["last_energy"]
        born = (obs.self[REPRODUCED] > 0.5) & self.birth_possible(carry["last_energy"])
        m_nat = jnp.where(born, REPRODUCE_SIGNAL, jnp.tanh((d_energy - carry["baseline"]) / M_SCALE))
        m_nat = m_nat * carry["started"]
        keep = carry["started"] * (1.0 - born)
        baseline = carry["baseline"] + BASELINE_RATE * (d_energy - carry["baseline"]) * keep

        if self.mode == "record":
            m = m_nat
        elif self.mode == "yoked":
            m = genome["m_seq"][carry["step"]] * carry["started"]
        elif self.mode == "negated":
            m = -m_nat
        elif self.mode == "const_neg":
            m = -0.5 * carry["started"]
        elif self.mode == "const_pos":
            m = 0.5 * carry["started"]
        else:
            raise ValueError(f"unknown mode {self.mode!r}")

        w1_prev = jnp.where(carry["started"] > 0, carry["w1"], jnp.clip(genome["w1_0"], -W_MAX, W_MAX))
        w2_prev = jnp.where(carry["started"] > 0, carry["w2"], jnp.clip(genome["w2_0"], -W_MAX, W_MAX))
        w1 = jnp.clip((1.0 - decay1) * w1_prev + eta1 * m * carry["e1"], -W_MAX, W_MAX)
        w2 = jnp.clip((1.0 - decay2) * w2_prev + eta2 * m * carry["e2"], -W_MAX, W_MAX)
        wr = jnp.clip((1.0 - decayr) * carry["wr"] + etar * m * carry["er"], -W_MAX, W_MAX)

        rng, k1, k2 = jax.random.split(carry["rng"], 3)
        x = self.inputs(obs)
        h_prev = carry["h"]
        n1 = noise1 * jax.random.normal(k1, (self.hidden,))
        h = retain * h_prev + (1.0 - retain) * jnp.tanh(w1 @ x + wr @ h_prev + n1)
        n2 = noise2 * jax.random.normal(k2, (self.n_out,))
        y = jnp.tanh(w2 @ h + n2)

        w1 = w1 * _oja_shrink(genome["l1"], eta1, h)
        w2 = w2 * _oja_shrink(genome["l2"], eta2, y)
        wr = wr * _oja_shrink(genome["lr"], etar, h)

        e1 = trace1 * carry["e1"] + _eligibility(abcde1, x, h, n1)
        e2 = trace2 * carry["e2"] + _eligibility(abcde2, h, y, n2)
        er = tracer * carry["er"] + _eligibility(abcder, h_prev, h, n1)

        logits = jnp.zeros(action_logits_size(self.config)).at[jnp.array(OUTPUT_LOGITS)].set(y)
        new_carry = {
            "w1": w1,
            "w2": w2,
            "e1": e1,
            "e2": e2,
            "wr": wr,
            "er": er,
            "h": h,
            "last_energy": energy,
            "baseline": baseline,
            "started": jnp.ones(()),
            "rng": rng,
            "last_m": m_nat,
            "step": carry["step"] + jnp.int32(1),
        }
        return logits_to_actions(logits, self.config), new_carry


def _make_controlled_arena(source_config: dict, benchmark: str, steps: int, mode: str) -> Arena:
    arena = Arena(source_config, ("hebbian",), steps=steps, benchmark=benchmark)
    arena.net.brains["hebbian"] = _ControlledHebbian(arena.config, mode=mode)
    run_only(arena.net, "hebbian")
    return arena


def _make_eval_fn(arena: Arena, inject_wr: bool = False, yoked: bool = False):
    """Returns a jitted vmapped evaluator over (hebbian_params, key[, wr_init][, m_seq]) -> (food, alive, f1, f2)."""
    template = arena.template(jax.random.PRNGKey(0))
    brain_type = jnp.int32(arena.names.index("hebbian"))
    others = {k: v for k, v in template["params"].items() if k != "hebbian"}

    def run_one(params, key, wr_init, m_seq):
        if yoked:
            params = {**params, "m_seq": m_seq}
        genome = {"type": brain_type, "params": {**others, "hebbian": params}}
        ws = arena.world.initialize(key)
        a = ws.agent_states
        n = a.alive.shape[0]
        alive = jnp.arange(n) == 0
        hidden = a.hidden_state_params
        if inject_wr:
            h_carry = hidden["hebbian"]
            wr_full = h_carry["wr"].at[0].set(wr_init)
            hidden = {**hidden, "hebbian": {**h_carry, "wr": wr_full}}
        a = a.replace(
            alive=alive,
            energy=jnp.where(alive, arena.config["INITIAL_ENERGY"], 0.0),
            genome_params=jax.tree.map(lambda x: jnp.broadcast_to(x, (n, *jnp.shape(x))), genome),
            hidden_state_params=hidden,
        )
        ws = ws.replace(agent_states=a, t=jnp.int32(ws.t))

        def body(ws, _):
            ws, metrics = arena.world.step(ws, None)
            s = ws.agent_states
            return ws, (metrics["eat_gain"].sum(), s.alive.any())

        _, (food, alive_t) = jax.lax.scan(body, ws, None, arena.steps)
        half = arena.steps // 2
        return food.sum(), alive_t.sum(), food[:half].sum(), food[half:].sum()

    return jax.jit(jax.vmap(run_one))


def _make_recorder_fn(arena: Arena, snap_steps: tuple[int, ...]):
    """Runs live episodes and returns (food, alive, f1, f2, m_seq, w1_snaps, w2_snaps, wr_snaps)."""
    template = arena.template(jax.random.PRNGKey(0))
    brain_type = jnp.int32(arena.names.index("hebbian"))
    others = {k: v for k, v in template["params"].items() if k != "hebbian"}
    snap_idx = jnp.asarray([s - 1 for s in snap_steps], dtype=jnp.int32)

    def run_one(params, key):
        genome = {"type": brain_type, "params": {**others, "hebbian": params}}
        ws = arena.world.initialize(key)
        a = ws.agent_states
        n = a.alive.shape[0]
        alive = jnp.arange(n) == 0
        a = a.replace(
            alive=alive,
            energy=jnp.where(alive, arena.config["INITIAL_ENERGY"], 0.0),
            genome_params=jax.tree.map(lambda x: jnp.broadcast_to(x, (n, *jnp.shape(x))), genome),
        )
        ws = ws.replace(agent_states=a, t=jnp.int32(ws.t))

        def body(ws, _):
            ws, metrics = arena.world.step(ws, None)
            s = ws.agent_states
            c = s.hidden_state_params["hebbian"]
            return ws, (metrics["eat_gain"].sum(), s.alive.any(), c["last_m"][0], c["w1"][0], c["w2"][0], c["wr"][0])

        _, (food, alive_t, m_t, w1_t, w2_t, wr_t) = jax.lax.scan(body, ws, None, arena.steps)
        half = arena.steps // 2
        return (
            food.sum(),
            alive_t.sum(),
            food[:half].sum(),
            food[half:].sum(),
            m_t,
            w1_t[snap_idx],
            w2_t[snap_idx],
            wr_t[snap_idx],
        )

    return jax.jit(jax.vmap(run_one))


def _flat_grid(params, seeds: list[int]):
    """Repeats genome rows and tiles seeds into a flat (G * S,) batch."""
    g = jax.tree.leaves(params)[0].shape[0]
    gi = jnp.asarray(np.repeat(np.arange(g), len(seeds)))
    si = jnp.asarray(np.tile(np.asarray(seeds), g) + SEED_OFFSET)
    p_flat = jax.tree.map(lambda x: jnp.asarray(x)[gi], params)
    keys = jax.vmap(jax.random.PRNGKey)(si)
    return g, len(seeds), p_flat, keys


def _cos_sim_across_seeds(deltas: np.ndarray) -> float:
    """Mean pairwise cosine similarity across seeds for each genome, averaged over genomes. Shape: (G, S, ...)."""
    g, s = deltas.shape[:2]
    v = deltas.reshape(g, s, -1)
    norms = np.linalg.norm(v, axis=-1, keepdims=True)
    valid = norms[..., 0] > 1e-8
    unit = np.where(norms > 1e-8, v / np.maximum(norms, 1e-8), 0.0)
    sims = []
    iu = np.triu_indices(s, k=1)
    for i in range(g):
        if valid[i].sum() < 2:
            continue
        gram = unit[i] @ unit[i].T
        pair_valid = valid[i][iu[0]] & valid[i][iu[1]]
        if pair_valid.any():
            sims.append(float(gram[iu][pair_valid].mean()))
    return float(np.mean(sims)) if sims else float("nan")


def _summarize_arm(food: np.ndarray, alive: np.ndarray, f1: np.ndarray, f2: np.ndarray, full_food, spawned: float):
    """food has shape (G, S). Primary metrics: food eaten, food_share, and paired delta food vs full."""
    per_seed = food.mean(axis=0)
    full_per_seed = full_food.mean(axis=0)
    share_per_seed = per_seed / spawned if spawned > 0 else per_seed * 0.0
    diff = paired(per_seed, full_per_seed)
    return {
        "food": summarize(per_seed),
        "food_share": summarize(share_per_seed),
        "delta_food_vs_full": diff,
        "food_per_genome": [round(float(x), 2) for x in food.mean(axis=1)],
        "steps_alive": float(alive.mean()),
        "food_first_half": float(f1.mean()),
        "food_second_half": float(f2.mean()),
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()
    data = snapshot.load_genomes(args.genomes)
    cfg = data["config"]
    benchmark = args.benchmark or data["meta"].get("benchmark") or "food-v1"
    if benchmark not in BENCHMARKS:
        raise ValueError(f"unknown benchmark {benchmark!r}")
    snap_steps = tuple(int(s) for s in args.snap_steps.split(",") if s.strip())
    if any(not 1 <= s <= args.steps for s in snap_steps):
        raise ValueError(f"--snap-steps must be within 1..{args.steps}")

    all_params = data["genome_params"]["params"]["hebbian"]
    k = min(args.top, jax.tree.leaves(all_params)[0].shape[0])
    top = jax.tree.map(lambda x: np.asarray(x)[:k], all_params)
    seed_start = VAL_SEED_START if args.val_seeds else 0
    seeds = list(range(seed_start, seed_start + args.seeds))

    # Reference brains on the exact same seeds
    ref_arena = Arena(cfg, ("hebbian",), steps=args.steps, benchmark=benchmark)
    spawned = food_spawned(ref_arena.config, args.steps)
    tpl = ref_arena.template(jax.random.PRNGKey(0))
    ref_names = ("random", "greedy", "forager")
    ref_food = ref_arena.run(
        [ref_arena.genome(n, tpl) for n in ref_names], seeds, batch=min(64, len(ref_names) * len(seeds))
    ).food.reshape(len(ref_names), len(seeds))
    refs = {n: float(ref_food[i].mean()) for i, n in enumerate(ref_names)}
    print(f"{args.genomes} ({benchmark}, top {k}, {len(seeds)} seeds from {seed_start}, steps {args.steps})")
    print(
        f"food_spawned={spawned:.0f} | random={refs['random']:.1f}, greedy={refs['greedy']:.1f}, "
        f"forager={refs['forager']:.1f} ({100.0 * refs['forager'] / spawned:.1f}%) | devices={jax.devices()}\n"
    )

    # 1. Record full trajectories + snapshots
    rec_arena = _make_controlled_arena(cfg, benchmark, args.steps, mode="record")
    recorder = _make_recorder_fn(rec_arena, snap_steps)
    g, s, p_flat, keys = _flat_grid(top, seeds)
    rec = jax.device_get(recorder(p_flat, keys))
    full_food = np.asarray(rec[0], dtype=np.float64).reshape(g, s)
    full_alive = np.asarray(rec[1], dtype=np.float64).reshape(g, s)
    full_f1 = np.asarray(rec[2], dtype=np.float64).reshape(g, s)
    full_f2 = np.asarray(rec[3], dtype=np.float64).reshape(g, s)
    m_seq = np.asarray(rec[4], dtype=np.float32).reshape(g, s, args.steps)
    w1_snaps = np.asarray(rec[5], dtype=np.float32).reshape(g, s, len(snap_steps), *top["w1_0"].shape[1:])
    w2_snaps = np.asarray(rec[6], dtype=np.float32).reshape(g, s, len(snap_steps), *top["w2_0"].shape[1:])
    wr_snaps = np.asarray(rec[7], dtype=np.float32).reshape(g, s, len(snap_steps), top["w1_0"].shape[1], -1)

    # Sanity-check our controlled evaluator matches unmodified Arena
    std_eval = _make_eval_fn(rec_arena, inject_wr=False, yoked=False)
    dummy_wr = jnp.zeros((g * s, *wr_snaps.shape[-2:]), dtype=jnp.float32)
    dummy_m = jnp.zeros((g * s, args.steps), dtype=jnp.float32)

    def eval_params(p):
        _, _, pf, ks = _flat_grid(p, seeds)
        res = jax.device_get(std_eval(pf, ks, dummy_wr, dummy_m))
        return tuple(np.asarray(r, dtype=np.float64).reshape(g, s) for r in res)

    check_food, *_ = eval_params(top)
    np.testing.assert_allclose(check_food, full_food, rtol=1e-5, atol=1e-5)

    results: dict[str, dict] = {}
    results["full"] = _summarize_arm(full_food, full_alive, full_f1, full_f2, full_food, spawned)

    # 2. Parameter ablations
    param_arms = {
        "learning_off": learning_off(top),
        "learning_off_no_retain": _no_retain(learning_off(top)),
        "no_retain_only": _no_retain(top),
        "only_l1": _freeze_layers(top, ("l2", "lr")),
        "only_l2": _freeze_layers(top, ("l1", "lr")),
        "only_lr": _freeze_layers(top, ("l1", "l2")),
        "no_lr": _freeze_layers(top, ("lr",)),
        "decay_only_M0": _freeze_layers(top, ("l1", "l2", "lr"), keep_decay=True),
        "oja_off": _no_oja(top),
        "noise_off": _no_noise(top),
        "learning_off_noise_off": _no_noise(learning_off(top)),
    }
    for name, p in param_arms.items():
        results[name] = _summarize_arm(*eval_params(p), full_food, spawned)

    # 3. Freeze same-seed and cross-seed weight transplant controls
    inj_eval = _make_eval_fn(rec_arena, inject_wr=True, yoked=False)
    off_flat = jax.tree.map(lambda x: jnp.asarray(x)[jnp.asarray(np.repeat(np.arange(g), s))], learning_off(top))
    donor_shift = (np.arange(s) + 1) % s  # seed B gets weights captured from seed (B + 1) % S

    for ti, step in enumerate(snap_steps):
        w1_t, w2_t, wr_t = w1_snaps[:, :, ti], w2_snaps[:, :, ti], wr_snaps[:, :, ti]
        # (a) Same-seed frozen (all weights)
        p_same = {**off_flat, "w1_0": jnp.asarray(w1_t.reshape(g * s, *w1_t.shape[2:]))}
        p_same["w2_0"] = jnp.asarray(w2_t.reshape(g * s, *w2_t.shape[2:]))
        wr_same = jnp.asarray(wr_t.reshape(g * s, *wr_t.shape[2:]))
        res = jax.device_get(inj_eval(p_same, keys, wr_same, dummy_m))
        results[f"freeze_all_same_t{step}"] = _summarize_arm(
            *(np.asarray(r, dtype=np.float64).reshape(g, s) for r in res), full_food, spawned
        )
        # (b) Same-seed frozen (wr only; w1_0, w2_0 unchanged)
        res = jax.device_get(inj_eval(off_flat, keys, wr_same, dummy_m))
        results[f"freeze_wr_same_t{step}"] = _summarize_arm(
            *(np.asarray(r, dtype=np.float64).reshape(g, s) for r in res), full_food, spawned
        )
        # (c) Cross-seed transplant (all weights from donor seed)
        w1_d, w2_d, wr_d = w1_t[:, donor_shift], w2_t[:, donor_shift], wr_t[:, donor_shift]
        p_donor = {**off_flat, "w1_0": jnp.asarray(w1_d.reshape(g * s, *w1_d.shape[2:]))}
        p_donor["w2_0"] = jnp.asarray(w2_d.reshape(g * s, *w2_d.shape[2:]))
        wr_donor = jnp.asarray(wr_d.reshape(g * s, *wr_d.shape[2:]))
        res = jax.device_get(inj_eval(p_donor, keys, wr_donor, dummy_m))
        results[f"transplant_all_cross_t{step}"] = _summarize_arm(
            *(np.asarray(r, dtype=np.float64).reshape(g, s) for r in res), full_food, spawned
        )
        # (d) Cross-seed transplant (wr only from donor seed)
        res = jax.device_get(inj_eval(off_flat, keys, wr_donor, dummy_m))
        results[f"transplant_wr_cross_t{step}"] = _summarize_arm(
            *(np.asarray(r, dtype=np.float64).reshape(g, s) for r in res), full_food, spawned
        )

    # 4. Modulator controls: yoked-M (cross-seed), negated-M, const_neg, const_pos
    yoked_arena = _make_controlled_arena(cfg, benchmark, args.steps, mode="yoked")
    yoked_eval = _make_eval_fn(yoked_arena, inject_wr=False, yoked=True)
    m_donor = jnp.asarray(m_seq[:, donor_shift].reshape(g * s, args.steps))
    res = jax.device_get(yoked_eval(p_flat, keys, dummy_wr, m_donor))
    results["yoked_M_cross"] = _summarize_arm(
        *(np.asarray(r, dtype=np.float64).reshape(g, s) for r in res), full_food, spawned
    )
    # Sanity check: yoked with SAME seed's M(t) must match full!
    res_self = jax.device_get(yoked_eval(p_flat, keys, dummy_wr, jnp.asarray(m_seq.reshape(g * s, args.steps))))
    np.testing.assert_allclose(np.asarray(res_self[0]).reshape(g, s), full_food, rtol=1e-5, atol=1e-5)

    for mode in ("negated", "const_neg", "const_pos"):
        m_arena = _make_controlled_arena(cfg, benchmark, args.steps, mode=mode)
        m_eval = _make_eval_fn(m_arena, inject_wr=False, yoked=False)
        res = jax.device_get(m_eval(p_flat, keys, dummy_wr, dummy_m))
        results[f"M_{mode}"] = _summarize_arm(
            *(np.asarray(r, dtype=np.float64).reshape(g, s) for r in res), full_food, spawned
        )

    # 5. Weight-change diagnostics across seeds
    w1_0 = np.clip(top["w1_0"], -W_MAX, W_MAX)[:, None]
    w2_0 = np.clip(top["w2_0"], -W_MAX, W_MAX)[:, None]
    weight_stats = {}
    for ti, step in enumerate(snap_steps):
        dw1 = w1_snaps[:, :, ti] - w1_0
        dw2 = w2_snaps[:, :, ti] - w2_0
        dwr = wr_snaps[:, :, ti]  # wr starts at 0
        weight_stats[f"t{step}"] = {
            "w1_rms_delta": float(np.sqrt(np.mean(dw1**2))),
            "w2_rms_delta": float(np.sqrt(np.mean(dw2**2))),
            "wr_rms": float(np.sqrt(np.mean(dwr**2))),
            "w1_sat_frac": float(np.mean(np.abs(w1_snaps[:, :, ti]) >= W_MAX - 1e-3)),
            "w2_sat_frac": float(np.mean(np.abs(w2_snaps[:, :, ti]) >= W_MAX - 1e-3)),
            "wr_sat_frac": float(np.mean(np.abs(wr_snaps[:, :, ti]) >= W_MAX - 1e-3)),
            "dw1_cross_seed_cos": _cos_sim_across_seeds(dw1),
            "dw2_cross_seed_cos": _cos_sim_across_seeds(dw2),
            "wr_cross_seed_cos": _cos_sim_across_seeds(dwr),
        }

    # Print summary table
    print(f"{'arm':<30} {'food':>7} {'share':>7} {'delta food (95% CI)':>24} {'alive':>6} {'1st -> 2nd':>15}")
    print("-" * 95)
    for name, r in results.items():
        d = r["delta_food_vs_full"]
        half = d["ci95"][1] - d["mean"]
        print(
            f"{name:<30} {r['food']['mean']:>7.1f} {100.0 * r['food_share']['mean']:>6.2f}% "
            f"{d['mean']:>+8.1f} +/- {half:<7.1f} {r['steps_alive']:>6.0f} "
            f"{r['food_first_half']:>6.1f} -> {r['food_second_half']:<6.1f}"
        )

    print("\nWeight diagnostics (cross_seed_cos near 1.0 = seed-independent self-assembly; near 0 = seed-specific):")
    print(f"{'step':<6} {'dw1_rms':>8} {'dw2_rms':>8} {'wr_rms':>8} {'sat(1/2/r)':>18} {'cos(dw1/dw2/wr)':>22}")
    for key, ws in weight_stats.items():
        sat = f"{ws['w1_sat_frac']:.2f}/{ws['w2_sat_frac']:.2f}/{ws['wr_sat_frac']:.2f}"
        cos = f"{ws['dw1_cross_seed_cos']:+.2f}/{ws['dw2_cross_seed_cos']:+.2f}/{ws['wr_cross_seed_cos']:+.2f}"
        print(
            f"{key:<6} {ws['w1_rms_delta']:>8.3f} {ws['w2_rms_delta']:>8.3f} {ws['wr_rms']:>8.3f} {sat:>18} {cos:>22}"
        )

    elapsed = time.perf_counter() - t0
    print(f"\ndone in {elapsed:.1f} s")

    if args.out:
        out_path = pathlib.Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "genomes": args.genomes,
            "benchmark": benchmark,
            "top": k,
            "seeds": seeds,
            "steps": args.steps,
            "food_spawned": spawned,
            "references": refs,
            "arms": results,
            "weight_stats": weight_stats,
            "elapsed_sec": round(elapsed, 1),
        }
        out_path.write_text(json.dumps(payload, indent=1))
        print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
