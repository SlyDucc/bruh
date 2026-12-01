"""Real-arena diagnostics for why HebbianBrain fails on cue-v1/cue-mild-v1/cue-rand-v1 (ADR 0003, mail 018).

    XLA_PYTHON_CLIENT_MEM_FRACTION=0.2 .venv/bin/python experiments/diagnose_arena_cue.py --mode valence
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 .venv/bin/python experiments/diagnose_arena_cue.py --mode compact-es

Modes:
- `trace`: steps a hand-wired 3-neuron HebbianBrain on cue-v1 seeds 0 and 1, showing how negative M(t) during
  normal walking erodes steering weights and cross-wires w2[eat, x_grad].
- `compact-es`: runs rank-normalized antithetic OpenAI-ES on real cue-v1 / cue-mild-v1 with a fixed 5-feature
  spatial encoder over the 9x9 view (`baseline_rec`, `dE_act_plastic`, `dE_act_static`) under arithmetic mean,
  `mean(log1p(food))`, or anti-static `min(pos, neg) + 0.5 * h2`.
- `valence`: proof-of-concept for the minimal proposed brain change — a 6-weight weight-shared plastic
  cell-valence receptor updated locally at the center cell and broadcast identically to all 81 view cells,
  evaluated directly in front of unmodified `runs/best-es-fresh-810/genomes.npz` on cue-v1, cue-mild-v1,
  cue-rand-v1, and cue-rand-64 (learning ON vs OFF).
"""

from __future__ import annotations

import argparse

import jax
import jax.numpy as jnp
import numpy as np
from agent_brains.brain import logits_to_actions  # JaxLife

from evolutionary_neural_networks import snapshot
from evolutionary_neural_networks.bench.arena import SEED_OFFSET, Arena, food_spawned
from evolutionary_neural_networks.brains.actions import action_logits_size
from evolutionary_neural_networks.brains.hebbian import (
    BASELINE_RATE,
    M_SCALE,
    OUTPUT_LOGITS,
    RETAIN_MAX,
    W_MAX,
    HebbianBrain,
    _eligibility,
    _oja_shrink,
    _rule,
    learning_off,
    n_inputs,
    upgrade_genome,
)
from evolutionary_neural_networks.brains.reference import cue_grid, food_grid, water_grid
from evolutionary_neural_networks.world.config import food_world_config

RBF_CENTERS = jnp.linspace(-1.0, 1.0, 6)


def _spatial_features(r: int) -> jnp.ndarray:
    side = 2 * r + 1
    w = np.zeros((5, side * side), dtype=np.float32)
    for row in range(side):
        for col in range(side):
            dx, dy = col - r, row - r
            d2 = dx * dx + dy * dy
            idx = row * side + col
            if d2 > 0:
                w[0, idx] = 2.5 * dx / d2
                w[1, idx] = 2.5 * dy / d2
                w[3, idx] = 1.0 * dx / (d2**0.5)
                w[4, idx] = 1.0 * dy / (d2**0.5)
    w[2, r * side + r] = 4.0
    return jnp.asarray(w)


def _colour_phi(c: jnp.ndarray, has_item: jnp.ndarray) -> jnp.ndarray:
    """Six Gaussian RBFs over cue colour in [-1, 1], masked to 0 on empty cells."""
    return jnp.where(has_item[..., None], jnp.exp(-(((c[..., None] - RBF_CENTERS) / 0.35) ** 2)), 0.0)


class ValenceWrappedHebbian(HebbianBrain):
    """Unmodified HebbianBrain with a 6-weight shared plastic cell-valence receptor on inputs(obs)."""

    def __init__(
        self, config: dict, hidden: int = 32, eta_val: float = 2.5, decay_val: float = 0.015, w0: float = 0.35
    ):
        super().__init__(config, hidden=hidden)
        self.eta_val = eta_val
        self.decay_val = decay_val
        self.w0 = w0

    def initialize_carry(self, rng, input_shape):
        c = super().initialize_carry(rng, input_shape)
        return {**c, "w_val": jnp.full((6,), self.w0, jnp.float32), "e_val": jnp.zeros((6,), jnp.float32)}

    def apply(self, genome, carry, obs):
        energy = jnp.exp(obs.self[0])
        d_energy = energy - carry["last_energy"]
        age = jnp.exp(obs.self[1])
        m_val = jnp.tanh((d_energy + 0.25 + age / 256.0 + 0.35) / 2.5) * carry["started"]
        on = jnp.isfinite(genome["l1"]["log_eta"]) | jnp.isfinite(genome["l2"]["log_eta"])
        eta = jnp.where(on, self.eta_val, 0.0)
        dec = jnp.where(on, self.decay_val, 0.0)
        w_val = jnp.clip((1.0 - dec) * carry["w_val"] + dec * self.w0 + eta * m_val * carry["e_val"], -2.0, 2.0)

        r = self.config["TERRAIN_VIEW_RANGE"]
        f = food_grid(obs, self.config) / self.food_max
        has_item = f > 0.01
        cg = cue_grid(obs, self.config) if self.config.get("FOOD_CUES") else jnp.ones_like(f)
        phi_grid = _colour_phi(cg, has_item)
        val_grid = jnp.where(has_item, jnp.maximum(jnp.tanh(phi_grid @ w_val), 0.0) * f, 0.0)

        orig_inputs = self.inputs

        def val_inputs(o):
            out = val_grid.reshape(-1)
            if self.config.get("WATER_BODIES", 0) > 0:
                out = out - water_grid(o, self.config).reshape(-1)
            return jnp.concatenate([out, o.self[:1] / 5.0, jnp.ones((1,))])

        self.inputs = val_inputs
        base_carry = {k: v for k, v in carry.items() if k not in ("w_val", "e_val")}
        action, new_base = super().apply(genome, base_carry, obs)
        self.inputs = orig_inputs

        ate = jnp.asarray(action.eat) > 0.5
        e_val = jnp.where(ate, phi_grid[r, r], jnp.zeros((6,), jnp.float32))
        return action, {**new_base, "w_val": w_val, "e_val": e_val}


class CompactFeatureBrain(HebbianBrain):
    """12-hidden HebbianBrain reading 5 fixed spatial features (+ optional dE and last_eat) on real cue arenas."""

    def __init__(self, config: dict, mode: str = "baseline_rec"):
        super().__init__(config, hidden=12)
        self.mode = mode
        self.n_in = 9 if "dE_act" in mode else 7
        self.fw = _spatial_features(config["TERRAIN_VIEW_RANGE"])

    def initialize_carry(self, rng, input_shape):
        c = super().initialize_carry(rng, input_shape)
        return {**c, "last_eat": jnp.asarray(0.0, jnp.float32)}

    def init(self, rng, carry, obs):
        g = super().init(rng, carry, obs)
        g["wr_0"] = jnp.zeros((self.hidden, self.hidden), jnp.float32)
        return g

    def apply(self, genome, carry, obs):
        abcde1, eta1, trace1, decay1, noise1 = _rule(genome["l1"])
        abcde2, eta2, trace2, decay2, noise2 = _rule(genome["l2"])
        abcder, etar, tracer, decayr, _ = _rule(genome["lr"])
        if self.mode == "dE_act_static":
            eta1 = eta2 = etar = jnp.asarray(0.0, jnp.float32)
            decay1 = decay2 = decayr = jnp.asarray(0.0, jnp.float32)
        retain = jnp.clip(genome["retain"], 0.0, RETAIN_MAX)
        energy = jnp.exp(obs.self[0])
        d_energy = energy - carry["last_energy"]
        m = jnp.tanh((d_energy - carry["baseline"]) / M_SCALE) * carry["started"]
        baseline = carry["baseline"] + BASELINE_RATE * (d_energy - carry["baseline"]) * carry["started"]
        w1_prev = jnp.where(carry["started"] > 0, carry["w1"], jnp.clip(genome["w1_0"], -W_MAX, W_MAX))
        w2_prev = jnp.where(carry["started"] > 0, carry["w2"], jnp.clip(genome["w2_0"], -W_MAX, W_MAX))
        wr_prev = jnp.where(carry["started"] > 0, carry["wr"], jnp.clip(genome["wr_0"], -W_MAX, W_MAX))
        w1 = jnp.clip((1.0 - decay1) * w1_prev + eta1 * m * carry["e1"], -W_MAX, W_MAX)
        w2 = jnp.clip((1.0 - decay2) * w2_prev + eta2 * m * carry["e2"], -W_MAX, W_MAX)
        wr = jnp.clip((1.0 - decayr) * wr_prev + etar * m * carry["er"], -W_MAX, W_MAX)

        fgrid = (food_grid(obs, self.config).reshape(-1) / self.food_max) * cue_grid(obs, self.config).reshape(-1)
        feats = self.fw @ fgrid
        if "dE_act" in self.mode:
            extra = jnp.array([jnp.tanh(d_energy / M_SCALE) * carry["started"], carry["last_eat"], 1.0])
        else:
            extra = jnp.ones((1,))
        x = jnp.concatenate([feats, obs.self[:1] / 5.0, extra])
        rng, k1, k2 = jax.random.split(carry["rng"], 3)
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
            "wr": wr,
            "e1": e1,
            "e2": e2,
            "er": er,
            "h": h,
            "last_energy": energy,
            "baseline": baseline,
            "started": jnp.ones(()),
            "rng": rng,
            "last_eat": (y[2] > 0.0).astype(jnp.float32),
        }
        return logits_to_actions(logits, self.config), new_carry


def run_valence_poc(genomes_path: str) -> None:
    data = snapshot.load_genomes(genomes_path)
    seeds = list(range(32))
    print(f"=== {genomes_path} (top 8) + 6-weight shared plastic valence receptor ===")
    for b in ("cue-v1", "cue-mild-v1", "cue-rand-v1", "cue-rand-64"):
        arena = Arena(data["config"], ("hebbian",), steps=400, benchmark=b)
        arena.net.brains["hebbian"] = ValenceWrappedHebbian(arena.config)
        p = upgrade_genome(data["genome_params"]["params"]["hebbian"], n_in=n_inputs(arena.config))
        tpl = arena.template(jax.random.PRNGKey(0))
        gs_on = [arena.genome("hebbian", tpl, {"hebbian": jax.tree.map(lambda x, i=i: x[i], p)}) for i in range(8)]
        gs_off = [
            arena.genome("hebbian", tpl, {"hebbian": learning_off(jax.tree.map(lambda x, i=i: x[i], p))})
            for i in range(8)
        ]
        r_on = arena.run(gs_on, seeds, batch=256)
        r_off = arena.run(gs_off, seeds, batch=256)
        sp = food_spawned(arena.config, 400)
        print(
            f"  {b:12s}: ON={r_on.food.mean():6.1f} ({100.0 * r_on.food.mean() / sp:4.1f}%, "
            f"h1={r_on.food_first_half.mean():5.1f}, h2={r_on.food_second_half.mean():5.1f}, "
            f"alive={r_on.steps_alive.mean():5.1f})  "
            f"OFF={r_off.food.mean():5.1f} (h2={r_off.food_second_half.mean():4.1f})"
        )


def run_compact_es(benchmark: str, objective: str, steps_opt: int) -> None:
    cfg = food_world_config(num_agents=64, map_size=64)
    arena0 = Arena(cfg, ("hebbian",), steps=400, benchmark=benchmark)
    pos_pool, neg_pool = [], []
    for s in range(1000, 1400):
        pol = float(arena0.world.initialize(jax.random.PRNGKey(SEED_OFFSET + s)).base_terrain.bits[2, 0])
        (pos_pool if pol > 0 else neg_pool).append(SEED_OFFSET + s)
    pos_keys = jnp.stack([jax.random.PRNGKey(k) for k in pos_pool[:128]])
    neg_keys = jnp.stack([jax.random.PRNGKey(k) for k in neg_pool[:128]])
    seeds = list(range(32))
    pols = np.array(
        [
            int(np.sign(float(arena0.world.initialize(jax.random.PRNGKey(SEED_OFFSET + s)).base_terrain.bits[2, 0])))
            for s in seeds
        ]
    )

    for mode in ("baseline_rec", "dE_act_plastic", "dE_act_static"):
        arena = Arena(cfg, ("hebbian",), steps=400, benchmark=benchmark)
        arena.net.brains["hebbian"] = CompactFeatureBrain(arena.config, mode=mode)
        tpl = arena.template(jax.random.PRNGKey(0))
        btype = jnp.int32(arena.names.index("hebbian"))
        others = {k: v for k, v in tpl["params"].items() if k != "hebbian"}
        leaves0, treedef = jax.tree.flatten(tpl["params"]["hebbian"])
        shapes = [x.shape for x in leaves0]
        offsets = np.cumsum([0, *(int(np.prod(s)) for s in shapes)])
        dim = int(offsets[-1])
        theta = jnp.concatenate([x.reshape(-1) for x in leaves0])

        def unflatten(vec, offsets=offsets, shapes=shapes, treedef=treedef):
            return jax.tree.unflatten(
                treedef, [vec[offsets[i] : offsets[i + 1]].reshape(shapes[i]) for i in range(len(shapes))]
            )

        def eval_vec(vec, key, btype=btype, others=others, arena=arena, unflatten=unflatten):
            return arena._run_one({"type": btype, "params": {**others, "hebbian": unflatten(vec)}}, key)

        eval_batch = jax.jit(jax.vmap(eval_vec))
        m = jnp.zeros_like(theta)
        v = jnp.zeros_like(theta)
        half_pop, pop_size, n_half, n_seeds, sigma, lr = 64, 128, 8, 16, 0.15, 0.05
        pi = jnp.repeat(jnp.arange(pop_size), n_seeds)
        si = jnp.tile(jnp.arange(n_seeds), pop_size)
        rng = jax.random.PRNGKey(0)
        for t in range(1, steps_opt + 1):
            rng, r_eps, r_p, r_n = jax.random.split(rng, 4)
            eps = jax.random.normal(r_eps, (half_pop, dim))
            all_eps = jnp.concatenate([eps, -eps], axis=0)
            vecs = theta[None, :] + sigma * all_eps
            ip = jax.random.randint(r_p, (n_half,), 0, 128)
            ineg = jax.random.randint(r_n, (n_half,), 0, 128)
            s_keys = jnp.concatenate([pos_keys[ip], neg_keys[ineg]], axis=0)
            food, _, _, f2, _ = eval_batch(vecs[pi], s_keys[si])
            fm = food.reshape(pop_size, n_seeds)
            if objective == "mean":
                fit = fm.mean(axis=1)
            elif objective == "log1p":
                fit = jnp.log1p(fm).mean(axis=1)
            else:
                fit = jnp.minimum(fm[:, :n_half].mean(axis=1), fm[:, n_half:].mean(axis=1)) + 0.5 * f2.reshape(
                    pop_size, n_seeds
                ).mean(axis=1)
            ranks = jnp.argsort(jnp.argsort(fit)).astype(jnp.float32) / (pop_size - 1) - 0.5
            grad = -(ranks @ all_eps) / (pop_size * sigma)
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad * grad
            theta = theta - lr * (m / (1.0 - 0.9**t)) / (jnp.sqrt(v / (1.0 - 0.999**t)) + 1e-8)

        p_best = unflatten(theta)
        r_on = arena.run([arena.genome("hebbian", tpl, {"hebbian": p_best})], seeds, batch=64)
        r_off = arena.run([arena.genome("hebbian", tpl, {"hebbian": learning_off(p_best)})], seeds, batch=64)
        f_on, f_off = np.asarray(r_on.food), np.asarray(r_off.food)
        print(
            f"{mode:16s} [{benchmark}/{objective}]: ON={f_on.mean():6.1f} "
            f"(pos={f_on[pols > 0].mean():5.1f}, neg={f_on[pols < 0].mean():5.1f}, "
            f"h2={r_on.food_second_half.mean():5.1f}, alive={r_on.steps_alive.mean():5.1f})  "
            f"OFF={f_off.mean():6.1f}"
        )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=("valence", "compact-es"), default="valence")
    p.add_argument("--genomes", default="runs/best-es-fresh-810/genomes.npz")
    p.add_argument("--benchmark", default="cue-mild-v1")
    p.add_argument("--objective", choices=("mean", "log1p", "min_h2"), default="min_h2")
    p.add_argument("--steps", type=int, default=180)
    args = p.parse_args(argv)
    if args.mode == "valence":
        run_valence_poc(args.genomes)
    else:
        run_compact_es(args.benchmark, args.objective, args.steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
