"""G4 intelligence profile: score checkpoint genomes on the fixed 6-arena held-out battery, with knockouts.

Battery (held-out seeds 0..31 by default): water-64-v2, cue-rand-64, reversal-cue-v1, reversal-flip-v1,
memory-v1, cache-v1. For the top genomes of a checkpoint file it reports the median normalized food share per
arena (median over genomes x seeds, never mean-only) and causal knockout arms: learning_off, freeze_at_shift,
state_reset (growing state, last_pre, and hormones zeroed at step 20), retina_off,
hormones_off, td_off, and msg_shuffled
(messages permuted among agents each step with a seeded rng). Knockouts a brain does not have are reported as
unsupported, never faked; td_off is unsupported on every current brain because no TD value module exists yet
(G5 builds GROW_TD_VALUE later). Trace-audit stats per arm aggregate pickups (energy picked up into carry
slots), poison fraction (poison bite energy over all bite energy of slot 0), deaths, and active size (mean
living agents per step, plus mean active connections for growing genomes).

Usage: python -m experiments.eval_intelligence_profile ... is not a package path; run it by file path:
  python experiments/eval_intelligence_profile.py CKPT.npz [--top 8] [--seeds 0..31] [--out profile.json]
Defaults are the full profile. A fast CPU smoke run: --seeds 0..3 --top 1 --steps 60 --arenas memory-v1,cache-v1
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks import snapshot
from evolutionary_neural_networks.bench.arena import BENCHMARKS, SEED_OFFSET, Arena, food_spawned

BATTERY = ("water-64-v2", "cue-rand-64", "reversal-cue-v1", "reversal-flip-v1", "memory-v1", "cache-v1")
KNOCKOUTS = ("learning_off", "freeze_at_shift", "state_reset", "retina_off", "hormones_off", "td_off", "msg_shuffled")
STATE_RESET_STEP = 20
MSG_RNG_FOLD = 7919  # fold into the arena seed key, so the world key itself stays identical to Arena.run
PLUS_CELLS = 5  # landmark patch: center plus 4 cardinals (world/food.py _patch_mask)
BLOCK_CELLS = 9  # memory-v1 target patch: full 3x3 block


def parse_seeds(text: str) -> list[int]:
    """Parses "0..31" (inclusive range), "0,2,5" (list), or "3" (one seed)."""
    text = text.strip()
    if ".." in text:
        lo, hi = text.split("..", 1)
        return list(range(int(lo), int(hi) + 1))
    return [int(part) for part in text.split(",") if part.strip()]


def check_battery(names) -> None:
    """Fails fast with near matches when a battery arena is missing from BENCHMARKS."""
    missing = [n for n in names if n not in BENCHMARKS]
    if missing:
        lines = [f"unknown benchmark(s): {missing}"]
        for name in missing:
            near = difflib.get_close_matches(name, sorted(BENCHMARKS), n=3)
            lines.append(f"  {name!r} near matches: {near if near else 'none'}")
        lines.append(f"known benchmarks: {sorted(BENCHMARKS)}")
        raise SystemExit("\n".join(lines))


def profile_denominator(config: dict, steps: int) -> float:
    """Food budget a perfect agent could eat, for the normalized share of one arena at `steps` steps."""
    if config.get("MEMORY_CUE"):
        # food_spawned counts edible food only: landmark (5 * 8) + target (9 * 64) = 616 by default.
        # The poison distractor landmark (40) is excluded.
        return food_spawned(config, steps)
    if config.get("SEASONS"):
        length = int(config.get("SEASON_LENGTH", 100))
        plenty_steps = sum(1 for t in range(steps) if (t // length) % 2 == 0)
        items = float(config["FOOD_INITIAL_CELLS"]) + plenty_steps * float(config["FOOD_SPAWN_PER_STEP"])
        edible = 0.5 * items if config.get("FOOD_CUES") else items
        return edible * float(config["FOOD_AMOUNT"])
    return food_spawned(config, steps)


def knockout_transform(brain: str, knockout: str):
    """The params transform of a knockout for `brain`, or None when the brain has no such module."""
    if knockout == "td_off":
        return None  # no TD value module exists on any brain yet (G5 is not built)
    if brain == "growing":
        from evolutionary_neural_networks.brains.growing import hormones_off, learning_off, retina_off

        return {"learning_off": learning_off, "retina_off": retina_off, "hormones_off": hormones_off}.get(knockout)
    if brain == "hebbian" and knockout == "learning_off":
        from evolutionary_neural_networks.brains.hebbian import learning_off

        return learning_off
    return None


def knockout_reason(brain: str, knockout: str) -> str:
    if knockout == "td_off":
        return "unsupported: no TD value module exists on this brain (G5 GROW_TD_VALUE is not built)"
    return f"unsupported: {brain} has no {knockout} module to switch off"


def run_arm(
    arena: Arena,
    live: list[dict],
    seeds: list[int],
    *,
    frozen=None,
    freeze_at=None,
    state_reset: bool = False,
    msg_shuffled: bool = False,
    batch: int = 64,
) -> dict:
    """Runs `live` genomes (one per row) on `seeds` through the fast step, with optional per-step knockouts.

    Returns per-(genome, seed) totals: food, steps alive of slot 0, pickups (carry energy gained), edible and
    poison bite energy of slot 0, deaths over the active slots, and the mean living count per step.
    """
    if arena._step_fast is None:
        raise RuntimeError(f"{arena.benchmark}: no fast arena step (NO_BIRTHS food arena required)")
    k = arena.num_alive
    steps = arena.steps
    cell = float(arena.config["CELL_SIZE"])
    size = int(arena.config["MAP_SIZE"])
    eat_rate = float(arena.config["EAT_RATE"])
    has_cues = bool(arena.config.get("FOOD_CUES", False))

    def one(g_live, g_frz, key):
        ws = arena.world.initialize(key)
        a = ws.agent_states
        n = a.alive.shape[0]
        alive0 = jnp.arange(n) < k
        ws = ws.replace(
            agent_states=a.replace(
                alive=alive0, energy=jnp.where(alive0, arena.config["INITIAL_ENERGY"], 0.0), genome_params=None
            ),
            t=jnp.int32(ws.t),
        )
        live_b = jax.tree.map(lambda x: jnp.broadcast_to(x, (k, *jnp.shape(x))), g_live)
        frz_b = jax.tree.map(lambda x: jnp.broadcast_to(x, (k, *jnp.shape(x))), g_frz) if frozen is not None else live_b
        slot_rows = jnp.arange(n) < k

        def zero_hidden(hidden):
            def zero_leaf(x):
                if jnp.ndim(x) == 0 or jnp.shape(x)[0] != n:
                    return x
                m = slot_rows.reshape((n,) + (1,) * (jnp.ndim(x) - 1))
                return jnp.where(m, jnp.zeros_like(x), x)

            return jax.tree.map(zero_leaf, hidden)

        def body(carry, step_i):
            ws, rng_msg = carry
            if state_reset and ws.agent_states.hidden_state_params is not None:
                # 079-3: zero only the growing activity (state, last_pre) and hormones, never the whole
                # brain (started, masks, weights, wiring, and rng stay, so this is not a rebirth).
                hit = step_i == STATE_RESET_STEP
                hidden = ws.agent_states.hidden_state_params
                if isinstance(hidden, dict) and "growing" in hidden:
                    grow = dict(hidden["growing"])
                    for key in ("state", "last_pre", "hormones"):
                        if key in grow:
                            grow[key] = jnp.where(hit, zero_hidden(grow[key]), grow[key])
                    hidden = {**hidden, "growing": grow}
                    ws = ws.replace(agent_states=ws.agent_states.replace(hidden_state_params=hidden))
            if msg_shuffled and k > 1:
                rng_msg, rng_perm = jax.random.split(rng_msg)
                perm = jnp.argsort(jax.random.uniform(rng_perm, (k,)))
                ag = ws.agent_states
                ws = ws.replace(
                    agent_states=ag.replace(
                        self_message=ag.self_message.at[:k].set(ag.self_message[:k][perm]),
                        other_message=ag.other_message.at[:k].set(ag.other_message[:k][perm]),
                    )
                )
            if freeze_at is not None:
                use_frz = step_i >= freeze_at
                ag_b = jax.tree.map(lambda f, lv: jnp.where(use_frz, f, lv), frz_b, live_b)
            else:
                ag_b = live_b
            st = ws.agent_states
            carried_before = jnp.maximum(st.id[:k, -2], 0.0) if k and st.id.shape[-1] >= 2 else jnp.zeros((k,))
            alive_before = st.alive[:k]
            if has_cues:
                s0 = jax.tree.map(lambda x: x[0], st)
                g0 = jax.tree.map(lambda x: x[0], ag_b)
                obs, _ = arena.world.agent.collect_obs(s0, jnp.int32(0), ws)
                act, _ = arena.world.agent.network.apply(g0, s0.hidden_state_params, obs)
                gx = (s0.pos_x // cell).astype(jnp.int32) % size
                gy = (s0.pos_y // cell).astype(jnp.int32) % size
                raw = jnp.where(s0.alive, eat_rate * ws.terrain.energy_amt[gx, gy] * act.eat, 0.0)
                # Arena-relative bite gate (5% of one full food item bite), not a fixed energy threshold:
                # cue-rand-64 cells hold far less per cell than food-v1 cells.
                bite_gate = 0.05 * eat_rate * float(arena.config.get("FOOD_AMOUNT", 32.0))
                eg = ws.terrain.energy_gain[gx, gy]
                cc = jnp.where(eg >= 1.5, -1.0, jnp.where(eg >= 0.5, 1.0, 0.0))
                is_p = (cc * ws.base_terrain.bits[2, 0]) < 0.0
                edible = jnp.where((~is_p) & (raw > bite_gate), raw, 0.0)
                poison = jnp.where(is_p & (raw > bite_gate), raw, 0.0)
            else:
                edible = jnp.asarray(0.0, jnp.float32)
                poison = jnp.asarray(0.0, jnp.float32)
            ws, eat_k = arena._step_fast(ws, ag_b)
            s1 = ws.agent_states
            carried_after = jnp.maximum(s1.id[:k, -2], 0.0) if k and s1.id.shape[-1] >= 2 else jnp.zeros((k,))
            pickup = jnp.sum(jnp.maximum(carried_after - carried_before, 0.0))
            deaths = jnp.sum(alive_before & (~s1.alive[:k]))
            return (ws, rng_msg), (
                eat_k.sum(),
                eat_k[0],
                s1.alive[:k].astype(jnp.float32).sum(),
                pickup,
                edible,
                poison,
                deaths,
            )

        _, (food, food0, alive_n, pickup, edible, poison, deaths) = jax.lax.scan(
            body, (ws, jax.random.fold_in(key, MSG_RNG_FOLD)), jnp.arange(steps)
        )
        return food.sum(), food0.sum(), alive_n.sum(), pickup.sum(), edible.sum(), poison.sum(), deaths.sum()

    fn = jax.jit(jax.vmap(one))
    jobs = [(g, s) for g in range(len(live)) for s in seeds]
    outs = []
    for start in range(0, len(jobs), batch):
        part = jobs[start : start + batch]
        padded = part + [part[-1]] * (batch - len(part))
        gb = jax.tree.map(lambda *xs: jnp.stack(xs), *(live[g] for g, _ in padded))
        if frozen is not None:
            fb = jax.tree.map(lambda *xs: jnp.stack(xs), *(frozen[g] for g, _ in padded))
        else:
            fb = gb
        kb = jnp.stack([jax.random.PRNGKey(SEED_OFFSET + s) for _, s in padded])
        res = jax.device_get(fn(gb, fb, kb))
        outs.append([np.asarray(r)[: len(part)] for r in res])
    cols = [np.concatenate([o[i] for o in outs]).reshape(len(live), len(seeds)).astype(np.float64) for i in range(7)]
    return dict(zip(("food", "food0", "alive_steps_sum", "pickups", "edible0", "poison0", "deaths"), cols, strict=True))


def build_genomes(arena: Arena, brain: str, params_batch, rows: list[int]) -> list[dict]:
    """One arena genome per selected checkpoint row, over a fresh arena template."""
    tpl = arena.template(jax.random.PRNGKey(0))
    out = []
    for r in rows:
        row = jax.tree.map(lambda x, r=r: x[r], params_batch)
        out.append(arena._prepare(arena.genome(brain, tpl, {brain: row})))
    return out


def arm_summary(res: dict, denom: float, steps: int) -> dict:
    """Median-first arm summary: median share is the headline, the mean is kept beside it."""
    food = res["food"].reshape(-1)
    shares = food / denom if denom > 0 else food * 0.0
    edible = float(res["edible0"].sum())
    poison = float(res["poison0"].sum())
    return {
        "status": "ok",
        "median_share": float(np.median(shares)),
        "mean_share": float(shares.mean()),
        "median_food": float(np.median(food)),
        "mean_food": float(food.mean()),
        "trace": {
            "pickups": float(res["pickups"].mean()),
            "poison_frac": poison / max(edible + poison, 1e-6) if (edible + poison) > 0 else 0.0,
            "deaths": float(res["deaths"].mean()),
            "active_size": float((res["alive_steps_sum"] / max(steps, 1)).mean()),
        },
    }


def score_checkpoint(path: str, args) -> dict:
    data = snapshot.load_genomes(path)
    cfg = data["config"]
    brain_types = list(data.get("brain_types") or [])
    all_params = data["genome_params"]["params"]
    if args.brain:
        brain = args.brain
    elif len(brain_types) == 1:
        brain = brain_types[0]
    elif "growing" in all_params:
        brain = "growing"
    else:
        raise SystemExit(f"{path}: cannot tell which brain to score; types={brain_types}, pass --brain")
    if brain not in all_params:
        raise SystemExit(f"{path}: no {brain!r} params in checkpoint; available: {sorted(all_params)}")
    params_batch = all_params[brain]
    n_rows = len(data.get("agents") or []) or int(jnp.shape(next(iter(params_batch.values())))[0])
    agents = data.get("agents") or []
    if agents and all(isinstance(a, dict) and "food" in a for a in agents):
        order = sorted(range(n_rows), key=lambda i: -float(agents[i]["food"]))
        row_source = "agents food, descending"
    else:
        order = list(range(n_rows))
        row_source = "checkpoint row order"
    rows = order[: args.top]
    seeds = parse_seeds(args.seeds)
    requested = [k.strip() for k in args.knockouts.split(",") if k.strip()]
    unknown = [k for k in requested if k not in KNOCKOUTS]
    if unknown:
        raise SystemExit(f"unknown knockout(s) {unknown}; known: {list(KNOCKOUTS)}")
    out = {
        "checkpoint": path,
        "brain": brain,
        "rows": rows,
        "row_source": row_source,
        "seeds": seeds,
        "top": args.top,
        "arenas": {},
    }
    for name in args.arenas:
        entry: dict = {"status": "ok", "arms": {}}
        out["arenas"][name] = entry
        try:
            arena = Arena(cfg, (brain,), steps=args.steps, benchmark=name)
        except Exception as e:  # noqa: BLE001 - one bad arena must not kill the whole profile
            entry.update(status="error", reason=f"{type(e).__name__}: {e}")
            continue
        entry["steps"] = arena.steps
        entry["num_alive"] = arena.num_alive
        denom = profile_denominator(arena.config, arena.steps)
        entry["denominator"] = denom
        if arena._step_fast is None:
            entry.update(status="unsupported", reason="no fast arena step (NO_BIRTHS food arena required)")
            continue
        try:
            live = build_genomes(arena, brain, params_batch, rows)
            entry["arms"]["live"] = arm_summary(run_arm(arena, live, seeds, batch=args.batch), denom, arena.steps)
        except Exception as e:  # noqa: BLE001 - shape-incompatible checkpoints report per arena
            entry.update(status="incompatible", reason=f"{type(e).__name__}: {e}")
            continue
        if brain == "growing":
            try:
                from evolutionary_neural_networks.brains.growing import network_size

                conns, _ = network_size(jax.tree.map(lambda x: x[rows], params_batch))
                entry["mean_active_connections"] = float(np.mean(np.asarray(conns)))
            except Exception:  # noqa: BLE001 - audit extra only
                pass
        has_shift = (
            float(arena.config.get("FOOD_CUE_FLIP_EVERY", 0.0)) > 0.0
            or float(arena.config.get("MOTOR_FLIP_EVERY", 0.0)) > 0.0
        )
        for ko in requested:
            if ko == "freeze_at_shift" and not has_shift:
                entry["arms"][ko] = {
                    "status": "unsupported",
                    "reason": "unsupported: arena has no mid-episode shift to freeze at",
                }
            elif ko == "state_reset" and brain != "growing":
                entry["arms"][ko] = {
                    "status": "unsupported",
                    "reason": f"unsupported: state_reset only applies to growing activity, not {brain}",
                }
            elif ko == "msg_shuffled" and arena.num_alive == 1:
                entry["arms"][ko] = {"status": "unsupported", "reason": "unsupported: solo arena"}
            elif ko == "freeze_at_shift":
                fn = knockout_transform(brain, "learning_off")
                if fn is None:
                    entry["arms"][ko] = {"status": "unsupported", "reason": knockout_reason(brain, "learning_off")}
                    continue
                frozen = build_genomes(arena, brain, fn(params_batch), rows)
                entry["arms"][ko] = arm_summary(
                    run_arm(arena, live, seeds, frozen=frozen, freeze_at=arena.steps // 2, batch=args.batch),
                    denom,
                    arena.steps,
                )
            elif ko == "state_reset":
                entry["arms"][ko] = arm_summary(
                    run_arm(arena, live, seeds, state_reset=True, batch=args.batch), denom, arena.steps
                )
            elif ko == "msg_shuffled":
                entry["arms"][ko] = arm_summary(
                    run_arm(arena, live, seeds, msg_shuffled=True, batch=args.batch), denom, arena.steps
                )
            else:
                fn = knockout_transform(brain, ko)
                if fn is None:
                    entry["arms"][ko] = {"status": "unsupported", "reason": knockout_reason(brain, ko)}
                    continue
                ko_genomes = build_genomes(arena, brain, fn(params_batch), rows)
                entry["arms"][ko] = arm_summary(run_arm(arena, ko_genomes, seeds, batch=args.batch), denom, arena.steps)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoints", nargs="+", help="genome .npz checkpoint file(s) from snapshot.save_genomes")
    p.add_argument(
        "--brain", default=None, help="brain type to score (default: the checkpoint's only type, else growing)"
    )
    p.add_argument("--top", type=int, default=8, help="genomes per checkpoint (default 8)")
    p.add_argument("--seeds", default="0..31", help='held-out seeds: "0..31", "0,2,5", or one seed (default 0..31)')
    p.add_argument("--steps", type=int, default=None, help="episode steps (default: the benchmark's own steps)")
    p.add_argument("--arenas", default=",".join(BATTERY), help="comma list of benchmarks (default the 6-arena battery)")
    p.add_argument("--knockouts", default=",".join(KNOCKOUTS), help="comma list of knockout arms beside live")
    p.add_argument("--batch", type=int, default=64, help="parallel episodes per compiled batch")
    p.add_argument("--out", default=None, help="write the full JSON profile here (default: table only)")
    args = p.parse_args(argv)
    args.arenas = [a.strip() for a in args.arenas.split(",") if a.strip()]
    check_battery(args.arenas)
    results = []
    for path in args.checkpoints:
        res = score_checkpoint(path, args)
        results.append(res)
        print(f"{path} brain={res['brain']} rows={res['rows']} ({res['row_source']}) seeds={res['seeds']}")
        for name, entry in res["arenas"].items():
            if entry["status"] != "ok":
                print(f"  {name:<18} {entry['status']}: {entry.get('reason', '')}")
                continue
            for arm, summary in entry["arms"].items():
                if summary["status"] != "ok":
                    print(f"  {name:<18} {arm:<16} {summary['status']}: {summary.get('reason', '')}")
                else:
                    tr = summary["trace"]
                    print(
                        f"  {name:<18} {arm:<16} median share {summary['median_share']:.3f} "
                        f"mean {summary['mean_share']:.3f} food {summary['median_food']:.1f} "
                        f"pickups {tr['pickups']:.1f} poison {tr['poison_frac']:.2f} "
                        f"deaths {tr['deaths']:.2f} active {tr['active_size']:.2f}"
                    )
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"checkpoints": results}, f, indent=2)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
