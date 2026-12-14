"""Stage C1 communication evolution. Listener mode: plastic listener
with a fixed scout; coev: one clone genome for both roles. Selection on validation seeds.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.genome_io import load_genome, tile_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain, learning_off
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_mutator
from evolutionary_neural_networks.matter.agents.bodies import BodyConfig
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.scripted import RandomAgent
from evolutionary_neural_networks.matter.world import WorldConfig
from evolutionary_neural_networks.scenarios import stage_common as sc
from evolutionary_neural_networks.scenarios.run_manifest import capture_run_environment, complete_run_manifest
from evolutionary_neural_networks.scenarios.stage_runner import (
    CheckpointOutcome,
    add_common_stage_args,
    initial_population,
    resolve_out_dir,
    run_stage_loop,
    write_summary,
)
from evolutionary_neural_networks.scenarios.tasks import comm

ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = ROOT / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
MAX_WORLDS = 256


def _maybe_upgrade(genome: dict, loaded_cfg: dict, key):
    """Upgrade a loaded genome to scalar 20 / actions 14 when shapes differ."""
    old_n, old_out = int(loaded_cfg.get("BRAIN_SCALAR_INPUTS", 16)), int(loaded_cfg.get("BRAIN_N_OUTPUTS", 13))
    hidden, conns = int(loaded_cfg.get("GROW_HIDDEN_MAX", 64)), int(loaded_cfg.get("GROW_INIT_CONNS", 16))
    new_cfg = matter_brain_config(scalar_inputs=20, n_outputs=14, GROW_HIDDEN_MAX=hidden, GROW_INIT_CONNS=conns)
    if (old_n, old_out) == (20, 14):
        return genome, new_cfg
    from evolutionary_neural_networks.brains.genome_io import upgrade_genome_io  # noqa: PLC0415

    old_cfg = matter_brain_config(scalar_inputs=old_n, n_outputs=old_out, GROW_HIDDEN_MAX=hidden, GROW_INIT_CONNS=conns)
    return upgrade_genome_io(genome, old_cfg, new_cfg, key), new_cfg


class _Evaluator:
    """Comm rollouts over seed schedules with causal arm flag overrides."""

    def __init__(self, chem, grid: Config, steps: int, trials: int, physics_ticks: int):
        self._chem = comm.comm_chem(chem)
        self._grid, self._steps = grid, int(steps)
        self._trials, self._physics = int(trials), int(physics_ticks)
        self._rollouts: dict = {}

    def _cfg(self, allow_signal: bool = True, allow_hear: bool = True) -> WorldConfig:
        body = BodyConfig(signal_channels=2, allow_signal=allow_signal, allow_hear=allow_hear)
        return WorldConfig(grid=self._grid, body=body, max_agents=2, physics_ticks=self._physics)

    def _rollout(self, worlds: int, scout, listener, allow_signal: bool, allow_hear: bool):
        key = (worlds, id(scout), id(listener), allow_signal, allow_hear)
        if key not in self._rollouts:
            keys = jax.random.split(jax.random.PRNGKey(987_654), worlds)
            self._rollouts[key] = comm.make_comm_rollout(
                self._chem,
                scout,
                listener,
                self._cfg(allow_signal, allow_hear),
                steps_per_trial=self._steps,
                trials=self._trials,
                rng_keys=keys,
            )
        return self._rollouts[key]

    def episode(
        self, scheds, groups, b_state, l_brain, l_gen, s_brain, s_gen, allow_signal=True, allow_hear=True
    ) -> dict:
        """Evaluate flat per-world genomes; return means plus per-world arrays."""
        built = [comm.build_comm_cells(self._grid, self._chem, int(s[0]), int(s[1]), int(s[2])) for s in scheds]
        cells_batch = jax.tree.map(lambda *xs: jnp.stack(xs), *[b[0] for b in built])
        spawn_batch = jnp.asarray(np.stack([b[1] for b in built]), jnp.int32)
        keys = jnp.stack([s[3] for s in scheds])
        states = sc.build_batched_states(
            self._cfg(allow_signal, allow_hear), self._chem, b_state, cells_batch, spawn_batch, keys, groups
        )
        facing = np.repeat(np.stack([b[2]["init_facing"] for b in built]), groups, axis=0)
        states = states.replace(bodies=states.bodies.replace(facing=jnp.asarray(facing, jnp.int32)))
        rep = lambda a: jnp.asarray(np.repeat(np.stack(a), groups, axis=0))  # noqa: E731
        west, east = rep([b[2]["west_mask"] for b in built]), rep([b[2]["east_mask"] for b in built])
        food0 = jnp.asarray(np.repeat([int(s[2]) for s in scheds], groups), jnp.int32)
        out = self._rollout(len(scheds) * groups, s_brain, l_brain, allow_signal, allow_hear)(
            states, s_gen, l_gen, west, east, food0
        )
        food = np.asarray(out[0], dtype=np.float32)
        alive = np.asarray(out[1], dtype=np.float32)
        tcorr = np.asarray(out[5])
        res = {"group_food": food, "alive": alive, "trial_correct": tcorr}
        res.update(
            food=float(food.mean()),
            alive_steps=float(alive.sum(axis=1).mean()),
            choice_accuracy=float(tcorr.astype(np.float64).mean()),
            signal_mi_bits=comm.signal_mutual_info_bits(np.asarray(out[2]), np.asarray(food0)),
        )
        return res


def _ratio(num: float, den: float) -> float:
    """Return the causal ratio, infinite when only the numerator is positive."""
    return num / den if den > 0 else (float("inf") if num > 0 else 0.0)


def _judge_pass(active: dict, muted: dict, deaf: dict, ko: dict) -> bool:
    """Stage C1 pass bar (ADR 0013) on one arm set."""
    return bool(
        active["food"] > 0
        and _ratio(active["food"], muted["food"]) >= 1.5
        and _ratio(active["food"], deaf["food"]) >= 1.5
        and active["food"] > ko["food"]
        and active["signal_mi_bits"] >= 0.30
        and active["choice_accuracy"] >= 0.75
    )


def _checkpoint_key(active: dict, muted: dict, deaf: dict, ko: dict) -> tuple:
    """Selection key for the saved best checkpoint; higher wins, ties keep earlier."""
    return (_judge_pass(active, muted, deaf, ko), bool(active["signal_mi_bits"] >= 0.30), float(active["food"]))


def _schedules(base: int, count: int, key_seed: int):
    """Return balanced `(seed, side, food_side, key)` schedules from a seed base."""
    keys = list(jax.random.split(jax.random.PRNGKey(key_seed), count))
    return [(base + i, (i // 2) % 4, i % 2, keys[i]) for i in range(count)]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the Stage C1 evolution command line."""
    p = argparse.ArgumentParser(description="Stage C1 communication evolution.")
    add_common_stage_args(
        p,
        agents_per_world=None,
        steps=60,
        steps_help="steps per trial",
        physics_ticks=1,
        mut_std=0.06,
        survival_weight=0.005,
        out_dir=None,
        smoke_help="tiny CPU check",
        before_pop=(lambda parser: parser.add_argument("--mode", choices=("listener", "coev"), default="listener"),),
        before_eval_seeds=(lambda parser: parser.add_argument("--val-seeds", type=int, default=8),),
        after_steps=(lambda parser: parser.add_argument("--trials", type=int, default=6),),
        after_physics=(lambda parser: parser.add_argument("--mix-fresh-frac", type=float, default=0.5),),
    )
    args = p.parse_args(argv)
    if args.out_dir is None:
        name = "comm-c1a-listener" if args.mode == "listener" else "comm-c1b-coev"
        args.out_dir = Path("runs") / name
    if args.smoke:
        args.pop, args.elites, args.seeds, args.val_seeds, args.eval_seeds, args.eval_every = 4, 2, 2, 2, 2, 1
        args.steps, args.trials, args.gens, args.grid = 20, 2, 2, [14, 10, 14]
        args.out_dir = args.out_dir.with_name(args.out_dir.name + "-smoke")
    counts_ok = min(args.seeds, args.val_seeds, args.eval_seeds, args.eval_every, args.gens, args.steps, args.trials)
    if args.pop < 1 or not 1 <= args.elites <= args.pop or counts_ok < 1 or not 0.0 <= args.mix_fresh_frac <= 1.0:
        p.error("--pop/--elites/counts/--mix-fresh-frac out of range")
    if args.seeds * args.pop > MAX_WORLDS or max(args.val_seeds, args.eval_seeds) > MAX_WORLDS:
        p.error("--seeds * --pop and eval seeds must fit the 256-world launch cap")
    return args


def _setup(args: argparse.Namespace):
    """Build Stage C1 brain/evaluator/schedules and the starting population."""
    if args.mode == "listener":
        from evolutionary_neural_networks.matter.scripted.comm import ScriptedScout  # noqa: PLC0415

    brain_cfg = matter_brain_config(scalar_inputs=20, n_outputs=14)
    init_genome = None
    if args.init_genome is not None:
        loaded, loaded_cfg, _meta = load_genome(args.init_genome)
        init_genome, brain_cfg = _maybe_upgrade(loaded, loaded_cfg or {}, jax.random.PRNGKey(args.seed + 31337))
    brain = GrowingBrain(brain_cfg)
    grid = Config(args.grid[0], args.grid[1], args.grid[2])
    evaluator = _Evaluator(compile_catalog(CATALOG_DIR), grid, args.steps, args.trials, args.physics_ticks)
    scout_brain = ScriptedScout() if args.mode == "listener" else brain
    val_schedules = _schedules(comm.VAL_SEED_BASE, args.val_seeds, args.seed + 999_983)
    eval_schedules = _schedules(comm.EVAL_SEED_BASE, args.eval_seeds, args.seed + 888_887)
    mutate = growing_mutator(brain_cfg)
    genomes = initial_population(
        brain, init_genome, args.pop, args.seed, mutate, args.mut_std, mix_fresh_frac=args.mix_fresh_frac
    )
    return SimpleNamespace(
        args=args,
        brain_cfg=brain_cfg,
        brain=brain,
        evaluator=evaluator,
        scout_brain=scout_brain,
        val_schedules=val_schedules,
        eval_schedules=eval_schedules,
        out_dir=resolve_out_dir(args),
        mutate=mutate,
        genomes=genomes,
        h_max=int(brain_cfg["GROW_HIDDEN_MAX"]),
    )


def _eval_single(ctx, genome, schedules, with_random: bool = False, flip: bool = False) -> dict:
    """Evaluate one listener genome under active/muted/deaf/knockout arms."""
    args = ctx.args
    w = len(schedules)
    scout = ctx.scout_brain
    if flip:
        from evolutionary_neural_networks.matter.scripted.comm import ScriptedScout  # noqa: PLC0415

        scout = ScriptedScout(flip=True)
    s_gen = tile_genome(scout.default_params(), w) if args.mode == "listener" or flip else tile_genome(genome, w)
    l_gen = tile_genome(genome, w)
    ko_gen = tile_genome(learning_off(genome), w)
    arms = {}
    for name, lg, s_flag, h_flag in (
        ("active", l_gen, True, True),
        ("muted", l_gen, False, True),
        ("deaf", l_gen, True, False),
        ("knockout", ko_gen, True, True),
    ):
        arms[name] = ctx.evaluator.episode(schedules, 1, ctx.brain, ctx.brain, lg, scout, s_gen, s_flag, h_flag)
    if with_random:
        rand = RandomAgent()
        arms["random"] = ctx.evaluator.episode(schedules, 1, rand, rand, {}, scout, s_gen, True, True)
    return arms


def _train_step(ctx, gen: int, genomes):
    """Run one Stage C1 generation; return `(fitness, history row metrics)`."""
    args = ctx.args
    train_keys = list(jax.random.split(jax.random.PRNGKey(args.seed + 10_007 * gen), args.seeds))
    schedules = [
        ((args.seed + gen * args.seeds + s) % comm.TRAIN_SEED_MOD, s % 4, (s + gen) % 2, train_keys[s])
        for s in range(args.seeds)
    ]
    tiled = jax.tree.map(lambda x: jnp.broadcast_to(x, (args.seeds,) + x.shape), genomes)
    l_flat = jax.tree.map(lambda x: x.reshape((args.seeds * args.pop,) + x.shape[2:]), tiled)
    s_flat = tile_genome(ctx.scout_brain.default_params(), args.seeds * args.pop) if args.mode == "listener" else l_flat
    train_out = ctx.evaluator.episode(
        schedules, args.pop, ctx.brain, ctx.brain, l_flat, ctx.scout_brain, s_flat, True, True
    )
    food_per = train_out["group_food"].reshape(args.seeds, args.pop).mean(axis=0)
    alive_per = train_out["alive"].sum(axis=1).reshape(args.seeds, args.pop).mean(axis=0)
    fitness = food_per + args.survival_weight * alive_per
    row = {
        "food_mean": float(food_per.mean()),
        "food_best": float(food_per.max()),
        "fitness_mean": float(fitness.mean()),
    }
    return fitness, row


def _evaluate_best(ctx, gen: int, best_single, genomes):
    """Score the generation's best genome on validation arms."""
    args = ctx.args
    arms = _eval_single(ctx, best_single, ctx.val_schedules)
    act, mut, deaf, ko = arms["active"], arms["muted"], arms["deaf"], arms["knockout"]
    meta = {"gen": gen, "val_food_active": act["food"], "seed": args.seed, "mode": args.mode}
    return CheckpointOutcome(
        row_updates={
            "val_food_active": act["food"],
            "val_food_muted": mut["food"],
            "val_food_deaf": deaf["food"],
            "val_food_knockout": ko["food"],
            "val_choice_accuracy": act["choice_accuracy"],
            "val_signal_mi_bits": act["signal_mi_bits"],
        },
        key=_checkpoint_key(act, mut, deaf, ko),
        payload=arms,
        checkpoint_meta=meta,
    )


def _format_row(row: dict) -> str:
    """Render one Stage C1 history row as its per-generation print line."""
    val_bit = f" val={row['val_food_active']:.2f}/{row['val_food_knockout']:.2f}" if "val_food_active" in row else ""
    return (
        f"gen {row['gen']} t={row['elapsed_s']:.1f}s food={row['food_mean']:.2f} best={row['food_best']:.2f} "
        f"fit={row['fitness_mean']:.2f}{val_bit}"
    )


def _arm_fields(prefix: str, arms: dict) -> dict:
    """Return one arm set's summary fields under `prefix_`."""
    fields = {f"{prefix}_food_{n}": arms[n]["food"] for n in arms}
    fields.update({f"{prefix}_alive_{n}": arms[n]["alive_steps"] for n in arms})
    fields[f"{prefix}_choice_accuracy_active"] = arms["active"]["choice_accuracy"]
    fields[f"{prefix}_signal_mi_bits"] = arms["active"]["signal_mi_bits"]
    return fields


def _build_summary(ctx, result, started: float):
    """Return the Stage C1 summary dict and its final print line."""
    args = ctx.args
    if result.last_best_single is None or result.best_payload is None:
        raise RuntimeError("no evaluation ran")
    best_val = result.best_payload
    final_arms = _eval_single(ctx, result.last_best_single, ctx.eval_schedules, with_random=True)
    flip_fields: dict = {}
    if args.mode == "listener":
        for label, genome_f in (
            ("plastic", result.last_best_single),
            ("knockout", learning_off(result.last_best_single)),
        ):
            acc = _eval_single(ctx, genome_f, ctx.eval_schedules, flip=True)["active"]["trial_correct"].mean(axis=0)
            flip_fields[f"flip_trial_accuracy_{label}"] = [float(v) for v in acc]
    fa = final_arms["active"]
    summary = {
        "mode": args.mode,
        "judged_checkpoint": "best",
        "best_gen": int(result.best_gen),
        "seed": args.seed,
        "pop": args.pop,
        "gens": args.gens,
        "steps_per_trial": args.steps,
        "trials": args.trials,
        "init_genome": str(args.init_genome) if args.init_genome else None,
        "elapsed_s": round(time.perf_counter() - started, 1),
    }
    summary.update(
        comm_pass=_judge_pass(fa, final_arms["muted"], final_arms["deaf"], final_arms["knockout"]),
        val_pass=_judge_pass(best_val["active"], best_val["muted"], best_val["deaf"], best_val["knockout"]),
    )
    summary.update({**_arm_fields("best_eval", best_val), **_arm_fields("final_eval", final_arms), **flip_fields})
    line = (
        f"comm_pass={summary['comm_pass']} best_gen={result.best_gen} food={fa['food']:.2f} "
        f"choice={fa['choice_accuracy']:.2f} mi={fa['signal_mi_bits']:.2f}"
    )
    return summary, line


def main(argv: list[str] | None = None) -> int:
    """Run Stage C1 evolution and return 0."""
    args = parse_args(argv)
    started = time.perf_counter()
    environment = capture_run_environment(argv)
    ctx = _setup(args)
    result = run_stage_loop(
        args=args,
        brain_cfg=ctx.brain_cfg,
        mutate_fn=ctx.mutate,
        genomes=ctx.genomes,
        out_dir=ctx.out_dir,
        started=started,
        train_step=lambda gen, g: _train_step(ctx, gen, g),
        evaluate_best=lambda gen, best, g: _evaluate_best(ctx, gen, best, g),
        format_row=_format_row,
        h_max=ctx.h_max,
        n_out=14,
    )
    summary, line = _build_summary(ctx, result, started)
    print(line, flush=True)
    summary["manifest"] = complete_run_manifest(environment, args, ctx.brain_cfg)
    write_summary(ctx.out_dir, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
