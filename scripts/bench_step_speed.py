#!/usr/bin/env python3
"""In-loop before/after benchmark for the exact step-speed changes (brief 276).

Reports, at Gate-5 size by default (64 worlds x 16 agents, 32x16x32,
k=4 physics ticks), all timed inside one jit with a `fori_loop` over at
least 40 calls and a median over reps:

- `support_pass` ms/tick, new bit-packed path vs `_support_pass_reference`
  when that reference exists in the support module.
- 4-tick physics ms/step, static schedule vs a runtime-cond reference
  (the reference passes a traced schedule to `run_tick`).
- Full Gate-5 `run_steps` ms/step over `--steps` steps in one jit, new
  static schedule vs the runtime-cond reference `step_world` scan,
  measured in the same process.
- Compile seconds (`lower().compile()`) for the Gate-5 functions before
  (reference) and after (new), with a FLAG line when growth exceeds 50%.
  Compile growth is a reported flag, not a failure.
- Projected generation minutes for `--target-gens` generations.

Projection formula and assumptions: minutes = ms/step / 1000 *
episode_steps * target_gens / 60, where ms/step is the full batched
Gate-5 step time for `--worlds` worlds. This assumes one generation
evaluates `--worlds` worlds for `--episode-steps` steps (Gate 5
default: 64 worlds = 256 agents / 16 per world x 4 seeds, 400 steps)
and counts evaluation rollout time only, excluding selection,
mutation, compilation, and host overhead, on this device.

The reference paths pass traced schedules, so they keep the runtime
`cond` behavior both before and after the static-schedule change; the
new paths pass Python-int schedules, which take the static path after
the change and the old path before it. On a tree without the change,
new and reference therefore measure the same implementation.

`--help` works without JAX (imports are lazy). `--smoke` shrinks every
size for a quick CPU check. No server is started; port 8080 is never
touched. GPU runs should claim CLAIMS.md and cap
XLA_PYTHON_CLIENT_MEM_FRACTION at 0.20 (brief 277 amendment 3); this
script does not do that bookkeeping itself.
"""

import argparse
import statistics
import time


def parse_args(argv=None):
    """Parse the step-speed benchmark arguments, with `--smoke` overrides."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, default=64, help="batched worlds (Gate-5 default 64)")
    parser.add_argument("--agents", type=int, default=16, help="agents per world (Gate-5 default 16)")
    parser.add_argument("--grid", nargs=3, type=int, default=[32, 16, 32], metavar=("X", "Y", "Z"))
    parser.add_argument("--physics-ticks", type=int, default=4, help="physics ticks per step (k)")
    parser.add_argument("--steps", type=int, default=100, help="steps in the full Gate-5 run_steps timing")
    parser.add_argument("--loop-calls", type=int, default=50, help="fori_loop iterations per in-loop timing (>= 40)")
    parser.add_argument("--reps", type=int, default=5, help="timed reps per measurement; median is reported")
    parser.add_argument("--episode-steps", type=int, default=400, help="steps per episode gen projection")
    parser.add_argument("--target-gens", type=int, default=600, help="generations in the projection")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="tiny CPU check: 4 worlds x 4 agents, 8x8x8 grid, 5 steps, 2 reps",
    )
    args = parser.parse_args(argv)
    if args.smoke:
        args.worlds = 4
        args.agents = 4
        args.grid = [8, 8, 8]
        args.steps = 5
        args.reps = 2
    if args.worlds < 1 or args.agents < 1:
        parser.error("--worlds and --agents must be at least 1")
    if args.loop_calls < 40:
        parser.error("--loop-calls must be at least 40 (in-loop timing contract)")
    if args.reps < 1 or args.steps < 1 or args.physics_ticks < 1 or args.episode_steps < 1 or args.target_gens < 1:
        parser.error("--reps, --steps, --physics-ticks, --episode-steps, and --target-gens must be at least 1")
    if any(size < 4 or size % 2 for size in args.grid):
        parser.error("--grid sizes must be even and at least 4")
    return args


def _compile_seconds(jax, jitted_fn, args) -> float:
    """Return wall seconds for `lower().compile()` of one jitted function."""
    start = time.perf_counter()
    jitted_fn.lower(*args).compile()
    return time.perf_counter() - start


def _median_seconds(jax, jitted_fn, args, reps: int):
    """Warm up once, then return (median wall seconds, last output) over `reps` timed calls."""
    output = jitted_fn(*args)
    jax.block_until_ready(output)
    samples = []
    for _ in range(reps):
        start = time.perf_counter()
        output = jitted_fn(*args)
        jax.block_until_ready(output)
        samples.append(time.perf_counter() - start)
    return statistics.median(samples), output


def run_bench(args) -> dict:
    """Run every timing in one process on one backend and print the report table."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from evolutionary_neural_networks.brains.growing import GrowingBrain
    from evolutionary_neural_networks.brains.io import matter_brain_config
    from evolutionary_neural_networks.matter.cells import Config
    from evolutionary_neural_networks.matter.chemistry import compile_catalog
    from evolutionary_neural_networks.matter.passes.support import support_pass
    from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES, run_tick
    from evolutionary_neural_networks.matter.world import WorldConfig, init_world, run_steps, step_world
    from evolutionary_neural_networks.viewer.matter_sim import CATALOG_DIR, build_demo_cells, make_random_genomes

    try:
        from evolutionary_neural_networks.matter.passes.support import _support_pass_reference
    except ImportError:
        _support_pass_reference = None

    chem = compile_catalog(CATALOG_DIR)
    brain = GrowingBrain(matter_brain_config())
    cfg = WorldConfig(grid=Config(*args.grid), max_agents=args.agents, physics_ticks=args.physics_ticks)
    worlds = args.worlds
    ticks = args.physics_ticks
    key = jax.random.PRNGKey(0)

    states = []
    for world in range(worlds):
        seed = 1000 + world
        cells, candidates = build_demo_cells(cfg.grid, chem, seed)
        spawn_pos = None
        if candidates is not None and len(candidates) >= args.agents:
            picks = np.rint(np.linspace(0, len(candidates) - 1, args.agents)).astype(int)
            spawn_pos = candidates[picks]
        states.append(init_world(cfg, chem, brain, jax.random.PRNGKey(seed), spawn_pos=spawn_pos, cells=cells))
    stacked = jax.tree.map(lambda *leaves: jnp.stack(leaves), *states)
    flat_genomes = make_random_genomes(brain, worlds * args.agents, 0)
    genomes = jax.tree.map(lambda x: x.reshape((worlds, args.agents) + x.shape[1:]), flat_genomes)
    batched_cells = stacked.cells

    print(
        f"backend={jax.default_backend()} device={jax.devices()[0]} worlds={worlds} agents={args.agents} "
        f"grid={args.grid} k={ticks} steps={args.steps} loop_calls={args.loop_calls} reps={args.reps}"
    )

    def inloop_ms(body):
        fn = jax.jit(lambda c: jax.lax.fori_loop(0, args.loop_calls, body, c))
        compile_s = _compile_seconds(jax, fn, (batched_cells,))
        seconds, _out = _median_seconds(jax, fn, (batched_cells,), args.reps)
        return seconds * 1000.0 / args.loop_calls, compile_s

    def support_body_for(pass_fn):
        def body(index, carry):
            keys = jax.random.split(jax.random.fold_in(key, index), worlds)
            return jax.vmap(lambda c, k: pass_fn(c, chem, k, index % 8))(carry, keys)

        return body

    support_new_ms, support_new_compile_s = inloop_ms(support_body_for(support_pass))
    print(f"support_pass new: {support_new_ms:.4f} ms/tick (compile {support_new_compile_s:.2f}s)")
    support_ref_ms = None
    if _support_pass_reference is not None:
        support_ref_ms, support_ref_compile_s = inloop_ms(support_body_for(_support_pass_reference))
        print(f"support_pass reference: {support_ref_ms:.4f} ms/tick (compile {support_ref_compile_s:.2f}s)")
    else:
        print("support_pass reference: unavailable (no _support_pass_reference in support module yet)")

    def physics_body_for(static: bool):
        def body(index, carry):
            keys = jax.random.split(jax.random.fold_in(key, index), worlds)
            out = carry
            for offset in range(ticks):
                tick = index * ticks + offset
                rate_tick = offset if static else tick
                out = jax.vmap(
                    lambda c, k, off=offset, tk=tick, rt=rate_tick: run_tick(
                        c, chem, k, tk, rates=DEFAULT_PASS_RATES, rate_tick=rt
                    )
                )(out, keys)
            return out

        return body

    physics_new_ms, physics_new_compile_s = inloop_ms(physics_body_for(True))
    physics_ref_ms, physics_ref_compile_s = inloop_ms(physics_body_for(False))
    print(f"physics static ({ticks} ticks/step): {physics_new_ms:.4f} ms/step (compile {physics_new_compile_s:.2f}s)")
    print(f"physics reference (runtime cond): {physics_ref_ms:.4f} ms/step (compile {physics_ref_compile_s:.2f}s)")

    def reference_run_steps(state, genome):
        def body(carry, offset):
            sched = offset * jnp.asarray(ticks, jnp.int32)
            next_state, metrics = step_world(carry, genome, chem, brain, cfg, rate_tick=sched)
            return next_state, metrics

        return jax.lax.scan(body, state, jnp.arange(args.steps, dtype=jnp.int32), unroll=1)

    def new_rollout(state, genome):
        return jax.vmap(lambda s, g: run_steps(s, g, chem, brain, cfg, args.steps, rate_start_tick=0))(state, genome)

    def ref_rollout(state, genome):
        return jax.vmap(lambda s, g: reference_run_steps(s, g))(state, genome)

    gate5_args = (stacked, genomes)
    ref_fn = jax.jit(ref_rollout)
    new_fn = jax.jit(new_rollout)
    ref_compile_s = _compile_seconds(jax, ref_fn, gate5_args)
    new_compile_s = _compile_seconds(jax, new_fn, gate5_args)
    ref_s, ref_out = _median_seconds(jax, ref_fn, gate5_args, args.reps)
    new_s, new_out = _median_seconds(jax, new_fn, gate5_args, args.reps)
    gate5_ref_ms = ref_s * 1000.0 / args.steps
    gate5_new_ms = new_s * 1000.0 / args.steps
    print(f"gate5 run_steps new ({args.steps} steps): {gate5_new_ms:.3f} ms/step (compile {new_compile_s:.2f}s)")
    print(f"gate5 run_steps reference: {gate5_ref_ms:.3f} ms/step (compile {ref_compile_s:.2f}s)")

    material_match = bool(jnp.all(new_out[0].cells.material == ref_out[0].cells.material))
    print(f"gate5 spot check (final material bit-exact vs reference): {material_match}")

    compile_growth_pct = (new_compile_s - ref_compile_s) * 100.0 / ref_compile_s if ref_compile_s > 0 else 0.0
    print(f"compile gate5: reference {ref_compile_s:.2f}s -> new {new_compile_s:.2f}s ({compile_growth_pct:+.1f}%)")
    if compile_growth_pct > 50.0:
        print(
            f"FLAG: gate5 compile time grew by {compile_growth_pct:.1f}% (> 50%): "
            f"reference {ref_compile_s:.2f}s -> new {new_compile_s:.2f}s"
        )

    def projected_minutes(ms_per_step: float) -> float:
        return ms_per_step / 1000.0 * args.episode_steps * args.target_gens / 60.0

    new_minutes = projected_minutes(gate5_new_ms)
    ref_minutes = projected_minutes(gate5_ref_ms)
    print(
        "projection: minutes = ms/step / 1000 * episode_steps * target_gens / 60 "
        f"(episode_steps={args.episode_steps}, target_gens={args.target_gens}); assumes one generation "
        f"evaluates {worlds} worlds for episode_steps steps, rollout time only (no selection, mutation, "
        "compilation, or host overhead), on this device"
    )
    print(f"projected {args.target_gens} generations: new {new_minutes:.2f} min vs reference {ref_minutes:.2f} min")

    speedup_pct = (gate5_ref_ms - gate5_new_ms) * 100.0 / gate5_ref_ms if gate5_ref_ms > 0 else 0.0
    print(f"gate5 speedup: {speedup_pct:.1f}% faster than reference (bar: at least 25% faster)")
    return {
        "backend": jax.default_backend(),
        "worlds": worlds,
        "agents": args.agents,
        "grid": list(args.grid),
        "physics_ticks": ticks,
        "steps": args.steps,
        "support_new_ms_per_tick": support_new_ms,
        "support_ref_ms_per_tick": support_ref_ms,
        "physics_new_ms_per_step": physics_new_ms,
        "physics_ref_ms_per_step": physics_ref_ms,
        "gate5_new_ms_per_step": gate5_new_ms,
        "gate5_ref_ms_per_step": gate5_ref_ms,
        "gate5_speedup_pct": speedup_pct,
        "gate5_compile_ref_s": ref_compile_s,
        "gate5_compile_new_s": new_compile_s,
        "gate5_compile_growth_pct": compile_growth_pct,
        "gate5_material_match": material_match,
        "projected_minutes_new": new_minutes,
        "projected_minutes_ref": ref_minutes,
    }


def main(argv=None) -> dict:
    """Parse arguments and run the benchmark. `--help` needs no JAX import."""
    args = parse_args(argv)
    return run_bench(args)


if __name__ == "__main__":
    main()
