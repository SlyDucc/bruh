---
type: How-To
title: "How to profile world step speed"
description: "Shows how to time world steps and evolution generations without host dispatch errors."
status: active
tags:
  - matter
  - profiling
  - bench
  - gate-5
generated:
  by: human+agent
  at: "2026-12-12T00:00:00Z"
stale_after: "2027-06-12"
---

# How to profile world step speed

JAX runs each compiled call on the device.
Python returns from the call before the device finishes.
A single timed call then measures host dispatch time.
The host dispatch time misleads as a step speed.
Time many steps inside one compiled loop instead.
Read [How to run matter evolution stages](run-matter-evolution-stages.md) for Gate 5.

## Why in-loop timing matters

`matter.world.run_steps` runs many steps in one compiled call.
A traced step count runs as a `jax.lax.fori_loop`.
The loop runs each step on the device.
One host call then covers each step in the loop.
The elapsed host time covers device execution too.
Standalone call timing misses the device execution time.

`jax.block_until_ready` waits for device completion.
Gate 5 calls `jax.block_until_ready` after each timed generation.
The bench script times each `step_once` call after warmup.
Warmup pays the compile cost before timing starts.

## Prerequisites

- Set up the venv as the `README.md` file shows.
- Start each command from the repository root.
- Set `PYTHONPATH=src` for each `scripts/` command.
- Keep `JAX_PLATFORMS=cpu` for CPU timings.
- Add a claim line to `.mailbox/CLAIMS.md` before each GPU timing.
- Cap GPU memory with `XLA_PYTHON_CLIENT_MEM_FRACTION=0.20` or less.

## Time sandbox steps

1. Run the sandbox bench with test values:

   ```bash
   PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python scripts/bench_sandbox.py --steps 5 --warmup-steps 1
   ```

2. Read the `step_once` median, p95, and max lines.
3. Read the compile count delta line.
4. Raise `--steps` for a steadier timing sample.

The bench defaults suit a quick CPU check.
The default grid is `8 8 8` with 0 agents.
The default step count is 20 measured steps.
The default warmup count is 2 steps.
The default physics ticks value is 4.
The default preset is `empty` and the default seed is 42.

Pass `--grid X Y Z` to change the grid.
Pass `--agents N` to spawn `N` reactive agents.
Pass `--agent-kinds LIST` to choose agent kinds by name.
Pass `--physics-ticks N` to change physics ticks per step.
Pass `--preset NAME` to start from a named preset.

```bash
PYTHONPATH=src .venv/bin/python scripts/bench_sandbox.py --grid 12 12 12 --agents 8 --steps 50
```

## Break down edit and control latency

Pass `--breakdown` to measure HTTP latencies too.
The bench then starts the sandbox server in-process.
The bench resumes the world during the breakdown.
The bench measures live edits and pause pairs.
Use the breakdown to split stepping, editing, and control costs.
The default port is 0 for an ephemeral port.

Pass `--port` with 8090 or a higher value for a fixed port.
Port 8080 stays reserved for the owner live viewer.
The bench rejects port 8080 at start.

```bash
PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python scripts/bench_sandbox.py --breakdown
```

## Time evolution generations with Gate 5

1. Run the Gate 5 smoke check:

   ```bash
   JAX_PLATFORMS=cpu .venv/bin/python experiments/matter_gate5_speed.py --smoke --no-write
   ```

2. Read `mean_eval_s` and `mean_gen_s` in the report.
3. Read `world_steps_per_sec` for throughput.
4. Read `projected_minutes` against `--bar-minutes`.

Gate 5 runs one warmup generation first.
The warmup generation pays each compile cost.
Each timed generation then measures eval plus selection.
The report separates compile time from steady-state time.
Read `compile_eval_s` and `compile_evolve_s` for compile costs.
Read `mean_eval_s` and `mean_evolve_s` for steady-state costs.

The full check defaults to pop 256.
The full check defaults to 3 timed generations.
The projection target defaults to `--target-gens 600`.
The bar defaults to `--bar-minutes 20.0`.
Pass `--out FILE` to choose the JSON report path.

## Read warmup correctly

Warmup runs before each timing sample.
Warmup triggers each compile on the chosen shapes.
Timed steps then measure execution without compile stalls.
Report warmup counts with each timing result.
Report grid, agents, physics ticks, and preset too.
Compare timings only on the same shapes and device.

Record each result and device in the project results log.

## Future bench scripts

Two bench scripts join this workflow after briefs 276 and 284 merge.
`scripts/bench_step_speed.py` adds exact step timing.
`scripts/bench_exact_batch.py` adds batched-eval timing.
Neither script exists at this base.
Use `scripts/bench_sandbox.py` and Gate 5 today.

## Troubleshooting

- **The first steps look slow:** Warmup ends too early.
  Raise `--warmup-steps` and rerun the bench.
- **Steps per second jumps around:** Raise `--steps` for a larger sample.
- **The bench rejects the port:** Port 8080 stays reserved always.
  Use port 0 or a port of 8090 or more.
- **GPU timings need a claim:** Add one line to `.mailbox/CLAIMS.md` first.
