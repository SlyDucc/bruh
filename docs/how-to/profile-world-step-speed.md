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
  at: "2026-12-27T00:00:00Z"
stale_after: "2027-06-27"
---

# How to profile world step speed

Use the [installed environment](../../README.md#set-up) and start each command from the repository root.
Keep the grid, agent count, physics ticks, and device fixed when you compare two runs.
CUDA calls can return before the GPU finishes.
For a custom timer, call `torch.cuda.synchronize()` before you start the timer and before you stop it.

## Time one fixed workload

Use the native benchmark to repeat the same inputs.

```bash
.venv/bin/python experiments/benchmarks/sim_physics.py --device cpu --scope physics --steps 20 --reps 5 \
  --out experiments/results/sim/physics.json
```

Pass `--scope generation` for a complete generation, or `--device cuda` for a GPU.
Use `--profile DIR` to save the trace as `native.trace.json` in that folder.
To time successive generations, use [Gate 5](#time-evolution-generations-with-gate-5).

## Time sandbox steps

1. Time five steps after one warmup step.

   ```bash
   .venv/bin/python scripts/bench_sandbox.py --steps 5 --warmup-steps 1
   ```

2. Read the `step_once` median, p95, and max lines.
3. Raise `--steps` for a steadier timing sample.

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
.venv/bin/python scripts/bench_sandbox.py --grid 12 12 12 --agents 8 --steps 50
```

## Break down edit and control latency

Pass `--breakdown` to measure HTTP latencies too.
The bench then starts the sandbox server in-process.
The bench resumes the world during the breakdown.
The bench measures live edits and pause pairs.
Use the breakdown to split stepping, editing, and control costs.
The default port is 0 for an ephemeral port.

Pass `--port` with 8090 or a higher value for a fixed port.
Port 8080 is the viewer default port. Use port 0 or at least 8090 to avoid colliding with a running viewer.
The bench rejects port 8080 at start.

```bash
.venv/bin/python scripts/bench_sandbox.py --breakdown
```

## Time evolution generations with Gate 5

1. Run the Gate 5 smoke check.

   ```bash
   .venv/bin/python experiments/gates/gate5_speed.py --smoke --no-write
   ```

2. Read `mean_eval_s` and `mean_gen_s` in the report.
3. Read `world_steps_per_sec` for throughput.
4. Read `projected_minutes` against `--bar-minutes`.

Gate 5 runs one warmup generation before it starts timing.
Each timed generation includes grouping, rollouts, fitness calculation, selection, and mutation.
Read `mean_eval_s` and `mean_evolve_s` to compare evaluation and evolution.
The projection uses mean generation time. The throughput uses the median.

The full check uses 64 genomes and 3 timed generations by default.
The projection target defaults to `--target-gens 600`.
The bar defaults to `--bar-minutes 20.0`.
Pass `--out FILE` to choose the JSON report path.

See [the stage guide](run-matter-evolution-stages.md#run-gate-5-and-the-matter-gates) for the original gate workload.

## Compare rollout implementations

Use `scripts/bench_step_speed.py` to compare `run_steps` with an explicit loop over `step_world`.
Report the device, dimensions, warmup count, and sample count with the result.

## Troubleshooting

- **The first steps look slow:** Warmup ends too early.
  Raise `--warmup-steps` and rerun the bench.
- **Steps per second jumps around:** Raise `--steps` for a larger sample.
- **The bench rejects the port:** Port 8080 stays reserved always.
  Use port 0 or a port of 8090 or more.
