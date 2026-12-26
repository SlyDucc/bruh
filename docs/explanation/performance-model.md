---
type: Explanation
title: "Performance model"
description: "Explains compile cost, execute cost, host copies, sandbox threading, memory caps, and the compile cache for JAX and XLA runs."
status: active
tags:
  - performance
  - jax
  - xla
generated:
  by: human+agent
  at: "2026-12-26T18:10:00Z"
stale_after: "2027-06-26"
---

# Performance model

This document explains where step time goes.
It cites only numbers committed in this repository.
Each number names its source file.

## Compile once, execute many times

JAX compiles a graph once per shape and config.
Execution then reuses the compiled kernels.
A scan with `unroll=1` keeps graph size flat.
Tick counts and step counts stay out of graph size.

`sim/step.py:run_ticks` uses one native call for a static count and supported passes.
Traced counts use a `fori_loop` in one compiled call.
With agents, the native step includes actions, all the physics ticks, and body effects.
The [sensors](../../bindings/sim/observe.h) read the current frame in a separate call.
The training code converts brain outputs to commands and computes the learning signal on the same device.

On CUDA, one warp samples each patch of the local view.
When no body in the batch is alive, the native training loop can skip the brain and still run every physics tick.
It takes the full path when it records action events or uses sparse movement.
The CPU loop also takes the full path to keep rounding consistent when agents are alive.
For timing comparisons, report how long agents stay alive and include a run with live agents throughout.

`matter/world/rollout.py:run_steps` follows the same rule.
Compile time flat in step count protects long rollouts.
A fully unrolled loop grows compile time with steps.

Gate 5 files record compile and execute costs apart.
Each file times full generations on one GPU.
Compile cost lands once per process.
Execute cost repeats per generation.

## CPU checks in CI

Run the optimized cost check separately from the test suite.
The compiler cannot count floating-point operations inside a native call.
The cost checks use the [JAX reference](../../README.md#compare-with-jax) for these estimates.
Use the [native benchmark](../../experiments/benchmarks/sim_physics.py) for actual execution times.
With `--compare-jax`, it reports paired timings only for matching results.

```bash
JAX_PLATFORMS=cpu .venv/bin/python tests/python/performance/check_stage1.py
JAX_PLATFORMS=cpu .venv/bin/python -m pytest tests/python/performance
```

The [budgets](../../tests/python/performance/budgets.toml) track CPU estimates for bytes and floating-point operations.
XLA can count a loop body once for several different trip counts.
The check also counts world ticks before early exits and full-grid outputs inside the action loop.
The latter count can catch repeated writes even when the compiler reports fewer bytes.

The holdout check traces the batch sizes for 32 seeds with small placeholder inputs.
It compiles the largest rollout shape with the Stage 1 brain.
The memory estimate covers one launch. Use a device run to measure peak GPU memory.
The viewer and checkpoint tests check reuse on small CPU worlds.

A second check counts the GPU launches of one Stage 1 step.
Each launch has a fixed cost, so many small launches make a step slow.
The check compiles the training rollout of 64 worlds for an A100 and counts the kernels, copies, and library calls in the GPU program.
It needs the GPU compiler, but no GPU:

```bash
uv sync --locked --extra dev --extra gpu-count
JAX_PLATFORMS=cpu .venv/bin/python tests/python/performance/check_stage1_gpu.py
```

The count does not show how long a launch takes. Use a device run to measure time.
A new JAX version can change the count without a change to the simulation.
In that case, measure `main` with the new version, and set `launches_per_step` in the budgets file in the upgrade pull request.
The owner reviews the new value.

See [issue 278](https://github.com/SlyDucc/bruh/issues/278).

## Verified generation numbers

All rows share one configuration.
Population reads 256 genomes.
Each world holds 16 agents.
Four seeds run 400 steps each.
Each step runs 4 physics ticks.
Grid size reads 32 by 16 by 32 cells.

Elites read 32 and mutation size reads 0.05.
Three generations enter each timed mean.
File `device` fields read `cuda:0`.
Plasticity stays on in each run.

| Source file | Compile eval | Compile evolve | Mean generation | World steps per second | Projected 600 generations |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `matter_gate5_audit_fix.json` | 16.3 s | 5.4 s | 4.27 s | 5,998 | 42.7 minutes |
| `matter_gate5_solids_rate1.json` | 17.7 s | 5.8 s | 4.94 s | 5,187 | 49.4 minutes |
| `matter_gate5_solids_rate1_uint8_rerun.json` | 17.6 s | 5.7 s | 5.36 s | 4,775 | 53.6 minutes |

The source files are in the [results archive](https://github.com/SlyDucc/bruh/tree/aaebe895828195e8bbaa5b15289045745421bada/experiments/results) at commit `aaebe89`.
Each row rounds the JSON values to three figures.
The 20 minute bar from [ADR 0012](../adr/0012-material-world.md) frames the projection.

Each file records `meets_bar_on_this_device` as false.
Each projection excludes compile time.
Compile adds about 22 to 24 seconds once per process.

Gate 5 records compile cost with no verdict.

## Where generation time goes

Evaluation dominates each generation.
Mutation and elite selection cost near 0.0025 seconds.
Mean evolve time stays under 0.003 seconds per generation.

In the three earlier runs, mean generation time ranges from 4.27 to 5.36 seconds.
Mutation stays under one tenth of one percent.
Physics, senses, brains, and actions share the rest.

These three files record whole generations.
The fluid solver comparison also measures individual movement calls.

The rate schedule cuts pass runs by design.
Rates read `(1, 1, 2, 2, 2, 2, 8, 2, 8)` in pass order.
Move and support run on each tick.
React, heat, fire, charge, and fields run every second tick.
Life and moisture run every eighth tick.
Eight ticks need 38 pass runs under the schedule.

Eight ticks need 72 pass runs with all rates at 1.
Schedule arithmetic gives the 38 and 72 counts.
Runs differ in cost per pass.
Run counts alone do not predict time shares.

## Fluid solver comparison

At [commit 9591aea](https://github.com/SlyDucc/bruh/commit/9591aea5ba987e7f0aee0de1cdf511c0f9ec7ec6),
the [ADR 0020](../adr/0020-fluid-flow.md) face solver took **4.57 times as long per generation** as block movement.
Peak device memory rose by 36%.
Block movement remains the default.

Both runs used the same Gate 5 configuration on one RTX 5070 Ti Laptop GPU.
Each process ran one warmup generation and timed five more.
The projections exclude warmup.
The 20-minute target in ADR 0012 applies to an RTX 5080.
These measurements leave that hardware target open.

| Solver and source | Mean generation | World steps/s | Peak device memory | Projected 600 generations |
| :--- | ---: | ---: | ---: | ---: |
| [Block](https://github.com/SlyDucc/bruh/blob/aaebe895828195e8bbaa5b15289045745421bada/experiments/results/matter_gate5_9591aea_block.json) | 2.18 s | 11,765 | 691 MiB | 21.8 min |
| [Face](https://github.com/SlyDucc/bruh/blob/aaebe895828195e8bbaa5b15289045745421bada/experiments/results/matter_gate5_9591aea_face.json) | 9.96 s | 2,572 | 939 MiB | 99.6 min |

CUDA reported a timer delay during the face run.
Gate 5 uses a host timer and waits for device work to finish.
Treat small timing differences with caution.

### Which operations cost the most?

A [separate measurement](https://github.com/SlyDucc/bruh/blob/aaebe895828195e8bbaa5b15289045745421bada/experiments/results/flow_components_9591aea.csv) used the same 64 initial worlds.
Each call started from the same cells.
The test timed 48 calls per variant across all eight block phases.
It shuffled the order within each round and waited for each call to finish.

The median movement call took 5.74 ms for face physics and 1.45 ms for block physics.
The table gives the median time difference between paired calls with and without each operation.

| Operation omitted from the face solver | Median time saved per batch |
| :--- | ---: |
| 16 pressure iterations | 2.47 ms |
| Reset affected faces and rebuild column pressure | 1.22 ms |
| Choose transport paths | 1.03 ms |
| Vertical counterflow | 0.37 ms |
| Powder movement | 0.11 ms |
| Gas diffusion | 0.09 ms |

Pressure iterations gave the largest difference.
Each omission changes the compiled program and can change the physics.
Do not add the differences or interpret them as shares of generation time.

The face JSON also records three phase-zero movement times.
Gate 5 adds pressure iterations first and paths second.
The separate test omits one operation at a time from the full solver.

### What changed in the simulation?

The [movement tests](../../tests/python/matter/fluids/test_flow.py) check the face solver at 0.125 m and 0.25 m.
An isolated drop stays still on a level floor.
An elevated reservoir drives water through a shallow horizontal channel.
A filled U-shaped pipe settles with the two surfaces at most one cell apart.

The [scripted comparison in PR 214](https://github.com/SlyDucc/bruh/pull/214) preceded the horizontal channel fix.
It used 16 matched seeds.
The irrigation agent never dug the berm with either solver.

| Earlier scripted result | Block | Face |
| :--- | ---: | ---: |
| Completed irrigation runs | 0/16 | 0/16 |
| Reactive forager mean food | 35.00 | 35.00 |
| Wait near water mean food | 17.50 | 15.00 |
| Adaptive mean food after the change in chemistry | 26.25 | 26.25 |
| Fixed mean food after the change in chemistry | 15.00 | 15.00 |

These tasks leave the effect on evolved behavior open.
Repeat them on the same revision before comparing agents.

### Repeat the measurements

Run each command in sequence with the CUDA environment active.
The [component script](../../experiments/benchmarks/flow_components.py) prints CSV output.

```bash
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
.venv/bin/python experiments/gates/gate5_speed.py --gens 5 --pop 256 --agents-per-world 16 --elites 32 --steps 400 \
  --physics-ticks 4 --out block.json
.venv/bin/python experiments/gates/gate5_speed.py --gens 5 --pop 256 --agents-per-world 16 --elites 32 --steps 400 \
  --physics-ticks 4 --fluid-flow --out face.json
.venv/bin/python experiments/benchmarks/flow_components.py > components.csv
```

## Host copies stall the device

A device-to-host copy waits for device work.
Frequent small copies serialize a rollout.
Training rollouts keep the loop on the device.
`run_steps` returns final state and last metrics.
One copy per rollout ends the timed region.
Gate 5 timing reads device-side generation time.

Viewer rendering needs host state each frame.
The sandbox batches fields into one copy tuple.
Encoding runs outside the step lock.
Stale publishes lose to newer publishes.
Sequence numbers guard the stored snapshot.

## The sandbox runner: threads and preemption

`SandboxSimulation` steps the world on a background thread.
Edits apply synchronously under a step lock.
Step and tick commands queue for the loop thread.
The loop thread never holds the lock during encoding.
Capture snapshots inputs under the lock.
Publish encodes the capture outside the lock.

A sequence guard keeps the newest snapshot only.
Paused worlds with no living agents skip brain work.
Physics-only steps never compile brain graphs.
Brain graphs compile lazily on first spawn.
Warmup compiles one physics tick in background.
Warmup never blocks edits or status reads.

Physics ticks check for waiting edits between ticks.
Progress commits at each preemption point.
A waiting edit applies to ticks already done.
Scene resets abort stale steps at yield points.
Aborted steps publish nothing.
The newer scene snapshot stands.

Brain function caches key on kind and brain type.
One physics graph serves each pass config and shape.
Tick counts never enter the cache key.
Multi-tick runs loop the one-tick graph.

## Memory caps and the compile cache

Sandbox GPU runs cap memory at fraction 0.20.
`viewer/device.py` sets `XLA_PYTHON_CLIENT_MEM_FRACTION`.
A value from the environment stays untouched.
GPU self-selection needs free memory and low util.

Free memory must cover 3000 MB at minimum.
Free memory must also cover 20 percent of the card plus 1024 MB.

Util must stay at or under 20 percent.
Failed probes fall back to CPU.
For rules and flags, read the [physics sandbox guide](../how-to/use-the-physics-sandbox.md).

The viewer sets a persistent compile cache.
Default cache path reads `.cache/jax` in the repo root.
Fallback path reads `~/.cache/enn-jax`.
Repeat starts reuse kernels from disk.

Minimum compile time and entry size save each compile.
`ENN_NO_JAX_CACHE=1` turns the cache off.

Cache hits cut restart compile cost only.
Cache state never changes step results.

## Status note, 2026-12-12

Exact step-speed tables join later.
Batched-eval tables join later.
This document cites Gate 5 generation files until then.
CPU compile bars stay unchecked in committed files.

## Related decisions

- [ADR 0012: material world](../adr/0012-material-world.md)
- [Physics sandbox guide](../how-to/use-the-physics-sandbox.md)
