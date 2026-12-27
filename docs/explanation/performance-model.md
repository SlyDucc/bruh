---
type: Explanation
title: "Performance model"
description: "Explains PyTorch and Sim measurement boundaries, Gate 5 timing, and historical solver results."
status: active
tags:
  - performance
  - pytorch
  - sim
generated:
  by: human+agent
  at: "2026-12-27T00:00:00Z"
stale_after: "2027-06-27"
---

# Performance model

## What a world step costs

A world step reads sensors, applies the brain, chooses commands, and runs Sim.
The sensor and environment calls operate on whole batches of worlds.
PyTorch applies the brains over the combined world and agent dimensions.
The tensors stay on the selected device until code needs a value on the host.
For example, reading a CUDA tensor with `.item()` waits for the work that produced its value.

On CUDA, a rollout uses `torch.compile` to combine operations in the growing brain.
The first call for a new configuration can spend time compiling kernels.
The [latency tests](../../tests/python/matter/world/test_step_speed_gpu.py) time the rollout after warmup.
They compare it with repeated calls to `step_world`, which runs the brain in eager mode.
The tests also compare the resulting metrics and brain state on the benchmark worlds.
For the support and physics checks, a CUDA graph replays a loop of 50 dependent calls.

The [pass schedule](../reference/config-and-presets.md#step-passes-and-rates) controls how often Sim runs each pass.
The default schedule calls 38 passes in eight ticks. Running all nine passes on every tick would call 72.
Passes have different costs, so those counts alone cannot predict elapsed time.

## Why viewer timings differ

The sandbox runs the world in a background thread and lets waiting edits run before the next physics call.
If a reset replaces the scene during an edit, the runner discards the unfinished step.
The runner captures a snapshot under the step lock, then releases the lock before encoding the frame.
A sequence number prevents an older snapshot from replacing a newer one.
When several steps share a frame, only the last step needs a new image of the world.
The other steps still produce metrics.

## What the checks measure

The [CPU checks](../../tests/python/performance/) count PyTorch tensor allocations and reported floating-point operations.
They measure peak live tensor memory for a full Stage 1 batch and check how action cost scales.
The timing report gives the median and range of five samples after warmup for actions, ticks, and steps.
After each timed call, the check compares its result with the warmup output.

PyTorch cannot see the arithmetic inside native Sim kernels.
A tick that runs entirely in Sim can report zero floating-point operations.
A change in PyTorch can also affect the counts.
The [GPU check](../../tests/python/performance/check_stage1_gpu.py) uses the PyTorch profiler on a CUDA device.

The [native benchmark](../../experiments/benchmarks/sim_physics.py) measures elapsed time for repeated inputs.
[Gate 5](../how-to/profile-world-step-speed.md#time-evolution-generations-with-gate-5) measures full generations.
Each timed generation includes the population update.
Gate 5 uses the median generation time for throughput and the mean for its projection.
On CUDA, `peak_bytes` reports peak tensor memory that the PyTorch allocator tracks.

## Historical results

The measurements that follow predate the PyTorch port.
They document the comparisons in [ADR 0019](../adr/0019-physics-work-scheduling.md)
and [ADR 0020](../adr/0020-fluid-flow.md).
See [How to profile world step speed](../how-to/profile-world-step-speed.md) for current commands.

### Gate 5 generations

Each run used 256 genomes, 16 agents per world, and four seeds.
Each world had 32 by 16 by 32 cells and ran for 400 steps of four physics ticks each.
The runs used 32 elites, mutation size 0.05, and plasticity.
The mean covers three generations on `cuda:0`.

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

In these three runs, mutation and elite selection took about 0.0025 seconds per generation.
Evaluation took the rest of the measured time.

### Fluid solver comparison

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

#### Which operations cost the most?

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

#### What changed in the simulation?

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

## Related decisions

- [ADR 0012: material world](../adr/0012-material-world.md)
- [Physics sandbox guide](../how-to/use-the-physics-sandbox.md)
