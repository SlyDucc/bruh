---
type: Reference
title: "Larger environments: research notes and cost measurements"
description: "Surveys how other projects scale worlds and measures what a larger grid costs in this repository."
status: active
tags: [matter, performance, environments]
generated:
  by: human+agent
  at: "2026-12-16T15:00:00Z"
sources:
  - id: components
    title: "Step components by grid size, CPU"
    resource: https://github.com/SlyDucc/bruh/blob/aaebe895828195e8bbaa5b15289045745421bada/experiments/results/world_size_components_cpu.json
  - id: rounds
    title: "Rounds needed for parallel action resolution"
    resource: https://github.com/SlyDucc/bruh/blob/aaebe895828195e8bbaa5b15289045745421bada/experiments/results/action_round_depth.json
stale_after: "2027-06-16"
---

# Larger environments: research notes and cost measurements

These notes support the proposed [ADR 0025](../adr/0025-shared-large-worlds.md).
The question is how to give agents a larger world without a larger compute cost.

## The space each body has today

Gate 5 runs 64 worlds of 32 by 16 by 32 cells with 16 bodies in each world.
The interior floor is 30 by 30 columns, which is 7.5 m on each side at 0.25 m for each cell.
A body that moves one cell for each step crosses the world in 30 of its 400 steps.

Each world has 1,024 floor columns for 16 bodies, so the simulation pays for 64 columns for each body.
That is an 8 by 8 column footprint, which is smaller than the 9 by 9 by 9 patch a body sees.

This number decides which methods can help.
A method that simulates only the region near each body must simulate more than 64 columns for each body to be correct.
It then costs more than the full grid does today.

## What a larger grid costs

### Committed GPU measurements

These numbers come from files in the [results archive](https://github.com/SlyDucc/bruh/tree/aaebe895828195e8bbaa5b15289045745421bada/experiments/results) at commit `aaebe89`. Each run used 64 worlds, 400 steps, and four ticks for each step.

| Measurement | 32 by 16 by 32 | 48 by 24 by 48 | Source |
| :--- | ---: | ---: | :--- |
| Cells for each world | 16,384 | 55,296 | — |
| Generation time, full movement | 2.34 s | 9.05 s | `matter_gate5_compare_32.json`, `matter_gate5_compare_48.json` |
| Movement time for each tick, all worlds | 0.31 ms | 1.22 ms | `move_speed_32.json`, `move_speed_48.json` |
| Movement share of a generation (1,600 ticks) | 21% | 22% | computed from the two earlier rows |
| Movement blocks that are provably idle | 58% | 77% | `matter_gate5_activity.json`, `matter_gate5_activity_large.json` |
| Generation time, sparse movement | 2.35 s | 7.91 s | the two compare files |

The cell count grows by 3.4 times and the generation time grows by 3.9 times.
Work that scales with the cell count therefore dominates a generation on the GPU.
Sparse movement from [ADR 0019](../adr/0019-physics-work-scheduling.md) saves 13% at the larger size and nothing at the default size.
Movement is the only pass that ADR 0019 work covers today, so about 21% of a generation is the most it can save now.

### New CPU measurements

The script [`world_size_components.py`](../../experiments/benchmarks/world_size_components.py) times each part of a step as one compiled call.
The [results](https://github.com/SlyDucc/bruh/blob/aaebe895828195e8bbaa5b15289045745421bada/experiments/results/world_size_components_cpu.json) come from a 4-core CPU with no GPU.
Use them for the scaling of each part, not for absolute speed.
Each value is the median time in milliseconds for one call over all worlds.
The code under test is `main` before [pull request 246](https://github.com/SlyDucc/bruh/pull/246).

| Worlds, grid, bodies for each world | Seven passes, one step | Senses | Brains | `apply_actions` | Burial and body effects |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 4 worlds, 32 by 16 by 32, 16 bodies | 16 | 2.8 | 2.0 | 0.7 | 0.3 |
| 4 worlds, 64 by 16 by 64, 16 bodies | 54 | 3.4 | 2.8 | 2.7 | 0.3 |
| 4 worlds, 128 by 16 by 128, 16 bodies | 202 | 2.4 | 2.0 | 14.0 | 0.3 |
| 4 worlds, 64 by 16 by 64, 64 bodies | 49 | 12.3 | 9.7 | 9.0 | 0.3 |
| 1 world, 128 by 16 by 128, 256 bodies | 64 | 10.7 | 7.2 | 36.1 | 0.3 |

The pass column is the `passes_one_step` value of the script.
It adds the seven passes other than movement, each multiplied by its runs in one step of four ticks under the default rates.

The measurements show four facts.

- Physics follows the cell count. The pass time grows 12 times when the cell count grows 16 times, and it is the largest part at each size.
- Senses, brains, burial, and body effects do not follow the cell count. Senses and brains follow the body count.
- `apply_actions` follows the body count multiplied by the cell count.
  With 16 bodies, its time grows 21 times from the smallest grid to the largest grid.
- The last two rows hold the same 262,144 cells and the same 256 bodies.
  Physics, senses, and brains cost about the same in both layouts.
  `apply_actions` costs 4 times as much in the single world.

The cause of the `apply_actions` cost is a full copy of five cell fields for each body in the loop.
`_interact_scatter` wrote the target cell and the cell beyond it with two chained scatters for each of `material`, `temp`, `burn`, `age`, and `charge`.
The compiler cannot do that in place inside the loop, so each body copies each grid.
Pull request 246 replaces the two scatters with one and gives the same output.
In the timing of that pull request, one call for 4 worlds of 128 by 16 by 128 went from 22.6 ms to 3.0 ms.
That timing is a separate run on the same CPU with other action inputs, so its first number differs from the 14.0 ms in the table.
After that change, the loop still runs one iteration for each body, which matters more on a GPU than on a CPU.

One [movement call](https://github.com/SlyDucc/bruh/blob/aaebe895828195e8bbaa5b15289045745421bada/experiments/results/world_size_move_cpu.json) over 4 worlds of 32 by 16 by 32 takes 4.7 seconds on this CPU.
Each other pass takes about 1 to 2 ms.
The committed GPU time for 64 worlds is 0.31 ms, so this cost is a CPU compile artifact and not a property of the pass.
It slows CPU tests of larger grids, and it needs its own issue.

### Rounds for parallel action resolution

`apply_actions` resolves bodies one at a time in a drawn order.
A later body then sees the work of an earlier body on a shared site.
Two bodies that are far apart cannot affect each other, so they can resolve at the same time with the same result.
The script [`action_round_depth.py`](../../experiments/benchmarks/action_round_depth.py) counts the rounds this needs.

It treats two bodies as a conflict when their floor distance is at most 7 cells.
A body can move one cell, aim one cell from there, and push matter one cell more, so it reads and writes up to 3 cells from its start.
Two such footprints meet at a distance of 6.
Sound adds one more cell: sound bins are 2 cells wide, and the low-precision sums in one bin depend on the order of the adds.

| Floor, bodies | Sequential iterations | Rounds, uniform layout (mean, max) | Rounds, groups of 8 at one site (mean, max) |
| :--- | ---: | ---: | ---: |
| 30 by 30, 16 | 16 | 5.1, 7 | 10.6, 16 |
| 62 by 62, 64 | 64 | 7.8, 10 | 17.1, 24 |
| 126 by 126, 256 | 256 | 8.9, 11 | 21.0, 31 |
| 254 by 254, 1,024 | 1,024 | 10.0, 12 | 26.7, 40 |

These numbers are samples and not limits.
The round count is at least the size of the largest crowd in which each body conflicts with each other body.
Fifty bodies at one food site need about 50 rounds.
In the default layout of 16 bodies, rounds save little: 5 to 16 rounds replace 16 iterations.
The gain comes with many bodies in one world, where about 9 to 31 rounds replace 256 iterations.

## How other projects scale worlds

| Project | Method | Fit for this repository |
| :--- | :--- | :--- |
| [Craftax](https://arxiv.org/abs/2402.16801) | Fixed arrays with a local view of 9 by 11 tiles. Creatures spawn near the player, with a fixed maximum count that is always simulated and masked. The map itself has no physics. | The fixed-capacity pattern fits JAX. A static map is free to enlarge, but this world updates each cell. |
| [Large-scale JAX ecosystem study](https://arxiv.org/abs/2510.18221) | One dense shared grid from 64 by 64 to 1,024 by 1,024 cells, with 128 to 32,768 agents that each see a 7 by 7 patch. The population scales with the area. | The closest match. The paper reports that complex behavior appears more reliably at larger scales, and it uses no sparse method. |
| [JaxLife](https://arxiv.org/abs/2409.00853) | One shared terrain grid for all agents, with local views. | Same pattern: many agents share one world. |
| Minecraft ([chunk levels](https://minecraft.fandom.com/wiki/Chunk)) | Chunks of 16 by 16 columns. Only chunks inside the simulation distance of a player run game logic, and farther chunks stay frozen or unloaded. | Works when players are few and the world is almost empty. Here each body pays for only 64 columns, so a ring of chunks near each body costs more than the full grid. Frozen chunks also change the physics. |
| Noita ([technical summary](https://80.lv/articles/noita-a-game-based-on-falling-sand-simulation/)) | Chunks of 64 by 64 cells with a dirty rectangle, so that only changed cells update. Four update rounds in a checker pattern let threads work without locks. | The dirty rectangle is the idea in ADR 0019. The checker rounds are the idea behind parallel action resolution. |

Three other methods came from the survey.

- **Streamed or endless worlds.** A window follows the agent and new terrain comes from a seeded function.
  This fits one agent for each world. Sixteen bodies that spread out do not fit one window.
  The world builders here also run in NumPy on the host, so they cannot run inside the compiled step.
- **Coarse simulation for far regions.** At 64 columns for each body, no region is far from all bodies.
  The pass rates of ADR 0012 already run slow processes less often.
- **Toroidal wrap.** A wrap deletes the walls at no cost, but it adds no new places.
  The passes also use the bedrock shell to stop a shifted read at the grid edge.
