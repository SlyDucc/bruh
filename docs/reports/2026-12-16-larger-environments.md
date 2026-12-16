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
    resource: experiments/results/world_size_components_cpu.json
  - id: rounds
    title: "Rounds needed for parallel action resolution"
    resource: experiments/results/action_round_depth.json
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

These numbers come from files in `experiments/results/`. Each run used 64 worlds, 400 steps, and four ticks for each step.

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

### New CPU measurements

The script [`world_size_components.py`](../../experiments/gates/world_size_components.py) times each part of a step as one compiled call.
The [results](../../experiments/results/world_size_components_cpu.json) come from a 4-core CPU with no GPU.
Use them for the scaling of each part, not for absolute speed.
Each value is the median time in milliseconds for one call over all worlds.

| Worlds, grid, bodies for each world | Seven passes, weighted for one step | Senses | Brains | Actions and body effects |
| :--- | ---: | ---: | ---: | ---: |
| 4 worlds, 32 by 16 by 32, 16 bodies | 20 | 2.8 | 2.1 | 0.9 |
| 4 worlds, 64 by 16 by 64, 16 bodies | 45 | 3.9 | 2.3 | 3.1 |
| 4 worlds, 128 by 16 by 128, 16 bodies | 225 | 3.2 | 2.0 | 14.8 |
| 4 worlds, 64 by 16 by 64, 64 bodies | 48 | 7.6 | 7.0 | 11.9 |
| 1 world, 128 by 16 by 128, 256 bodies | 54 | 10.7 | 8.4 | 44.1 |

The pass column adds the seven passes other than movement, each multiplied by its runs in one step of four ticks under the default rates.

The measurements show four facts.

- Physics follows the cell count. The pass time grows 11 times when the cell count grows 16 times, and it is the largest part at each size.
- Senses and brains do not follow the cell count. They follow the body count only.
- Action resolution has a part that follows the cell count. With 16 bodies, its time grows 16 times from the smallest grid to the largest grid.
  The cause is a guess: `apply_actions` compares the full material grid after the body loop, and the loop carries the full cell state.
- The last two rows hold the same 262,144 cells and the same 256 bodies.
  Physics, senses, and brains cost about the same in both layouts.
  Action resolution costs 3.7 times as much in the single world.
  `apply_actions` runs one loop iteration for each body in a world.

On this CPU, one movement call over 4 worlds of 32 by 16 by 32 takes 3.6 seconds, and each other pass takes about 1 to 2 ms.
The committed GPU time for 64 worlds is 0.31 ms, so this cost is a CPU compile artifact and not a property of the pass.
It slows CPU tests of larger grids, and it needs its own issue.

### Rounds for parallel action resolution

`apply_actions` resolves bodies one at a time in a drawn order.
A later body then sees the work of an earlier body on a shared site.
Two bodies that are far apart cannot affect each other, so they can resolve at the same time with the same result.
The script [`action_round_depth.py`](../../experiments/gates/action_round_depth.py) counts the rounds this needs.
It treats two bodies as a conflict when their floor distance is at most 4 cells. The exact reach in the code needs a check.

| Floor, bodies | Sequential iterations | Rounds, uniform layout (mean, max) | Rounds, groups of 8 at one site (mean, max) |
| :--- | ---: | ---: | ---: |
| 30 by 30, 16 | 16 | 3.4, 4 | 8.4, 15 |
| 62 by 62, 64 | 64 | 4.6, 6 | 11.4, 15 |
| 126 by 126, 256 | 256 | 5.4, 7 | 14.9, 22 |
| 254 by 254, 1,024 | 1,024 | 6.5, 9 | 17.2, 26 |

The round count stays near the local crowd size. It does not grow with the body count of the world.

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
