---
type: ADR
title: "0025: shared large worlds at a fixed cell budget"
description: "Proposes larger worlds by merging the batch of small worlds into a few large shared worlds with the same total cell count."
status: proposed
tags:
  - architecture
  - matter
  - scenarios
  - performance
generated:
  by: human+agent
  at: "2026-12-16T15:00:00Z"
stale_after: "2027-06-16"
---

# ADR 0025: Shared large worlds at a fixed cell budget

- **Status:** Proposed
- **Date:** 2026-12-16
- **Changes:** Adds a world layout rule to [ADR 0012](0012-material-world.md), section 11.
  Builds on [ADR 0019](0019-physics-work-scheduling.md) and on the patchwork worlds of [pull request 242](https://github.com/SlyDucc/bruh/pull/242).

## Context

After agents learn to forage, the default world is too small to ask more of them.
The interior floor is 30 by 30 columns, and a body can cross it in 30 of its 400 steps.
A world holds one pond and one wood cluster, so a body never needs to travel, remember a route, or choose a region.

A larger grid with the same batch costs too much.
Work that scales with the cell count dominates a generation: a grid with 3.4 times the cells takes 3.9 times as long on the GPU.
A 128 by 16 by 128 grid would cost about 16 times the default.
The [research notes](../reports/2026-12-16-larger-environments.md) give the measurements and the survey of other projects.

Two facts from those notes shape the decision.

- The simulation pays for only 64 floor columns for each body today.
  A method that simulates a region near each body needs more columns than that, so it costs more than the full grid.
- One generation already simulates 1,048,576 cells: 64 worlds of 16,384 cells each.
  A single 256 by 16 by 256 world has the same cell count.
  The batch spends the budget on walls between small worlds.

## Decision

Give agents a larger world by merging small worlds, not by adding cells.
A layout keeps the total cell count and the total body count of the default layout.
Only the number of worlds changes.

| Layout | Worlds | Bodies for each world | Interior floor | Steps to cross | Total cells |
| :--- | ---: | ---: | :--- | ---: | ---: |
| Default | 64 | 16 | 30 by 30 | 30 | 1,048,576 |
| Medium | 16 | 64 | 62 by 62 | 62 | 1,048,576 |
| Large | 4 | 256 | 126 by 126 | 126 | 1,048,576 |

The layout is opt-in. The default layout, its results, and its tests stay bit-exact.

### Rules for a shared large world

1. **World content scales with the area.** A large layout uses a `patchwork` world from pull request 242, so that each region has its own food and features.
2. **One world for each evaluation seed.** In the large layout, each of the four seeds is one world that holds one body for each genome.
   The fitness of a genome stays the mean over the seeds.
3. **Agent code cost follows the body count only.** No part of sensing, action resolution, or body effects does work in proportion to the cell count for each step.
4. **Action resolution runs in rounds.** Bodies whose footprints cannot overlap resolve in one parallel round.
   A body waits for each conflicting body that is earlier in the drawn order.
   The result equals the result of the sequential loop for the same order, and the sequential loop stays as the reference.
   The notes estimate 5 to 7 rounds for 256 spread bodies and at most 26 for crowded bodies, against 256 loop iterations.
5. **Physics stays on the full grid.** Each cell gets each update. ADR 0019 remains the only way to skip physics work.

### Order of work

Each step is one pull request with its own measurement.

1. Run Gate 5 on a GPU for the medium and large layouts with the current code.
   Record the generation time, the peak memory, and the time of `apply_actions`.
   This step needs flags only, and it shows how much of the cost in rules 3 and 4 is real on a GPU.
2. Delete the work in the action path that follows the cell count (rule 3).
3. Add round-based action resolution (rule 4) next to the sequential loop.
   Test it bit for bit against the loop on spread bodies, crowded bodies, and bodies that share a dig site.
4. Add the layout to the Stage 1 runner and the viewer replay, with the run manifest recording it.
5. Compare evolution results between the default layout and a shared layout before any default changes.

Accept a layout for training only when its Gate 5 generation time is close to the default layout time.
The pull request for step 1 proposes the allowed difference from the measured run variation.

### More floor for each body

This decision keeps 64 floor columns for each body.
More floor for each body needs a lower cost for each cell, and only ADR 0019 gives that without a change to the physics.
Larger worlds help that work: the idle share of movement blocks rises from 58% to 77% between the two measured sizes.

## Alternatives considered

- **Larger grid, same batch.** The cost grows with the cell count: 4 times at 64 wide and 16 times at 128 wide.
- **Simulate only chunks near bodies, as Minecraft does.** Each body needs its chunk and the ring around it.
  With chunks of 8 by 8 columns, that is 576 columns against 64 today.
  The method gains only when a world has more than about nine times the floor for each body, and frozen regions change the physics for the same seed.
  It also breaks conservation where matter crosses into a frozen chunk.
- **Streamed worlds with seeded chunk generation.** One window cannot follow 16 bodies that spread out.
  The world builders run in NumPy on the host, and the compiled step cannot call them.
- **Coarse or slow simulation for far regions.** At the current density no region is far from all bodies.
  The pass rates of ADR 0012 already slow the passes that allow it.
- **Toroidal wrap.** It deletes the walls at no cost but adds no new places, and the passes use the bedrock shell as the edge condition.
  It can return as a separate proposal for worlds with no edge.
- **A lower world.** Halving the height halves the cost, but it deletes the depth that digging and building use.
- **Doors between the small worlds.** The cell count equals that of a merged world, but matter, heat, and sound stop at each wall.

## Consequences

### Positive

- A body can travel four times as far in the large layout at the same physics cost.
- A patchwork world shows each genome several biomes in one life, which supports the transfer goal of ADR 0011.
- Round-based action resolution can also shorten the 16 sequential iterations of the default layout.
- The approach matches the closest published work, which found that complex behavior appears more reliably in larger shared worlds.

### Negative and risks

- More genomes share one world, so food competition is stronger and the fitness of one genome depends more on the others.
  Step 5 measures this before any default changes.
- A body needs more steps to use the space. Episode time grows in proportion to the step count.
- Round-based resolution is a rewrite of a central function. The bit-exact test against the loop limits the risk.
- The GPU cost of the shared layouts has no measurement yet. The new measurements come from a CPU.
- Each layout compiles its own graph, and a run on a CPU is slow for large grids because of the movement pass.
