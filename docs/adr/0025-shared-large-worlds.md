---
type: ADR
title: "0025: shared large worlds at a fixed cell budget"
description: "Proposes larger worlds by merging the batch of small worlds into a few large shared worlds with the same total cell count."
status: accepted
tags:
  - architecture
  - matter
  - scenarios
  - performance
generated:
  by: human+agent
  at: "2026-12-16T15:00:00Z"
stale_after: "2027-06-16"
sources:
  - id: design-issue
    title: "Design issue 252: ADR 0025: shared large worlds at a fixed cell budget"
    resource: https://github.com/SlyDucc/bruh/issues/252
---

# ADR 0025: Shared large worlds at a fixed cell budget

- **Status:** Accepted
- **Implementation:** Partial. `apply_actions` no longer copies the grid for each body (pull request 246). Parallel action rounds match the sequential loop bit for bit (pull request 255). They are off by default behind `BodyConfig.parallel_actions`. The two GPU benchmarks have a flag for them, and shared-world validation (`--eval-mode shared`) uses them for 16 or more genomes. Not built: the medium and large layouts in the Stage 1 runner and the viewer replay (step 4), and the comparison of evolution results (step 5). Training keeps the default layout.
- **Date:** 2026-12-16
- **Changes:** Adds a world layout rule to [ADR 0012](0012-material-world.md), section 11.
  Builds on [ADR 0019](0019-physics-work-scheduling.md) and on the patchwork worlds of [ADR 0024](0024-environment-types-and-extended-worlds.md).
- **Discussion:** [Issue 252](https://github.com/SlyDucc/bruh/issues/252)

## Context

The design discussion is in [issue 252](https://github.com/SlyDucc/bruh/issues/252).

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
- Action resolution does not fit a world with many bodies yet.
  `apply_actions` copied five full cell fields for each body, so its cost followed the body count multiplied by the cell count.
  [Pull request 246](https://github.com/SlyDucc/bruh/pull/246) deletes that copy with the same output.
  The loop still runs one iteration for each body.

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

1. **World content scales with the area.** A large layout uses a `patchwork` world from ADR 0024, so that each region has its own food and features.
   Spawns spread across the biomes in equal shares, and each genome starts in a different biome in each seed.
   No genome then gains from its start region.
2. **One world for each evaluation seed.** In the large layout, each of the four seeds is one world that holds one body for each genome.
   The fitness of a genome stays the mean over the seeds.
3. **No agent code does work of the order of cells multiplied by bodies.** One full-grid operation for each step is acceptable, such as the flow refresh after the body loop.
   A full-grid operation for each body is not.
4. **Action resolution runs in rounds.** Bodies whose footprints cannot overlap resolve in one parallel round.
   A body waits for each conflicting body that is earlier in the drawn order.
   The result equals the result of the sequential loop for the same order, and the sequential loop stays as the reference.
5. **Physics stays on the full grid.** Each cell gets each update. ADR 0019 remains the only way to skip physics work.

### Requirements for bit-exact rounds

Two bodies conflict at a floor distance of 7 cells or less. The notes give the derivation.
At that distance, the notes estimate a mean of 9 and a sampled maximum of 11 rounds for 256 spread bodies.
Bodies in groups of 8 gave a mean of 21 and a sampled maximum of 31.
These numbers are not limits: a crowd of 50 bodies at one site needs about 50 rounds.
With 16 bodies in a world, rounds give little gain.

A round-based version must meet these conditions to equal the loop bit for bit.

- Each round reads the cells first and then writes each field with a single scatter.
  Bodies in one round never share a cell, so the scatter has no duplicate index.
- The three sound adds of a step (move, dig, and signal) stay three separate scatters in that order.
  Two bodies in one round never share a sound bin, because the conflict distance includes the bin width.
  The order of duplicate indices in one scatter-add is not defined on a GPU, and the low-precision sums depend on the order.
- The round count varies, so the rounds run in a `while_loop`.
  Under `vmap`, the loop runs until the slowest world finishes, and each world pays for the largest crowd in the batch.

### Order of work

Each step is one pull request with its own measurement.

1. Delete the full-grid copy for each body in `apply_actions` (rule 3). Pull request 246 does this.
2. Run Gate 5 on a GPU for the medium and large layouts.
   Record the generation time, the peak memory, and the time of `apply_actions`.
   [Issue 252](https://github.com/SlyDucc/bruh/issues/252) gives the GPU results for the sequential loop.
   The separate action measurement cannot show the share of time in the full generation.
3. Add round-based action resolution (rule 4) next to the sequential loop, if step 2 shows that the loop is a large part of a generation.
   Test it bit for bit against the loop on spread bodies, crowded bodies, bodies that share a dig site, and bodies that share a sound bin.
4. Add the layout to the Stage 1 runner and the viewer replay, with the run manifest recording it.
5. Compare evolution results between layouts before any default changes.
   Use a control with the same content: the default layout on small worlds that each hold one region of the same patchwork biomes.
   Without that control, a difference in results can come from the patchwork content and not from the layout.

Accept a layout for training only when its Gate 5 generation time is close to the default layout time.
The pull request for step 2 proposes the allowed difference from the measured run variation.

### Action benchmark

The default path resolves one body at a time.
Set `BodyConfig.parallel_actions` to `True` to run rounds.
Both `experiments/gates/gate5_speed.py` and `experiments/benchmarks/world_size_components.py` accept `--parallel-actions`.
The test in `tests/python/matter/agents/test_action_rounds.py` compares the outputs of both paths byte for byte.

### More floor for each body

This decision keeps 64 floor columns for each body.
More floor for each body needs a lower cost for each cell, and only ADR 0019 gives that without a change to the physics.
ADR 0019 is weak today. Its only implemented part is sparse movement, and movement is about 21% of a generation.
The measured gain is 13% at 48 by 24 by 48 and nothing at the default size.
A real gain in floor for each body needs the same work for the other passes, and those passes have less idle work to skip.
Larger worlds help in one respect: the idle share of movement blocks rises from 58% to 77% between the two measured sizes.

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
- The approach matches the closest published work, which found that complex behavior appears more reliably in larger shared worlds.

### Negative and risks

- The body density stays the same, so the mean competition for food does not change.
  The change is in the mix: 256 genomes share one world and not 16, and bodies can crowd the best regions.
  The fitness of a genome then depends on more of the population, and crowds raise the round count.
- Stage pass bars and results from the default layout do not carry over to a shared layout. Each stage needs new baselines there.
- Experiments on signals between the bodies of one group do not carry over. A group of 16 in its own world becomes 256 bodies of mixed genomes.
- A body needs more steps to use the space. Episode time grows in proportion to the step count.
- Round-based resolution is a rewrite of a central function. The bit-exact test against the loop limits the risk.
- The GPU measurements use the Gate 5 demo worlds. The cost on patchwork worlds can differ.
- Each layout compiles its own graph, and a run on a CPU is slow for large grids because of the movement pass.
