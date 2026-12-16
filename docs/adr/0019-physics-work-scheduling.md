---
type: ADR
title: "0019: reduce physics work in inactive regions"
description: "Measure physics costs and skip work only when a pass cannot change the result."
status: accepted
tags:
  - architecture
  - matter
  - performance
generated:
  by: human+agent
  at: "2026-12-14T22:03:00Z"
stale_after: "2027-06-14"
---

# ADR 0019: Reduce physics work in inactive regions

- **Status:** Accepted
- **Implementation:** Partial. Sparse movement for batched worlds (`sparse_move_batch` with a full-grid overflow fallback) passes the reference harness. It is opt-in through `move_capacity`, which defaults to `None` (full grid). Heat, charge, support, light, life, odor, sound, and fluid flow still run on the full grid.
- **Date:** 2026-12-14
- **Changes:** Revises the active chunk proposal in [ADR 0012, section 4](0012-material-world.md).

## Context

A still pond, a rock wall, and a fire can occupy the same world.
The fire changes each tick.
The wall can stay in place and still conduct heat.
A single activity flag for the whole wall cannot distinguish these cases.

The [performance model](../explanation/performance-model.md) reports 4.27 seconds per generation in one Gate 5 run.
Evaluation took 4.268 seconds, including physics, sensing, actions, and brain updates.
The log gives no time for individual passes.
Use those measurements to choose which passes to change.

That run used 64 worlds of 32 × 16 × 32 cells, 400 steps, and four ticks per step.
Doubling all three dimensions multiplies cell count by eight.
It leaves the number of agents unchanged.
Measure the resulting training time separately from the cost of the grid.

## Decision

Keep a full-grid implementation of each pass as the reference.
An optimization must give the same result for the same inputs on the same device.
Training and the sandbox use the same rules.
A time limit must never change which cells get a physics update.

### Locate the cost first

1. Record a warm Gate 5 generation with a device trace. Separate compilation from execution.
2. Measure physics, sensing, actions, brain updates, and evolution. Record overlapping work separately.
3. For each expensive pass, measure memory traffic, temporary storage, and the fraction of blocks that can stay idle.
4. Compare the following options on the same inputs. Start with the simplest change that addresses the measured cost.

| Observation | Change to test | Check |
| :--- | :--- | :--- |
| A pass reads the same arrays several times | Fuse local operations and reuse intermediate values | Compare memory traffic and peak device memory |
| Most blocks cannot change in a pass | Run that pass on active blocks only | Include selection, gather, and write costs |
| Static terrain needs repeated support checks | Cache support until a source or load path changes | Break a pillar across a region boundary |
| Most blocks change or selection costs more than the pass | Use the full grid | Compare complete generation times |

### Decide which work can stop

Group blocks into fixed-size regions.
For each pass, list every field it reads, its dependency range, and the events that can change its output.
Skip a region only if the pass would leave every output unchanged there.
Start with local movement in solid interiors.
Keep any pass with unknown dependencies on the full grid.

| Pass or event | Required behavior |
| :--- | :--- |
| Movement | Check incoming moves and all eight block offsets. A quiet phase alone proves nothing. |
| Fluid flow | Include pressure changes and residual motion from [ADR 0020](0020-fluid-flow.md). |
| Heat and charge | Check gradients across region faces, sources, and decay. |
| Support and light | Invalidate the full affected support path or column. Use the full grid if the range is unknown. |
| Life, fire, and reactions | Keep timers, aging, and possible random events active even when the previous draw failed. |
| Odor and sound | Track diffusion, decay, and agent signals on the coarse grid. |
| Edits and actions | Mark both ends of moves, changed cells, and dependent neighbors before the next affected pass. |

Rebuild activity data after a reset, scene load, or undo.
Preserve pass order, tick rates, and random draws.
Read each pass from a consistent snapshot.
Include adjacent inputs at region edges and assign each shifted block to one writer.
Never wrap across the shell.

### Bound the work without dropping updates

Build a fixed-capacity list of active block IDs on the device.
Include the world ID in each entry.
Keep each random draw tied to its original world, pass, tick, and grid position.
Use the reference random arrays until a cheaper method passes replay tests.

Pack work across the batch.
Use a scalar branch outside the per-world `vmap` to choose a fixed capacity or the full pass.
If the list overflows, run the full pass for that batch before any partial writes.
Never defer the extra blocks.
A mask over an already computed full grid saves no computation.

### Acceptance tests

- Compare all cell fields, agent observations, actions, and scores against the reference after each tick in short seeded runs.
- Cover empty terrain, a stable pool, a spreading fire, a broken dam, and dense activity.
- Exercise all eight phases, cross-region edits, random reactions, and mixed batches. Force overflow by one block.
- Repeat Gate 5 at 32 × 16 × 32 and a larger grid that fits. Keep population, steps, seeds, and physics rates fixed.
- Record device, grid, active fraction, fallback count, compile time, peak memory, and median time per generation across repeated warm runs.
- Use an optimized path only if it improves whole-generation time beyond run variation without a measurable slowdown on dense worlds.

## Alternatives considered

- **Update only the busiest regions.** A quiet region can miss a rare reaction or an incoming pressure change.
- **Reduce physics frequency for training.** Agents would learn different timing from the sandbox.
- **Replace all passes at once.** This makes errors and performance changes hard to isolate.

## Consequences

### Positive

Large quiet worlds can avoid unnecessary work.
The full-grid path gives a correctness check and handles busy worlds.

### Negative and risks

Region tables and boundary reads cost memory.
A single active world can force a batch to use the full grid.
Some passes can remain cheaper on the full grid even in a quiet world.
