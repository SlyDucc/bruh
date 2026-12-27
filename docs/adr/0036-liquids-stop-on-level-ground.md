---
type: ADR
title: "0036: liquids stop on level ground"
description: "Lets a liquid in block movement go sideways only toward a drop that is near, so that puddles and pools come to rest."
status: accepted
tags:
  - environment
  - matter
  - physics
generated:
  by: human+agent
  at: "2026-12-26T18:10:00Z"
stale_after: "2027-06-25"
sources:
  - id: design-issue
    title: "Design issue 395: ADR 0036: liquids stop on level ground"
    resource: https://github.com/SlyDucc/bruh/issues/395
---

# ADR 0036: Liquids stop on level ground

- **Status:** Accepted
- **Implementation:** [Sim][move] applies the rules.
  The [movement test][test] checks drops at 8 and 9 cells.
- **Date:** 2026-12-25
- **Changes:** Revises the sideways rule for liquids in section 3 of [ADR 0012](0012-material-world.md). The face solver of [ADR 0020](0020-fluid-flow.md) does not change.
- **Discussion:** [Issue 395](https://github.com/SlyDucc/bruh/issues/395)

## Context

Block movement is the default for liquids.
A liquid changes places with a lighter neighbor to either side on a random draw. It needs no slope.
A puddle on a level floor thus breaks up and moves for as long as the world runs.
[ADR 0020](0020-fluid-flow.md) describes this problem. Its face solver settles, but one Gate 5 generation took 4.57 times as long, so it is off by default.

A second effect also holds water in the wrong place.
Two gas cells change places when the upper one is cooler. The floor is warmer than the sky, so this occurs on most ticks.
A cell moves at most once in each tick. The moving air thus holds back the water beside it, and a wall of water can stand for hundreds of ticks.

## Decision

Keep block movement as the default, and change these rules.

1. **A liquid goes sideways only toward a drop.** A drop is a cell at the same height that is lighter than the liquid and has a lighter cell below it.
   The liquid must reach the drop through cells that are lighter than the liquid. It takes a shortest path.
2. **The search stops after 8 cells.** `kDropReach` sets this limit. A liquid with no drop in reach stays in its place.
3. **Liquids move before gases in each tick.** Cells that sink go first, then liquids slide and spread.
   Warm air rises next, then powders slide, and gases mix last. Rising air thus still holds back powders, as before.

The rules apply to each liquid in the catalog and name no material.
The spread chance of the liquid still sets its speed.

## Alternatives considered

- **Make the face solver the default:** It also levels water through pipes, but it is much slower.
- **Decrease the spread chance of water:** The same motion continues at a lower speed.
- **Stop the search after 4 cells:** This costs less, but a wall of water 8 cells high kept a difference of 5 cells. With 8 cells the difference was 2.
- **Keep the order of the gas swaps:** With rule 1 alone, the wall of water did not fall in 800 ticks.
- **Let powders slide before warm air rises:** Heaps then slide more often. Ecosystem worlds kept 296 plant cells instead of 494.

## Consequences

### Positive

- Puddles and pools come to rest. Agents can learn where water is.
- A wall of water levels out sooner than before.

### Negative and risks

- A wide pool can keep steps one cell high on its surface.
- A thin layer of water on a floor does not drain fully through an opening. Only water within 8 cells of the drop flows out.
- Block movement does not level water through a pipe. Use the face solver for pressure.
  A diagonal slide in Sim needs an open route through cell faces.
  The [slide proof][slide] checks that a diagonal slide cannot cross a sealed corner.
- The search adds work to each tick. The original JAX cost checks counted 3.1% more GPU launches
  and 39% more CPU arithmetic per Stage 1 training step.
  With 4 ticks per step, the GPU launch count rose by 10.0%.
  These checks did not measure GPU time.
- Results change for the same seed, and fewer plants live away from the water. Stray water used to wet the land, and settled water does not.
  The table gives the plant cells after 4,000 ticks, as the sum of 16 worlds of 32 by 16 by 32 cells for each type.

  | World type | Before | After |
  | :--- | ---: | ---: |
  | Ecosystem | 527 | 494 |
  | Wetland | 2330 | 2001 |
  | Arid | 163 | 114 |
  | Forest | 1262 | 781 |
  | Highlands | 304 | 210 |

[move]: https://github.com/SlyDucc/sim/blob/63b000dd401230ba61ed76153a5c4862b27ea3b7/src/movement/movement.h
[test]: https://github.com/SlyDucc/sim/blob/63b000dd401230ba61ed76153a5c4862b27ea3b7/tests/movement/movement_test.cpp
[slide]: https://github.com/SlyDucc/sim/blob/63b000dd401230ba61ed76153a5c4862b27ea3b7/tests/movement/slide_proof.cpp
