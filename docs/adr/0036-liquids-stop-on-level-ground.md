---
type: ADR
title: "0036: liquids stop on level ground"
description: "Lets a liquid in block movement go sideways only toward a drop that is near, so that puddles and pools come to rest."
status: proposed
tags:
  - environment
  - matter
  - physics
generated:
  by: human+agent
  at: "2026-12-25T06:30:00Z"
stale_after: "2027-06-25"
sources:
  - id: design-issue
    title: "Design issue 395: ADR 0036: liquids stop on level ground"
    resource: https://github.com/SlyDucc/bruh/issues/395
---

# ADR 0036: Liquids stop on level ground

- **Status:** Proposed
- **Implementation:** Complete in `matter/physics/move.py`. `tests/python/matter/physics/test_liquids_settle.py` checks the rules.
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

Keep block movement as the default, and change two rules.

1. **A liquid goes sideways only toward a drop.** A drop is a cell at the same height that is lighter than the liquid and has a lighter cell below it.
   The liquid must reach the drop through cells that are lighter than the liquid. It takes a shortest path.
2. **The search stops after 8 cells.** `DROP_REACH` sets this limit. A liquid with no drop in reach stays in its place.
3. **Swaps between two gas cells go last in each tick.** Liquids and powders move first.

The rules apply to each liquid in the catalog and name no material.
The spread chance of the liquid still sets its speed.

## Alternatives considered

- **Make the face solver the default:** It also levels water through pipes, but it is much slower.
- **Decrease the spread chance of water:** The same motion continues at a lower speed.
- **Stop the search after 4 cells:** This costs less, but a wall of water 8 cells high kept a difference of 5 cells. With 8 cells the difference was 2.
- **Keep the order of the gas swaps:** With rule 1 alone, the wall of water did not fall in 800 ticks.

## Consequences

### Positive

- Puddles and pools come to rest. Agents can learn where water is.
- A wall of water levels out sooner than before.

### Negative and risks

- A wide pool can keep steps one cell high on its surface.
- A thin layer of water on a floor does not drain fully through an opening. Only water within 8 cells of the drop flows out.
- Water still does not level through a pipe, and it still leaks between solid cells that touch only at an edge.
- The search adds work to each tick. In the Stage 1 cost checks, a training step has 2.8% more GPU launches and 39% more CPU arithmetic. GPU time is not measured.
- Results change for the same seed, and fewer plants live away from the water, because stray water no longer wets the land.
  The table gives the plant cells after 4,000 ticks, as the sum of 8 worlds of 32 by 16 by 32 cells for each type.

  | World type | Before | After |
  | :--- | ---: | ---: |
  | Ecosystem | 258 | 185 |
  | Wetland | 1206 | 1244 |
  | Arid | 79 | 54 |
  | Forest | 703 | 437 |
  | Highlands | 140 | 92 |
