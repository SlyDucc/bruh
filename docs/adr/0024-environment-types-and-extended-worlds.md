---
type: ADR
title: "0024: environment types and extended worlds"
description: "Proposes named, seeded environment types for Stage 1 worlds, a per-seed mix of types, and patchwork worlds for large grids."
status: accepted
tags:
  - architecture
  - scenarios
generated:
  by: human+agent
  at: "2026-12-16T00:00:00Z"
stale_after: "2027-06-16"
---

# ADR 0024: Environment types and extended worlds

- **Status:** Accepted
- **Implementation:** Complete. `scenarios/environments/` holds the six types. Stage 1 has `--environment`, `--region-side`, `--region-biomes`, and `--spawn`. The default stays `ecosystem` with `spread` spawns.
- **Date:** 2026-12-16
- **Changes:** Adds to the Stage 1 world choice in [ADR 0013](0013-matter-evolution-curriculum.md). Keeps the ecosystem builder of [ADR 0012](0012-material-world.md), section 11.

## Context

Stage 1 trains every genome on one world generator, `build_ecosystem_cells`.
Each seed gives a different map, but every map has the same parts.
Each map has one pond, one wood cluster, one fire pocket, and plants near the pond.
A brain can learn the rule "food is near the one pond" and stop there.
Level 4 of ADR 0011 asks for zero-shot transfer to unseen maps, and one layout type cannot test that.

The ecosystem builder clips its feature counts.
For example, it places at most 16 plant columns.
A larger grid gives the same feature count on a larger floor, so food gets sparser as the grid grows.
A larger grid does not give a larger world with more places to explore.

## Decision

Add the package `scenarios/environments/`.
It holds named environment types.
Each type is a function `(grid, chem, seed) -> Cells` with the same contract as `build_ecosystem_cells`.
The bedrock shell stays intact, and the result is deterministic for each seed.
The world has food and room for spawns (`tests/python/scenarios/test_environments.py`).

The first types are:

| Type | World |
| :--- | :--- |
| `ecosystem` | The existing builder, unchanged |
| `wetland` | Low flat ground, many shallow ponds, clay banks, and dense plants at the water |
| `arid` | Sand dunes and rock outcrops, with most food at one small oasis |
| `forest` | Rolling soil under dense wood trunks, with undergrowth and fruit near the trunks |
| `highlands` | Steep rock terraces under thin soil, a level lake in the low ground, and food on high ground |
| `patchwork` | An extended world: the grid splits into regions of about 16 by 16 cells, and each region gets a seeded biome |

A shared `Canvas` holds the heightfield and the surface placement helpers, so each biome stays short.

Stage 1 gets the flag `--environment`.
The value is one type or a comma list.
World seed `s` uses entry `s mod n` of the list, so one generation can train on several types, and a type repeated in the list gets more weight.
The default is `ecosystem`, so existing runs and replays stay bit-exact.
The run manifest records the flag with the other arguments, and the viewer replay rebuilds the same world from it.
The physics sandbox shows each new type as a preset.

For extended worlds, use `patchwork` on a larger grid, for example `--grid 64 16 64`.
Each region uses its own biome at region size, so food and features scale with the area.
The flag `--region-side` sets the region width, and `--region-biomes` limits the biomes that regions draw from.

Stage 1 also gets the flag `--spawn`.
The default `spread` keeps the existing even placement.
The value `cluster` starts the agents of a world together, at an anchor cell drawn from the world seed.
On a large world, agents must then travel to reach other regions.

## Alternatives considered

- **Parameters on the ecosystem builder:** a pond count and a food density on one builder.
  This makes one large builder with many branches, and it changes the RNG sequence that the ecosystem golden test fixes.
- **Biome blending with noise:** smooth transitions between biomes in one heightfield.
  This gives better-looking borders, but every biome must then share one placement pass.
  Region tiling keeps each biome a separate function that a test can check alone.
- **Open-ended or streamed worlds:** worlds that grow or load new chunks while agents move.
  The JAX world state has a fixed shape, so this needs a change to `Cells` and to every pass.
  Larger fixed grids with patchwork regions give most of the benefit with no change to the physics.

## Consequences

- Stage 1 can train on a mix of types and report one score.
  The Stage 1 pass bar still compares with a random agent on the same eval seeds, so the bar stays fair for each mix.
- Biome borders in a patchwork world can be ledges higher than one cell.
  A body must dig, build, or find another route there.
- The world gates of ADR 0012 (conservation, activity, recovery, and cycles) ran only on `ecosystem`.
  The new types have no gate results yet. Run `experiments/gates/gates.py` on a type before it becomes a Stage 1 default.
- Memory and step time grow with the cell count.
  A 64 by 16 by 64 world has four times the cells of the default 32 by 16 by 32 world.
  Keep population and seed counts in the GPU budget of ADR 0012, section 11.
- A held-out type gives a transfer test: train on a mix, then evaluate on a type that is not in the mix.
- Other stages build task worlds of their own and do not read `--environment`.
