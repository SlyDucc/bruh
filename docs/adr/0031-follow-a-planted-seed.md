---
type: ADR
title: "0031: follow a planted seed that moves"
description: "Credits a Stage 3 sprout to the seed that the agent placed, also when water moves the seed before it sprouts."
status: accepted
tags:
  - architecture
  - evolution
generated:
  by: human+agent
  at: "2026-12-23T02:00:00Z"
stale_after: "2027-06-23"
sources:
  - id: design-issue
    title: "Design issue 374: ADR 0031: follow a planted seed that moves in Stage 3"
    resource: https://github.com/SlyDucc/bruh/issues/374
---

# ADR 0031: Follow a planted seed that moves

- **Status:** Accepted
- **Implementation:** Complete. `stage3_flags` in `scenarios/tasks/stage3.py` follows the seed.
- **Date:** 2026-12-23
- **Changes:** Amends rule 4 of [ADR 0018](0018-domain-boundaries-and-value-types.md). The other parts of that rule stay the same.
- **Discussion:** [Issue 374](https://github.com/SlyDucc/bruh/issues/374)

## Context

Discuss this decision in [issue 374](https://github.com/SlyDucc/bruh/issues/374).

[ADR 0018](0018-domain-boundaries-and-value-types.md) credits a sprout only in the cell where the agent placed the seed.
A seed is lighter than water, and it needs about 50 steps on damp soil to sprout.
Water usually moves the seed before that time.
The checker then forgets the seed, and a complete chain gets no credit.

A scripted agent ran in 64 Stage 3 worlds for 500 steps.

| Result | Worlds |
| :--- | ---: |
| Dug the berm and flooded the terrace | 63 |
| Placed a seed | 52 |
| The placed seed sprouted in any cell | 29 |
| The placed seed sprouted in the same cell | 2 |

The Stage 3 pass needs a verified chain in at least half of the worlds.
With the same-cell rule, good agents fail for a reason that they do not control.

## Decision

Follow the placed seed while it is the only loose seed in the world.
In the material catalog, only a seed can become a plant.
A plant that appears when the only loose seed goes is the sprout of that seed.

- Start to follow a seed when a placement counts and no other loose seed exists.
- Credit the sprout when the followed seed goes and the number of plants increases in the same step.
- Forget the seed when it goes without a new plant. An agent can eat it or pick it up, or it can grow too old.
- Forget the seed when the age of the only loose seed falls. A loose seed never gets younger, so a new seed took its place in the same step.
- Forget the seed when a second loose seed exists, because the source of a new plant is then unknown.

A placement still needs an earlier dig, a flooded terrace, and a target cell on the terrace.

## Alternatives considered

- **Keep the same-cell rule:** It is simple, but it rejects 27 of the 29 real chains in the table.
- **Credit each new plant after a placement:** It also credits a plant from a seed that the agent did not place.
- **Give each seed an identity in the world state:** It is exact with many seeds, but each world then carries a field for one task.

## Consequences

### Positive

- The checker credits the complete chain, not the chance that water leaves the seed in its cell.
- The rollout carries one flag for each world in place of a grid mask.

### Negative and risks

- New `chain_verified` scores do not compare directly with earlier runs, and the pass result and the saved best checkpoint can change. Food and fitness do not change.
- The rule depends on the catalog. Review it if a material other than a seed can become a plant.
- The rule gives no credit when a second seed exists before the first sprout. The same-cell rule could give credit there. The Stage 3 world starts with one seed.
