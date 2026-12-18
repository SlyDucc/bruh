---
type: ADR
title: "0028: energy costs for turning and eating"
description: "Adds small energy costs to the turn action and to each eat choice, so that selection can prefer steady steering and selective eating."
status: accepted
tags:
  - architecture
  - matter
generated:
  by: human+agent
  at: "2026-12-18T08:00:00Z"
stale_after: "2027-06-18"
sources:
  - id: design-issue
    title: "Design issue 296: ADR 0028: energy costs for turning and eating"
    resource: https://github.com/SlyDucc/bruh/issues/296
  - id: report
    title: "Stage 1 report: eight agents, 1,000 generations"
    resource: https://github.com/SlyDucc/bruh/pull/289
---

# ADR 0028: Energy costs for turning and eating

- **Status:** Accepted
- **Implementation:** Complete (pull request 293). `BodyConfig.turn_cost` is 0.05 and `BodyConfig.eat_cost` is 0.1.
- **Date:** 2026-12-18
- **Changes:** Amends the body costs of [ADR 0022](0022-survival-costs.md) and [ADR 0012](0012-material-world.md).
- **Discussion:** [Issue 296](https://github.com/SlyDucc/bruh/issues/296)

## Context

Discuss this decision in [issue 296](https://github.com/SlyDucc/bruh/issues/296).

[ADR 0022](0022-survival-costs.md) sets the body costs.
Each step costs 0.25 energy for life and 0.35 for a move.
Dig, push and signal actions also cost energy.

A turn costs nothing. An `eat` choice costs nothing, also when the target is not food.

The action logs of a 1,000-generation Stage 1 run ([pull request 289](https://github.com/SlyDucc/bruh/pull/289)) give these rates.

| Action | Share of alive steps |
| :--- | ---: |
| Forward logit | 93.8% to 97.8% |
| Turn logit | 71.6% to 81.3% |
| `eat` choice | 89.1% to 93.3% |

An `eat` output on each step is never worse than `none`.
A turn on each step has no cost.
Selection cannot prefer selective eating or steady steering when these behaviors give the same energy.

## Decision

Add two fields to `BodyConfig`:

| Field | Default | Charge |
| :--- | ---: | :--- |
| `turn_cost` | 0.05 | A living body changes its facing. |
| `eat_cost` | 0.1 | A living body chooses `eat`, also when the target is empty, not food, or occupied. |

Both costs go into the expected step cost, the same as the move, dig, push and signal costs.
The reward on steps without starvation does not change.
Energy and survival include the new costs.
`BodyConfig(turn_cost=0.0, eat_cost=0.0)` gives the energy of earlier runs.

The other costs of [ADR 0022](0022-survival-costs.md) do not change.

## Alternatives considered

- **Charge only a missed `eat`:** Agents can still output `eat` on each step next to food. The cost also needs the outcome of the action.
- **Larger costs:** Both costs stay well under the life cost of 0.25. They make a difference between behaviors but change survival only a little.
- **No cost, change selection only ([ADR 0026](0026-selection-under-noisy-fitness.md)):** Selection cannot prefer a behavior that has the same energy result.

## Consequences

### Positive

- Selection can prefer agents that eat only at food and turn only when necessary.
- The two costs are fields of `BodyConfig`, so a run can set them to zero.

### Negative and risks

- The default energy of each stage changes. New scores do not compare directly with earlier results.
- Saved brains that output `eat` on each step starve sooner in replay.
- The action rates came from runs with slow plant growth at one physics tick.
  Measure the rates again after a change to the pass rates, and review the costs if early deaths prevent learning.
