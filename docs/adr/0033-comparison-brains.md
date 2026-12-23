---
type: ADR
title: "0033: other brains as comparisons"
description: "Lets a stage evolve a GRU, LSTM, transformer, or GRU with a reward memory beside the default growing brain, under equal conditions."
status: proposed
tags:
  - architecture
  - evolution
generated:
  by: human+agent
  at: "2026-12-23T05:00:00Z"
stale_after: "2027-06-23"
sources:
  - id: design-issue
    title: "Design issue 379: ADR 0033: allow other brains as comparisons in every stage"
    resource: https://github.com/SlyDucc/bruh/issues/379
---

# ADR 0033: Other brains as comparisons

- **Status:** Proposed
- **Date:** 2026-12-23
- **Changes:** Amends rules 1 and 3 of [ADR 0013](0013-matter-evolution-curriculum.md) for runs that ask for another brain. The rules stay the same for `GrowingBrain`.

## Context

Discuss this decision in [issue 379](https://github.com/SlyDucc/bruh/issues/379).

[ADR 0013](0013-matter-evolution-curriculum.md) lets only `GrowingBrain` evolve.
A low score can then come from the brain, the search, or the task, and no run can tell them apart.
A brain with fixed weights shows whether plastic weights help at all.

## Decision

A stage can evolve another brain when the run asks for it with `--architecture`.
`GrowingBrain` stays the default.

| Name | Core | What can change in life |
| :--- | :--- | :--- |
| `growing` | Evolved wiring | Weights and activity |
| `gru` | 16 gated recurrent units | Activity |
| `gru_memory` | The same units | Activity, and one plastic vector that predicts reward |
| `lstm` | 12 long short-term memory units | Activity |
| `transformer` | One block of width 24 | The record of the last 256 steps |

- Every brain reads the same `BrainObs` and returns the same action logits.
- The new brains get the learning signal and the last action as inputs, because fixed weights cannot use a separate learning signal.
- No brain gets a material name, a scripted action, or a gradient. Evolution sets all weights.
- The new brains start with nearly equal genome sizes. A comparison reports the size of each brain.
- The learning-off control of a new brain clears its carried activity on each step and stops memory writes. Inherited weights and exploration noise stay.
- A comparison uses the same settings, code, and seeds for each brain. The script `experiments/analysis/compare_brains.py` refuses other sets of runs.

## Alternatives considered

- **Keep one brain:** It keeps the code small, but no result can show what plastic weights add.
- **Give the new brains the growing genome format:** One mutation then serves all brains, but gates and attention do not fit into one matrix of neurons.
- **Match the units and not the genome size:** Published agents do this, but an LSTM then has a third more numbers to evolve than a GRU.

## Consequences

### Positive

- The same command compares brains in each stage.
- `gru` and `gru_memory` differ only in the plastic vector, so their difference measures that one part.

### Negative and risks

- The learning-off control also removes short-term memory that does not depend on reward. It can overstate how much a new brain learns.
- The growing brain starts with few connections and adds more. The new brains start with all of them.
- The transformer cannot see past 256 steps, and one color pair in Stage 2 lasts about 500 steps.
- Growth options, sparse synapses, and genome input upgrades work only for the growing brain.
