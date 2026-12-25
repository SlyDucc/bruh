---
type: ADR
title: "0033: other brains as comparisons"
description: "Lets a stage evolve a GRU, LSTM, transformer, or GRU with a reward memory beside the default growing brain, under equal conditions."
status: accepted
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

- **Status:** Accepted
- **Implementation:** Complete. See `brains/registry.py` and `brains/sequence/`.
- **Date:** 2026-12-23
- **Changes:** Amends rules 1 and 3 of [ADR 0013](0013-matter-evolution-curriculum.md) for runs that ask for another brain. The rules stay the same for `GrowingBrain`.

## Context

Discuss this decision in [issue 379](https://github.com/SlyDucc/bruh/issues/379).

[ADR 0013](0013-matter-evolution-curriculum.md) lets only `GrowingBrain` evolve.
A low score can then come from the brain, the search, or the task, and no run can tell them apart.
A brain with fixed weights that can also keep a reward for later gives the plastic weights something to beat.

## Decision

A stage can evolve another brain when the run asks for it with `--architecture`, or starts from a genome of that brain.
`GrowingBrain` stays the default.
Other brains are only for comparison within a stage.
The curriculum still goes on from `GrowingBrain` genomes, and only a new ADR can let another brain take its place.

| Name | Core | What can change in life |
| :--- | :--- | :--- |
| `growing` | Evolved wiring | Weights and activity |
| `gru` | 16 gated recurrent units | Activity |
| `gru_memory` | The same units | Activity, and one plastic vector that predicts reward |
| `lstm` | 12 long short-term memory units | Activity |
| `transformer` | One block of width 24 | The record of the last 256 steps |

- Every brain reads the same `BrainObs` and returns the same action logits.
- The new brains get the learning signal and the last action as inputs, because fixed weights cannot use a separate learning signal.
- The learning signal and the memory prediction enter at full strength. The 110 cell inputs would otherwise hide them.
- The gates of the GRU and LSTM start with a spread of times, from 2 to 200 steps. Evolution can change each one.
- No brain gets a material name, a scripted action, or a gradient. Evolution sets all weights.
- The new brains start with nearly equal genome sizes. A comparison reports the size of each brain.
- The learning-off control of a new brain clears its carried activity on each step and stops memory writes. Inherited weights and exploration noise stay. A second control of `gru_memory` stops only the memory writes.
- A comparison uses the same settings, code, and seeds for each brain. The script `experiments/analysis/compare_brains.py` refuses runs that differ in one of these or used uncommitted code.

## Alternatives considered

- **Keep one brain:** It keeps the code small, but no result can show what plastic weights add.
- **Give the new brains the growing genome format:** One mutation then serves all brains, but gates and attention do not fit into one matrix of neurons.
- **Match the units and not the genome size:** Published agents do this, but an LSTM then has a third more numbers to evolve than a GRU.

## Consequences

### Positive

- The same command compares brains in each stage.
- `gru` and `gru_memory` have the same design apart from the plastic vector. The memory control shows how much a `gru_memory` genome uses that vector.

### Negative and risks

- The learning-off control also removes short-term memory that does not depend on reward. It can overstate how much a new brain learns.
- The growing brain starts with few connections and adds more. The new brains start with all of them.
- Equal seeds give `gru` and `gru_memory` different starting weights, so only means over several seeds compare them.
- The reward memory credits the cell in front of the body before it moves. The credit is right for an agent that stands still and aims straight, and often wrong for one that walks.
- One mutation moves the actions of the transformer further than those of the other brains.
- The transformer cannot see past 256 steps, and one color pair in Stage 2 lasts about 500 steps.
- Growth options, sparse synapses, and genome input upgrades work only for the growing brain.
