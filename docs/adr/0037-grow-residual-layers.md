---
type: ADR
title: "0037: Evolve hidden layers at a cost"
description: "Tests one extra layer against a sibling after training fitness improves and levels off."
status: proposed
tags:
  - architecture
  - evolution
generated:
  by: human+agent
  at: "2026-12-27T08:20:00Z"
sources:
  - id: original-design
    title: "Design issue 451"
    resource: https://github.com/SlyDucc/bruh/issues/451
  - id: design-issue
    title: "Design issue 455"
    resource: https://github.com/SlyDucc/bruh/issues/455
stale_after: "2027-06-27"
---

# ADR 0037: Evolve hidden layers at a cost

- **Status:** Proposed
- **Date:** 2026-12-27

## Context

[Issue 451](https://github.com/SlyDucc/bruh/issues/451) proposed adding two layers at each increase in width.
[Issue 455](https://github.com/SlyDucc/bruh/issues/455) covers the growing brain.
The growth requests came in this order.

`its should always be enabled, and there should be some sort of mechanism allowing brains to increase layers at a cost`

`wait then expanding only needs one indentity matrix`

`brains shouldnt add layers until a certain fitness`

`figure out when it really needs an extra layer vs more training can be done`

If all genomes have the same depth, a uniform cost leaves their order unchanged.
Memory use alone tells little about the benefit of a deeper brain.

## Decision

Check memory use in every stage that trains the growing brain.
When at least 80% of genomes use at least 90% of their slots for 10 consecutive generations, increase capacity by 50%.
Keep each genome's depth unchanged.

### When to try a layer

Divide the population's training `fitness_mean` into nonoverlapping blocks of 64 generations by default.
Use fitness before ranking. In Stage 1 memory selection, use `layer_fitness_mean` from the scores before ranking.
These scores include survival only when the agent eats, as in [ADR 0026](0026-selection-under-noisy-fitness.md).
Keep the first complete block as the baseline.

For each block, compute the mean and standard error (SE).
Divide the sample standard deviation by the square root of the block size to get the SE.
Combine two errors as `hypot(SE1, SE2)`.

Consider a layer trial only at a block boundary where all three checks pass.

1. Each of the last three complete blocks beats the baseline mean by more than three combined standard errors.
2. The first and last means of those three blocks differ by at most one combined standard error.
3. The latest `mean + SE` reaches or exceeds the highest `mean - 2 * SE` across all complete blocks.

The first check looks for sustained gains. The other checks look for a plateau near the best performance so far.
The earliest trial follows 256 generations at the defaults.
The parent's own training fitness must exceed `baseline_mean + 3 * hypot(baseline_SE, latest_SE)`.

### Which child to keep

By default, each child of an eligible parent has a 2% chance to propose a layer.
Test at most one proposal per qualifying block.
Start the extra layer with an identity matrix and a closed gate so it preserves its input before mutation.
Mutation can open the gate in the same child.
Make a sibling by dropping only the extra layer from the mutated child. Both siblings keep the same ordinary mutations.

Compare the siblings in the same slot with the same peers on two extra batches of training worlds.
Keep the deeper sibling only if it beats the other after cost on both batches.
The winner still competes with the population for an elite slot on the regular training worlds.
Reset progress when the deeper child earns that slot or memory expands.
If the last carrier of a layer loses selection, release its storage when breeding the next batch.
Deletion can drop one layer but keeps the [first hidden layer](0038-project-observations-and-state.md).

### How to charge for depth

Store each genome's depth in `layer_count`. Reserve space in the batch for the deepest genome.
Before parent selection, subtract a cost for each layer beyond the first, even if its gate stays closed.
Exclude unused batch capacity. For memory selection, subtract the cost from the lower confidence bound.
Keep validation and holdout scores in the original task units.

## Alternatives considered

- Tying depth to memory growth alone prevents a child from trading extra computation for better performance.
- Applying `tanh` to an identity matrix product changes the parent's values before mutation.
- Extra recurrent steps change the timing of feedback and learning.

## Consequences

### Positive

- At equal task scores, selection favors shallower genomes. Better scores can justify extra layers.
- New layers add no recurrent state or Hebbian updates.

### Negative and risks

- A single deep genome can increase storage and computation for the batch.
- Moving outputs during memory growth can change which noise samples they receive.
- Generations share ancestors. The standard errors guide trial timing and give no guarantee that training has stalled.
- A trial tests the immediate gain on two batches. Further training could still improve either sibling.
- Review the window, thresholds, mutation rates, and cost when runs show later gains and trial costs.
