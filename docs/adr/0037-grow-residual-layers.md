---
type: ADR
title: "0037: Grow two residual layers with each increase in width"
description: "Starts the growing brain with two residual layers and adds two each time Stage 2 increases its width."
status: proposed
tags:
  - architecture
  - evolution
generated:
  by: human+agent
  at: "2026-12-27T06:08:00Z"
sources:
  - id: design-issue
    title: "Design issue 451"
    resource: https://github.com/SlyDucc/bruh/issues/451
stale_after: "2027-06-27"
---

# ADR 0037: Grow two residual layers with each increase in width

- **Status:** Proposed
- **Date:** 2026-12-27

## Context

[Issue 451](https://github.com/SlyDucc/bruh/issues/451) records the original question
`could two indentity matrices be added once the brain gets big enough`.
The follow-up request was `also default to 2 layers so it can stay even`.

More hidden slots give the brain more values to remember.
The goal is to let evolution add transformations within one decision without changing how often the brain learns.

## Decision

Start new growing brains in matter mode with two residual layers by default.
Keep explicit layer counts. Load checkpoints that predate residual layers with zero layers.
In Stage 2 lifetime runs, append two layers each time `--auto-grow` widens the growing brain.
Keep the same occupancy threshold and patience.

Each new layer has its own identity matrix `W` and a scalar gate `g` that starts at zero.
Apply `h = h + g * tanh(W @ h)` to the recurrent drive in layer order.
Mask inactive slots between layers. Then apply hormone gain, bias, exploration noise, and the final `tanh`.

Gaussian mutation can change both the matrix and the gate. Crossover takes both from the same parent for each layer.
When width grows, keep each old gate and all weights between existing nodes.
Keep the hidden indices fixed. Move the output rows and columns together in each old matrix.
Give new slots an identity block and zero connections to and from old slots.

## Alternatives considered

- Adding width alone keeps the same number of transformations per decision.
- Applying `tanh` to an identity matrix product changes the parent's values before mutation.
- Extra recurrent steps change the timing of feedback and learning.

## Consequences

### Positive

- At fixed width, a new layer passes its input through unchanged until its gate changes.
- The layers add no recurrent state or Hebbian updates.

### Negative and risks

- Even with sparse synapses, each layer adds a dense matrix per genome and a matrix-vector product per decision.
- A width change can change which noise samples reach the outputs.
- The effect on learning is unknown. Review the choice of two layers when runs compare different depths at equal width.
