---
type: ADR
title: "0038: Project observations and state into one hidden layer"
description: "Places a 256-neuron hidden layer between the growing brain's inputs and its plastic readout."
status: proposed
tags:
  - architecture
  - learning
generated:
  by: human+agent
  at: "2026-12-29T05:30:00Z"
sources:
  - id: design-issue
    title: "Design issue 455"
    resource: https://github.com/SlyDucc/bruh/issues/455
stale_after: "2027-06-27"
---

# ADR 0038: Project observations and state into one hidden layer

- **Status:** Proposed
- **Date:** 2026-12-27

## Context

[Issue 455](https://github.com/SlyDucc/bruh/issues/455) asks for 128 neurons per hidden layer.
The request for the starting depth was `keep one hidden layer`.
The later request for the width was `expand hidden layers to 256`.
In the direct recurrent layout, each memory slot adds both a row and a column to the plastic matrix.
The number of weights grows quadratically with memory capacity.

## Decision

Start a new growing brain with one hidden layer of 256 neurons.
Join 124 local inputs, the previous 64 memory values, and the previous 13 action outputs.
Append 96 [camera values](../explanation/agent-loop-and-learning.md#forward-camera).
Mask inactive memory slots. Compute `h = tanh(input_w @ inputs + input_bias)` with an evolved 256 × 297 matrix.
Count only the square hidden matrices that follow this projection.

Each [hidden layer](0037-grow-residual-layers.md) transforms these features before the readout.
It uses a 256 × 256 matrix `W` and a scalar gate `g` to compute `h = (1 - g) * h + g * tanh(W @ h)`.
Start a fresh brain with random hidden weights and `g = 1`.
When adding a layer to an existing brain, use an identity matrix with `g = 0` to preserve its features.

Use a plastic 77 × 256 matrix to drive the next memory values and action outputs.
By default, start with 16 active connections to the outputs and no active memory slots.
In this mode, keep the hidden layer fixed during a life. The readout and retina can learn at each step.
The optional [plastic layers](../explanation/agent-loop-and-learning.md#plastic-layers)
let a growing brain learn the projection and hidden weights during a life.

Save the feature width in `GROW_PROJECTION_WIDTH`. Keep each checkpoint at its saved width.
Checkpoints without this field keep the direct recurrent layout.
In Stages 1 and 2, use `--direct-readout` to start a new brain with that layout.
Use `--hidden-layers 0` to keep the projection and skip the square hidden matrices.
Comparison brains keep their own layouts.

## Alternatives considered

- A direct recurrent path alongside the projection keeps the quadratic cost.
- Learning at the projection would move plasticity away from the neurons with hormone receptors.

## Consequences

### Positive

- One more sense adds 256 projection weights. One more memory slot adds 256 projection and 256 readout weights.
- Extra hidden layers keep the same shape when the senses or memory change.

### Negative and risks

- The dense projection adds work even when the readout has few active connections.
- The projection can discard useful information. Review its width after comparing scores and runtime at other widths.
