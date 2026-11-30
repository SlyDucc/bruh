---
type: ADR
title: "0003: growing Hebbian agents in a growing environment"
description: "Records the first ideas and open options for Hebbian agents that grow, pay energy for their size, and live in an environment that gets harder."
status: draft
tags:
  - architecture
  - hebbian
  - neuromodulation
  - neurogenesis
  - curriculum
  - jaxlife
generated:
  by: human+agent
  at: "2026-11-30T00:00:00Z"
sources:
  - id: jaxlife
    title: "JaxLife (vendor/jaxlife, commit 28d97fe)"
    resource: https://github.com/luchris429/jaxlife
  - id: backpropamine
    title: "Backpropamine: training self-modifying neural networks with differentiable neuromodulated plasticity"
    resource: https://arxiv.org/abs/2002.10585
  - id: hebbian-random-networks
    title: "Meta-Learning through Hebbian Plasticity in Random Networks"
    resource: https://arxiv.org/abs/2007.02686
  - id: lndp
    title: "Evolving Self-Assembling Neural Networks: From Spontaneous Activity to Experience-Dependent Learning"
    resource: https://arxiv.org/abs/2406.09787
stale_after: "2027-05-30"
---

# ADR 0003: growing Hebbian agents in a growing environment

- **Status:** Draft. All options in this record are open. The record collects first ideas, not decisions.
- **Date:** 2026-11-30

## Context

The project starts from a few ideas:

- The environment becomes more complex as the agents learn.
- The agent networks become larger over time.
- A larger network costs more energy.
- The networks use Hebbian plasticity with a global signal, and possibly neurogenesis.

JaxLife (`vendor/jaxlife`) is the starting point for the world:

- Each agent has an energy budget. It pays `LIFE_COST` each step and a cost for each action, gains energy from terrain, and dies at zero energy.
- Reproduction costs energy. The child receives the parent weights plus Gaussian noise (`MUTATION_STD`). Selection comes from survival and reproduction, not from a fitness function.
- All agents share one brain type (`LSTMBrain`): attention over nearby entities, terrain encoders, and an LSTM with hidden size `HSIZE`. Evolution changes weights only.
- Environment difficulty comes from fixed configuration values: map type, terrain energy and costs, weather speed, and bot count.
- JAX compiles each step for fixed array shapes, and `vmap` runs all agents with the same shapes.

The [papers reference](../reference/hebbian-global-signaling-papers.md) lists related work.

## Options under consideration

### How much of JaxLife to keep

- Keep the world (terrain, energy, bots, reproduction) and replace only the agent brain.
- Change the world more, for example new resources or new actions.
- Build a new world and use JaxLife only as a reference.

### Network size in JAX

- **Masked network with a fixed maximum size (`N_MAX`):** Masks mark the active neurons and synapses. Shapes stay fixed, so `vmap` and `jit` work. Memory and compute scale with `N_MAX`, not with the active size.
- **A small set of size buckets:** Agents in each bucket share one shape. Growth moves an agent to a larger bucket.
- **True variable-size networks:** No wasted memory, but JAX cannot `vmap` different shapes.

### Plasticity rule

A common form is a three-factor rule:

```text
dw_ij = eta * M(t) * (A * pre_i * post_j + B * pre_i + C * post_j + D)
```

- Rule coefficients for each synapse (Najarro and Risi), for each neuron, for a small number of rule types, or one rule for all synapses.
- Plastic weights only, or fixed weights plus plastic weights (Backpropamine).
- Bounds on the weights: clipping, normalization, or decay.

### Global signal `M(t)`

- A modulator output of the network (Backpropamine).
- The change in agent energy, or another direct reward.
- A mix: the energy change is an input, and the network computes `M(t)`.
- More than one global signal, for example one for learning and one for growth.

### Energy cost for size

- A cost for each active neuron, for each active synapse, or for each plasticity update.
- A cost for compute in each step.
- A one-time cost when the network grows, a cost in each step, or both.

### When the network grows

- Between generations, through mutation at reproduction.
- During the lifetime, through neurogenesis and structural plasticity (LNDP).
- Both.
- New neurons only, new synapses only, or both. Pruning of neurons and synapses.

### How the environment gets harder

- From population performance, for example when the mean lifespan stays above a threshold.
- On a fixed schedule over time.
- Through the agents, which can already change terrain in JaxLife.
- The values to change: terrain energy, terrain costs, weather speed, bot count, map size, or new environment features.

### Metrics

- Difficulty level, active network size (mean and spread), mean energy, mean lifespan, and population size.

## Known risks

- A difficulty that goes up too fast can kill the population. JaxLife resets only when zero agents are alive (`ONLY_RESET_WHEN_NO_AGENTS`).
- If the size cost is too high, networks stay small. If the cost is too low, size has no effect.
- Hebbian weights without bounds can diverge.

## Next steps

1. Choose the options for a first small experiment.
2. Change the status to `proposed`, and write the chosen options as decisions.
