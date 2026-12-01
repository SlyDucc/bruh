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
- All connections start masked, with weight zero. A connection becomes active only if the agent needs it, and each active connection costs energy. Activation can be an inherited trait, a lifetime plasticity process, or both.

JaxLife (`vendor/jaxlife`) is the starting point for the world:

- Each agent has an energy budget. It pays `LIFE_COST` each step and a cost for each action, gains energy from terrain, and dies at zero energy.
- Reproduction costs energy. The child receives the parent weights plus Gaussian noise (`MUTATION_STD`). Selection comes from survival and reproduction, not from a fitness function.
- All agents share one brain type (`LSTMBrain`): attention over nearby entities, terrain encoders, and an LSTM with hidden size `HSIZE`. Evolution changes weights only.
- Environment difficulty comes from fixed configuration values: map type, terrain energy and costs, weather speed, and bot count.
- JAX compiles each step for fixed array shapes, and `vmap` runs all agents with the same shapes.

The [papers reference](../reference/hebbian-global-signaling-papers.md) lists related work.

### Current leaning for the first experiment

These choices are not decisions yet:

- **World:** Food appears at random cells and stays until an agent eats it. Bots, hitting, messages, terrain changes, and weather are off.
- **Global signal:** `M(t)` is the change in agent energy from the previous step.
- **Weights:** All weights start at zero. The way to start activity from zero is still open (see the options).
- **Baseline:** JaxLife's evolved LSTM brain lives in the same world as the Hebbian agents.
  - Both kinds share one population and compete for the same agent slots. A child has the brain type of its parent, so survival and reproduction decide the share of each kind.
  - Both kinds see each other and interact through the same observations and actions.
  - The baseline pays only the normal JaxLife living costs. It pays no energy cost for its size.

### Stage 1 prototype

The code has a first Hebbian brain (`brains/hebbian.py`, brain type `hebbian`). It is a prototype to test the current leaning. It is not a decision.

- **Network:** 83 inputs (the food in the 9 by 9 view, the log energy, and a bias), 32 hidden neurons, and 4 outputs (`x_move`, `y_move`, `eat`, `reproduce`). There are no masks and no energy cost for size.
- **Weights:** The weights are in the agent state that JaxLife makes new at each birth. All weights start at zero in each life.
- **Genome:** Only the learning rule, about 190 values. Each neuron has the coefficients A, B, C, D, and E. Each layer has a learning rate, a trace decay, a weight decay, and a noise size.
- **Rule:** `e = trace * e + A post pre + B pre + C post + D + E noise pre`, and `w = clip((1 - decay) w + eta M(t) e)`. The E term is node perturbation.
- **Start from zero:** Each neuron adds noise to its input. The noise starts the activity, and the B, D, and E terms can change weights while all weights are zero. The noise is different for each neuron, so the hidden neurons do not stay identical.
- **Global signal:** `M(t) = tanh((dE - baseline) / 8)`, where `dE` is the energy change from the previous step and `baseline` is its running average.

Stages 2 to 4 (masks with an energy cost, masks that open during life, and new neurons) are not in the code.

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
- Bounds on the weights: clipping, normalization, decay, or Oja's term (`- post_j^2 * w_ij`, as in GHL).
- Competition between neurons in a layer: soft winner-take-all (as in GHL). Competition also makes neurons that start from zero become different.
- Eligibility traces: a decaying memory of `pre_i * post_j` for each synapse, so that a later energy change can reach the synapses that caused it.
- Start from zero weights: the `B`, `C`, and `D` terms, a few connections active at birth, or a short phase of spontaneous activity (LNDP). With one shared rule and zero weights, all hidden neurons stay identical.

### Global signal `M(t)`

- A modulator output of the network (Backpropamine).
- The change in agent energy, or another direct reward.
- A mix: the energy change is an input, and the network computes `M(t)`.
- More than one global signal, for example one for learning and one for growth.
- The GHL form: the update size comes from the local Hebbian term, and the global signal gives only the direction: `dw_ij = eta * sign(G_ij) * |Hebb_ij|`. GHL takes `G_ij` from backpropagation. With a scalar `M(t)`, this form becomes a reward-modulated Hebbian rule.
- A direction for each neuron without backpropagation:
  - **Several modulators with evolved receptors:** The network outputs K modulators. Each neuron has an evolved receptor vector in the genome that sets its response to each modulator.
  - **Random feedback learning signals (feedback alignment, DFA, e-prop):** An error or reward-prediction signal goes from the outputs to each hidden neuron through fixed random weights.

### Energy cost for size

- A cost for each active neuron, for each active synapse, or for each plasticity update.
- A cost for compute in each step.
- A one-time cost when the network grows, a cost in each step, or both.

### When the network grows

- Between generations, through mutation at reproduction.
- During the lifetime, through neurogenesis and structural plasticity (LNDP).
- Both.
- New neurons only, new synapses only, or both. Pruning of neurons and synapses.

### How a masked connection becomes active

- **Inherited:** The genome holds the mask at birth. Mutation switches entries on and off (as in NEAT).
- **During the lifetime:** Each inactive synapse collects a growth score, for example a running mean of `pre_i * post_j * M(t)`: the Hebbian term that the synapse would get if it existed. The synapse becomes active when the score passes a threshold `theta_grow` (a Hebbian form of RigL). An active weight starts at zero.
- **Pruning:** An active synapse whose weight stays near zero for a long time becomes inactive again (as in SET and RigL).
- **Evolved balance:** The genome holds `theta_grow`, the growth rate, and the pruning rule. A very high `theta_grow` gives inherited growth only. Evolution can then select between inherited and lifetime growth.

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
- With zero weights and one shared rule, hidden neurons stay identical and some may never become active.
- One scalar global signal assigns credit slowly, and more slowly as the network grows. Several modulators or random feedback signals can help.

## Next steps

1. Choose the options for a first small experiment.
2. Change the status to `proposed`, and write the chosen options as decisions.
