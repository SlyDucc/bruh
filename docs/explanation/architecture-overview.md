---
type: Explanation
title: "Architecture overview"
description: "Describes the main parts of Evolutionary Neural Networks and how they connect."
status: active
tags:
  - architecture
generated:
  by: human+agent
  at: "2026-12-08T00:00:00Z"
stale_after: "2027-06-08"
---

# Architecture overview

Agents live in a world that the JaxLife simulator runs (`vendor/jaxlife`, with the patches in `patches/`).
Each agent has a brain that learns during its life with a local Hebbian rule and a global reward signal.
Evolution changes the learning rules, the wiring, and the starting weights.
All parts use JAX with fixed array shapes, so one `vmap` and `jit` call steps all agents together.

```text
genome --(birth)--> brain carry (weights, traces, masks, hormones)
   ^                     | each step: observe, act, learn with local rules
   |                     v
selection <-- fitness (food or children) <-- world (JaxLife or arena)
```

## Main parts

| Part | Folder | Responsibility |
| :--- | :--- | :--- |
| Brains | `src/evolutionary_neural_networks/brains/` | Agent brains: the growing Hebbian brain, baselines, reference brains, and the mixed population. |
| World | `src/evolutionary_neural_networks/world/` | World configuration, food rules, and the step function on top of JaxLife. |
| Trainer | `src/evolutionary_neural_networks/train/` | Open-world evolution runs with snapshots and benchmark scores. |
| Search | `src/evolutionary_neural_networks/es/` | Direct selection: each genome gets its own fitness in an arena. |
| Benchmark | `src/evolutionary_neural_networks/bench/` | Arenas, fixed held-out seeds, scores, and replays. |
| Viewer | `src/evolutionary_neural_networks/viewer/` | Live world view in the browser (port 8080). |
| Dashboard | `src/evolutionary_neural_networks/dashboard/` | Experiment editor, run control, and learning curves (port 8090). |
| Snapshots | `src/evolutionary_neural_networks/snapshot.py` | Save and load the whole world state. |

## The growing brain

`GrowingBrain` in `brains/growing.py` is the main brain.
It is a continuous-time recurrent network (CTRNN) with no layers.

- **Nodes.** The brain has `N_in` input nodes, up to `GROW_HIDDEN_MAX` hidden slots (default 64), and `N_out` output nodes.
  All hidden slots are off at birth.
- **Weights.** One matrix `w` of shape `(H_max + N_out, N_nodes)` connects the nodes.
  Each node reads from all nodes once per step, so cycles and self-loops are possible.
- **Masks.** `node_mask` and `conn_mask` turn off the unused parts.
  The array shapes stay the same while the network grows.
- **Inputs.** The default inputs are a grid of food, cue, and water, the log of the energy, and a bias.
  Configuration flags add a shared evolved retina, neighbours and messages, predators, a carried item, and private cue polarity.
- **Outputs.** The default outputs are `x_move`, `y_move`, `eat`, and `reproduce`.
  Configuration flags add messages, `hit`, and pick up and drop.

### Learning during life

Each active connection uses a three-factor Hebbian rule with an eligibility trace, decay, and Oja shrinkage:

```text
e_ij <- trace * e_ij + A_i post_i pre_j + B_i pre_j + C_i post_i + D_i + E_i noise_i pre_j
w_ij <- clip((1 - decay) * w_ij + eta * M(t) * e_ij, -W_MAX, W_MAX)
w_ij <- w_ij * clip(1 - eta * max(oja_i, 0) * post_i^2, 0, 1)
```

`M(t)` is the global signal.
It is the change in energy plus the cost that the brain expects for its step.
A normal walking step gives `M(t) = 0`, food gives a positive value, and poison gives a negative value.
A birth gives `M(t) = REPRODUCE_SIGNAL`.
The genome holds `A` to `E` for each neuron, and `eta`, `trace`, `decay`, and the noise size.

### Optional modules

Configuration flags turn on each module.
With a flag off, the brain state and the step math do not change, so older genomes act as before.

| Module | Flag | Function | Decision |
| :--- | :--- | :--- | :--- |
| Lifetime growth and pruning | `GROW_LIFETIME_RIGL` (on by default) | A synapse starts when its running Hebbian score passes a threshold. A weak synapse goes off after some steps. | [ADR 0003](../adr/0003-growing-hebbian-agents-and-environment.md) |
| Predictive coding | `GROW_PREDICTIVE` | Hidden neurons predict the next input. The local error trains the hidden weights. | [ADR 0004](../adr/0004-predictive-coding-learning-signal.md) |
| Hormones | `GROW_HORMONES` | Slow unlabeled channels change the gain, bias, and plasticity of each neuron. | [ADR 0006](../adr/0006-evolved-artificial-hormones.md) |
| Phasic hormones and STDP | `GROW_HORMONES_PHASIC`, `GROW_STDP` | Hormone surprise signals, and a differential Hebbian term in the trace. | [ADR 0006](../adr/0006-evolved-artificial-hormones.md) |
| Synapse levels | `GROW_SYNAPSE_LEVELS` | Each weight is a whole `int8` level times a unit for its target neuron. Seeded random rounding changes the levels. | None |
| Synapse lists | `GROW_SYNAPSE_SLOTS` | A level brain keeps up to `S` synapses in a list instead of full matrices. This is faster. | None |
| Social inputs and imitation | `GROW_SOCIAL`, `GROW_IMITATION` | Inputs about neighbours, message channels, and an imitation term in `M(t)`. | [ADR 0005](../adr/0005-cooperative-ecosystem-design.md) |

## Other brains

- **Stage 1 Hebbian brain** (`brains/hebbian.py`): fixed layers `w1`, `wr`, and `w2`, with a leaky recurrent hidden layer.
  `GrowingBrain` uses the same learning rule.
- **Fixed-weight baselines:** `brains/mlp.py` and the LSTM brain from JaxLife.
  Their weights do not change during life.
- **Reference brains** (`brains/reference.py`): `random`, `still`, and `greedy`.
  They give a floor and a practical ceiling for scores.
- **Mixed population** (`brains/mixed.py`): one population with several brain types.
  Each genome holds the parameters of all types and an integer `type`.

## Data flow

The project evolves agents in two modes.

1. **Open world** (`train/loop.py` and `world/`).
   Selection is indirect: an agent has children in JaxLife when it has enough energy.
   The trainer saves a snapshot every 10,000 steps and scores it on the benchmark.
2. **Direct selection** (`es/search.py` and `bench/arena.py`).
   Each genome runs in an arena such as `food-v1`, `patch-v3`, `scout-pred-v2`, or `recruit-v1`.
   Each generation uses new training seeds.
   The search keeps the best genomes and fills the population with their mutated or crossed children.

For the growing brain, mutation adds and deletes connections and neurons.
Crossover moves each hidden neuron as one unit, together with its hormone columns.
The benchmark scores genomes on fixed held-out seeds, which the search never uses for training.

## Related decisions

- [ADR 0002: source layout and code style](../adr/0002-source-layout-and-code-style.md)
- [ADR 0003: growing Hebbian agents in a growing environment](../adr/0003-growing-hebbian-agents-and-environment.md)
- [ADR 0004: predictive coding learning signal](../adr/0004-predictive-coding-learning-signal.md)
- [ADR 0005: biologically grounded cooperative ecosystem](../adr/0005-cooperative-ecosystem-design.md)
- [ADR 0006: evolved unlabeled artificial hormones](../adr/0006-evolved-artificial-hormones.md)
