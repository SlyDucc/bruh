---
type: Reference
title: "Hebbian networks with global signaling: papers"
description: "Lists papers on Hebbian plasticity with a global modulatory signal, evolved plasticity rules for agents, and neurogenesis."
status: draft
tags:
  - hebbian
  - neuromodulation
  - plasticity
  - neurogenesis
  - evolution
  - literature
generated:
  by: human+agent
  at: "2026-11-30T00:00:00Z"
sources:
  - id: backpropamine
    title: "Backpropamine: training self-modifying neural networks with differentiable neuromodulated plasticity"
    resource: https://arxiv.org/abs/2002.10585
  - id: born-to-learn
    title: "Born to Learn: the Inspiration, Progress, and Future of Evolved Plastic Artificial Neural Networks"
    resource: https://arxiv.org/abs/1703.10371
  - id: hebbian-global-direction
    title: "Hebbian Learning with Global Direction"
    resource: https://arxiv.org/abs/2601.21367
  - id: three-factor-wiki
    title: "Three-factor learning"
    resource: https://en.wikipedia.org/wiki/Three-factor_learning
  - id: neuronal-dynamics-19-4
    title: "Neuronal Dynamics, 19.4 Reward-based learning"
    resource: https://neuronaldynamics.epfl.ch/online/Ch19.S4.html
  - id: hebbian-random-networks
    title: "Meta-Learning through Hebbian Plasticity in Random Networks"
    resource: https://arxiv.org/abs/2007.02686
  - id: inborn-knowledge
    title: "Evolving inborn knowledge for fast adaptation in dynamic POMDP problems"
    resource: https://arxiv.org/abs/2004.12846
  - id: evolved-plasticity-foraging
    title: "Evolving plasticity for autonomous learning under changing environmental conditions"
    resource: https://arxiv.org/abs/1904.01709
  - id: breaching-bottleneck
    title: "Breaching the Bottleneck: Evolutionary Transition from Reward-Driven Learning to Reward-Agnostic Domain-Adapted Learning in Neuromodulated Neural Nets"
    resource: https://arxiv.org/abs/2404.12631
  - id: why-evolve
    title: "Why Evolve When You Can Adapt? Post-Evolution Adaptation of Genetic Memory for On-the-Fly Control"
    resource: https://arxiv.org/abs/2508.03600
  - id: diffusion-neuromodulation
    title: "Diffusion-based neuromodulation can eliminate catastrophic forgetting in simple neural networks"
    resource: https://arxiv.org/abs/1705.07241
  - id: lndp
    title: "Evolving Self-Assembling Neural Networks: From Spontaneous Activity to Experience-Dependent Learning"
    resource: https://arxiv.org/abs/2406.09787
  - id: ndp
    title: "Towards Self-Assembling Artificial Neural Networks through Neural Developmental Programs"
    resource: https://arxiv.org/abs/2307.08197
  - id: neuroplasticity-dropin
    title: "Neuroplasticity in Artificial Intelligence: An Overview and Inspirations on Drop In & Out Learning"
    resource: https://arxiv.org/abs/2503.21419
  - id: neurogenesis-deep-learning
    title: "Neurogenesis Deep Learning"
    resource: https://arxiv.org/abs/1612.03770
  - id: north
    title: "When, where, and how to add new neurons to ANNs"
    resource: https://arxiv.org/abs/2202.08539
  - id: self-expanding
    title: "Self-Expanding Neural Networks"
    resource: https://arxiv.org/abs/2307.04526
  - id: neurogenesis-turnover-cnn
    title: "Neurogenesis as neuron turnover in convolutional networks (PMC9659416)"
    resource: https://pmc.ncbi.nlm.nih.gov/articles/PMC9659416
  - id: grown-networks-plasticity
    title: "Hebbian and anti-Hebbian plasticity on developmentally grown networks"
    resource: https://arxiv.org/abs/2604.03386
stale_after: "2027-05-30"
---

# Hebbian networks with global signaling: papers

This document lists papers that describe parts of the planned model architecture.
The architecture uses Hebbian plasticity, with a global signal that gates or steers the weight updates.

## Rule pattern

Most of these papers use a three-factor rule.
Each synapse changes by a local Hebbian term multiplied by a global modulatory signal `M`:

```text
dw_ij = eta * M(t) * f(pre_i, post_j, w_ij)
```

The papers differ in the source of `M`: an output of the network, the reward, the fitness, or a gradient sign.

## Hebbian rule with a global signal

| Paper | Year | Source of the global signal | Link |
| :--- | :--- | :--- | :--- |
| Backpropamine (Miconi, Rawal, Clune, Stanley) | 2019 | The network outputs its own modulator. Gradient descent trains the modulator and the plastic weights. | [arXiv:2002.10585](https://arxiv.org/abs/2002.10585) |
| Born to Learn (Soltoggio, Stanley, Risi) | 2018 | Review of evolved plastic networks, including evolved modulatory neurons. | [arXiv:1703.10371](https://arxiv.org/abs/1703.10371) |
| Hebbian Learning with Global Direction | 2026 | The sign of a global gradient. | [arXiv:2601.21367](https://arxiv.org/abs/2601.21367) |
| Three-factor learning | Not applicable | General theory. A common choice is reward minus expected reward. | [Wikipedia](https://en.wikipedia.org/wiki/Three-factor_learning), [Neuronal Dynamics 19.4](https://neuronaldynamics.epfl.ch/online/Ch19.S4.html) |

## Evolved plasticity rules in agents

| Paper | Year | Contents | Link |
| :--- | :--- | :--- | :--- |
| Meta-Learning through Hebbian Plasticity in Random Networks (Najarro, Risi) | 2020 | Evolution finds one Hebbian rule for each synapse. Weights start random in each lifetime. Code: [enajx/HebbianMetaLearning](https://github.com/enajx/HebbianMetaLearning). | [arXiv:2007.02686](https://arxiv.org/abs/2007.02686) |
| Evolving inborn knowledge for fast adaptation (Ben-Iwhiwhu and others) | 2020 | Evolved neuromodulated networks find their structure and their plasticity rules. | [arXiv:2004.12846](https://arxiv.org/abs/2004.12846) |
| Evolved plasticity for foraging and predator-prey tasks (Yaman and others) | 2019 | Evolved Hebbian rules use a reinforcement signal from the environment. | [arXiv:1904.01709](https://arxiv.org/abs/1904.01709) |
| Breaching the Bottleneck | 2024 | Evolved neuromodulated networks change from reward-driven learning to learning without reward. | [arXiv:2404.12631](https://arxiv.org/abs/2404.12631) |
| Why Evolve When You Can Adapt? | 2025 | The fitness value is the neuromodulator. | [arXiv:2508.03600](https://arxiv.org/abs/2508.03600) |

## Neuroplasticity and neurogenesis

These papers change the structure of the network, not only the weights.
Neurogenesis adds neurons, and structural plasticity adds or removes synapses.

| Paper | Year | Contents | Link |
| :--- | :--- | :--- | :--- |
| Lifelong Neural Developmental Programs (Plantec, Pedersen, Montero, Nisioti, Risi) | 2024 | Synaptic and structural plasticity during the lifetime, driven by activity and reward. Synapses grow and disappear. Spontaneous activity organizes the network before experience. | [arXiv:2406.09787](https://arxiv.org/abs/2406.09787) |
| Neural Developmental Programs (Najarro, Sudhakaran, Risi) | 2023 | A second network grows the policy network through local communication only. | [arXiv:2307.08197](https://arxiv.org/abs/2307.08197) |
| Neuroplasticity in Artificial Intelligence (Li, Milling, Schuller) | 2025 | Overview. "Dropin" as neurogenesis, and dropout and pruning as neuron death, for lifelong learning. | [arXiv:2503.21419](https://arxiv.org/abs/2503.21419) |
| Neurogenesis Deep Learning | 2016 | Adds neurons to deep layers to learn new data and keep old representations. | [arXiv:1612.03770](https://arxiv.org/abs/1612.03770) |
| When, where, and how to add new neurons to ANNs (NORTH) | 2022 | Framework for the trigger, location, and initialization of new neurons. | [arXiv:2202.08539](https://arxiv.org/abs/2202.08539) |
| Self-Expanding Neural Networks | 2023 | Adds neurons during training without a change to the function of the network. | [arXiv:2307.04526](https://arxiv.org/abs/2307.04526) |
| Neurogenesis as neuron turnover | 2022 | Resets the weights of some hidden neurons during training, and improves generalization. | [PMC9659416](https://pmc.ncbi.nlm.nih.gov/articles/PMC9659416) |

## Related work

| Paper | Year | Contents | Link |
| :--- | :--- | :--- | :--- |
| Diffusion-based neuromodulation (Velez, Clune) | 2017 | A modulator spreads through space and decreases catastrophic forgetting in Hebbian networks. | [arXiv:1705.07241](https://arxiv.org/abs/1705.07241) |
| Hebbian and anti-Hebbian plasticity on grown networks | 2026 | Preprint, not peer reviewed. Network structure has more effect than the plasticity parameters. | [arXiv:2604.03386](https://arxiv.org/abs/2604.03386) |

## Open items

1. Confirm which of these papers match the papers that the project owner found first.
2. Record the chosen rule and the source of the global signal in a new ADR.
