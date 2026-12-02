---
type: ADR
title: "0006: evolved unlabeled artificial hormones"
description: "Records the design for non-hard-coded slow hormone channels in GrowingBrain that evolve both emission triggers and neural gain, bias, and plasticity receptors."
status: draft
tags:
  - architecture
  - neuromodulation
  - hormones
  - endocrine
  - plasticity
  - growing-brain
generated:
  by: human+agent
  at: "2026-12-02T13:30:00Z"
sources:
  - id: gasnets
    title: "Better Living Through Chemistry: Evolving GasNets for Robot Control"
    resource: https://doi.org/10.1080/095400998116404
  - id: doya-neuromodulation
    title: "Metalearning and neuromodulation"
    resource: https://doi.org/10.1016/s0893-6080(02)00044-8
  - id: neal-timmis-aes
    title: "Timidity: A Useful Emotional Mechanism for Robot Control?"
    resource: https://kar.kent.ac.uk/13852/
  - id: soltoggio-neuromod
    title: "Evolutionary Advantages of Neuromodulated Plasticity in Dynamic, Reward-based Scenarios"
    resource: https://repository.lboro.ac.uk/articles/chapter/Evolutionary_advantages_of_neuromodulated_plasticity_in_dynamic_reward-based_scenarios/9403985
  - id: diffusion-neuromodulation
    title: "Diffusion-based neuromodulation can eliminate catastrophic forgetting in simple neural networks"
    resource: https://arxiv.org/abs/1705.07241
  - id: anml
    title: "Learning to Continually Learn"
    resource: https://arxiv.org/abs/2002.09571
stale_after: "2027-06-02"
---

# ADR 0006: evolved unlabeled artificial hormones

- **Status:** Draft. Implemented behind `GROW_HORMONES` (default `0`, off) for controlled ablation experiments.
- **Date:** 2026-12-02

## Context

`GrowingBrain` now has one global modulatory scalar, `M(t)`, computed from net energy change.
Every synapse receives the same scalar `M(t)`, and neuron gains and learning rates stay fixed during a lifetime.
Multi-mode worlds (foraging, predator combat, cooperation, and unseen maps) ask a compact sparse brain to switch behavior smoothly and update different circuits without forgetting.

Research on GasNets, Artificial Endocrine Systems, Doya's neuromodulation framework, and Soltoggio's modulatory neurons shows that slow broadcast signals can offset raw network size.
Diffusion-based neuromodulation and ANML show that selective neuromodulation also reduces catastrophic forgetting.
The [papers reference](../reference/hebbian-global-signaling-papers.md) records these sources.

## Design: unlabeled evolved endocrine channels

To avoid hard-coding semantics (such as "stress", "hunger", or "oxytocin"), `GrowingBrain` adds `K = GROW_HORMONES` unlabeled slow scalar channels in agent `carry`:

1. **Evolved slow chemical pool (`hormones`, shape `(K,)`):**
   - Each channel `k` has an evolved retention parameter `hormone_logit_decay[k]` (initialized across `0.5` to `3.5`, covering short bursts and slow moods).
   - Active neurons emit into channels through `hormone_emit` (shape `(K, m)`), plus `hormone_m_emit` (shape `(K,)`) from physical `M(t)`:
     `release = tanh(hormone_emit @ state_prev + hormone_m_emit * M(t))`
     `hormones = h_decay * hormones_prev + (1 - h_decay) * release`
2. **Evolved neural mode-switching receptors (GasNets / endocrine gain and bias):**
   - `hormone_rec_gain` (shape `(K, m)`) scales each neuron's synaptic drive (`gain = clip(1 + hormones @ rec_gain, 0.1, 3.0)`).
   - `hormone_rec_bias` (shape `(K, m)`) adds a slow mode-dependent threshold shift to each neuron.
3. **Evolved multi-channel plasticity receptors (Soltoggio / Velez & Clune / Doya):**
   - `hormone_rec_plast` (shape `(K, m)`) gives each neuron `i` its own local plasticity signal `M_i(t) = clip(M(t) + (hormones @ rec_plast)_i, -2, 2)`.
   - `hormone_rec_eta` and `hormone_rec_noise` (shape `(K,)`) modulate effective learning rate `eta_eff` and exploration noise `noise_eff`.
4. **Zero-init, backward parity, and crossover alignment:**
   - All emission and receptor weights initialize to `0.0`.
   - `GROW_HORMONES = 0` keeps carry, genome keys, and step math identical to prior runs.
   - Neuron split and delete mutations zero the affected neuron's hormone columns so splits remain function-preserving.
   - `crossover_growing` swaps each hidden neuron's `(emit, rec_gain, rec_bias, rec_plast)` columns atomically with the neuron slot and crosses per-channel `(K,)` vectors uniformly.

## Evaluation and causal ablation

Every run with `GROW_HORMONES > 0` must compare against a same-seed `GROW_HORMONES = 0` control and run `hormones_off(params)`.
`hormones_off` zeroes all emission and receptor weights on the exact same genome to measure the causal contribution of evolved hormones.

## First results on 5-arena `mixed3` (2026-12-02)

A paired 600-generation test ran `es-grow-mixed3-xover50-hrm4` (`--grow-hormones 4`, `--crossover-rate 0.5`, `--seed 0`, `17.2` min) against `es-grow-mixed3-xover50` (`14.9` min).
All scores use held-out seeds `0..31` (top 8 genomes).
The best checkpoint (gen `569`) used `18.4` synapses and `9.0` hidden neurons, against `61.6` synapses and `17.2` hidden neurons without hormones:

| Arena (`seeds 0..31`) | No hormones (`61.6` conns) ON (`OFF`) | **4 Hormones (`18.4` conns, g569) FULL** | `hormones_OFF` | `learning_OFF` | `both_OFF` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `food-v1` | `380.1` (`420.2`) | **`654.2`** | `53.0` (`-92%`) | `194.5` (`-70%`) | `14.2` |
| `cue-rand-v1` | `56.8` (`64.1`) | **`187.8`** | `30.3` (`-84%`) | `47.3` (`-75%`) | `13.6` |
| `flip-v1` | `102.3` (`109.7`) | **`259.6`** | `38.8` (`-85%`) | `75.3` (`-71%`) | `26.1` |
| `patch-v3` | **`974.8`** (`845.0`) | `539.5` | `9.7` (`-98%`) | `21.4` (`-96%`) | `5.3` |
| `water-v3` | **`656.6`** (`574.2`) | `375.0` | `12.8` (`-97%`) | `32.9` (`-91%`) | `9.4` |
| Unseen `water-64-v2` | **`849.3`** (`766.7`) | `437.6` | `12.6` (`-97%`) | `38.6` (`-91%`) | `15.5` |

Final gen `600` (`23.0` conns / `10.6` hidden) kept the same pattern: `food-v1 = 554.5` (`34.4` hormones off), `cue-rand-v1 = 163.0` (`24.6`), `flip-v1 = 219.2` (`47.5`), `patch-v3 = 561.2` (`7.3`), `water-v3 = 382.0` (`7.1`), and unseen `water-64-v2 = 451.7` (`10.9`).
Evolved decay rates split into one fast channel (`0.22`), two medium channels (`0.49` to `0.52`), and one slow mood channel (`0.96`).

Key findings:

- **Strong hormone-plasticity synergy broke the static-solver trap:** without hormones, `mixed3-xover50` stayed `90%` static (`2.95%` OFF against `3.27%` ON) and added zero plastic gain on `cue-rand-v1` or `flip-v1`. With 4 hormones, neither hormones alone (`learning_OFF`) nor Hebbian updates alone (`hormones_OFF`) solved the tasks. Both together jumped `cue-rand-v1` to `187.8` (first evolved brain to beat `greedy = 132.3`) and `flip-v1` to `259.6` (`2.5` times the prior best).
- **Compact network with honest metabolic caveat:** `mixed3-hrm4` used `70%` fewer synapses (`18.4` against `61.6`), though it trailed the 62-synapse static visual solver on pure navigation (`patch-v3`, `water-v3`, `water-64-v2`). Because hormone parameters pay no size cost yet, evolution saved energy by pruning visual synapses. Adding a small per-channel hormone cost stays an open follow-up.
