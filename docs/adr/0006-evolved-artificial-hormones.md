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

## First results and verification on 5-arena `mixed3` (2026-12-02)

Three 600-generation runs (`--grow-hormones 4`, `--crossover-rate 0.5`) ran against `es-grow-mixed3-xover50` (`0` hormones, `61.6` synapses, `17.2` hidden).
`hrm4-s0` (seed `0`) and `hrm4-s1` (seed `1`) used `GROW_COST_HORMONE = 0`.
`hrm4-costed` (seed `0`) used `GROW_COST_HORMONE = 0.0002`, charging the synapse energy price for every active hormone weight (`|w| > 0.05` on active nodes).
All scores use held-out seeds `0..31` (top 8 genomes; best validation checkpoint, plus final gen `600` for `hrm4-costed`):

| Run (checkpoint) | `conns` + `hrm_w` = `TOTAL_W` (`hid`) | `food-v1` (hrm/lrn OFF) | `patch-v3` | `water-v3` | `cue-rand-v1` (`>` / `<` pol) | `flip-v1` (quads solved) | Unseen `water-64-v2` |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- | ---: |
| `no-hrm` (`s0`, g600) | `61.6 + 0 = 61.6` (`17.2`) | `380.1` (`n/a` / `420.2`) | **`974.8`** | **`656.6`** | `56.8` (`97.1` / `10.4`) | `102.3` (`1/4`: `240`) | **`849.3`** |
| `hrm4-s0` (best g569) | `18.4 + 206.5 = 224.9` (`9.0`) | `654.2` (`53.0` / `194.5`) | `539.5` | `375.0` | `187.8` (`369.1` / `25.0`) | `259.6` (`2/4`: `403, 432`) | `437.6` |
| `hrm4-s1` (best g600) | `14.5 + 139.8 = 154.2` (`4.9`) | **`787.2`** (`12.3` / `40.4`) | `346.8` | `272.3` | `85.5` (`315.3` / `24.9`) | `174.0` (`1/4`: `500`) | `377.0` |
| `hrm4-costed` (best g590) | `18.4 + 120.0 = 138.4` (`3.4`) | `583.0` (`41.9` / `264.3`) | `573.5` | `448.3` | `144.2` (`299.0` / `25.0`) | `247.0` (`2/4`: `429, 366`) | `563.4` |
| `hrm4-costed` (final g600) | `18.6 + 121.8 = 140.4` (`3.6`) | `648.7` (`57.4` / `298.4`) | `397.2` | `332.5` | `144.8` (`323.6` / `33.9`) | **`288.3`** (`2/4`: `506, 424`) | `386.4` |

Evolved decay rates split into fast (`0.22`), medium (`0.49` to `0.52`), and slow mood (`0.96`) channels.
Within-life `cue-rand-v1` trajectories (64 seeds by 8 genomes = 512 episodes) checked poison-bite fraction across steps `0` to `50`, `50` to `100`, `100` to `200`, and `200` to `400`:

- **Pooled `hrm4-s0`:** `0.423 -> 0.285 -> 0.220 -> 0.239` (against `hormones_OFF`: `0.436 -> 0.429 -> 0.422`; `forager`: `0.032 -> 0.000`).
- **Within-survivors only (`alive >= 150`, `n = 136`):** `0.149 -> 0.175 -> 0.233` (against `no-hrm` `n = 48`: `0.160 -> 0.154 -> 0.255`).

Key verified findings:

- **`cue-rand-v1` was NOT online colour-reversal learning:** across all three hormone runs, `edible > poison` scored `299` to `369` while `edible < poison` stayed at `25` to `34`. The pooled poison-fraction drop (`0.423 -> 0.220`) was survivor bias because opposite-polarity episodes died before step `50`. Within surviving episodes, poison fraction did not fall. The spatial non-sharing bottleneck from ADR `0003` stays open.
- **Fair weight-count check corrects the size claim:** uncosted `hrm4-s0` had `224.9` total active weights (`18.4` synapses plus `206.5` hormone weights with `|w| > 0.05`), more than `no-hrm`'s `61.6`. Charging `GROW_COST_HORMONE = 0.0002` cut hidden neurons from `9.0` to `3.4` and hormone weights from `206.5` to `120.0` (`138.4` total). It still improved peak validation share (`3.07%` against `2.94%`), `water-64-v2` (`563.4` against `437.6`), and `flip-v1` (`288.3` final).
- **What hormones genuinely changed across seeds and fair costing:** all three runs broke out of the static-solver regime (`55%` to `98%` drops under `learning_OFF` and `hormones_OFF`). They raised `food-v1` (`583` to `787` against `380`), positive-polarity `cue-rand-v1` (`299` to `369` against `97`), and 2-quadrant `flip-v1` (`247` to `288` against `102`, solving `sy = +1` and `-1` when `sx = +1`). They still trailed `no-hrm`'s 62-synapse static visual solver on pure navigation (`patch-v3`, `water-v3`, `water-64-v2`).

## Phasic contrast and local STDP follow-up (2026-12-02)

After ADR `0004` failed with hardcoded 83-input prediction matrices, the project tested an un-hardcoded predictive alternative in `GrowingBrain` (`brains/growing.py`). Both options stay off by default (`GROW_HORMONES_PHASIC = False`, `GROW_STDP = False`) and pay fair per-weight energy cost (`GROW_COST_HORMONE`):

- **Phasic hormone contrast (`--grow-hormones-phasic`):** computes `phasic = release - h_prev` (instantaneous release minus each channel's slow tonic level; Schultz et al. 1997, Niv et al. 2007). Zero-init receptors (`hormone_rec_phasic_plast`, `hormone_rec_phasic_bias`) let evolution discover surprise-gated plasticity with no hardcoded target.
- **Local differential Hebbian / STDP (`--grow-stdp`):** adds `stdp_f * (post_t - post_{t-1}) * pre_j` into the eligibility trace (Rao and Sejnowski 2001, Frémaux and Gerstner 2016, Bengio et al. 2017).

Paired 600-generation `mixed3` run (`es-grow-mixed3-xover50-hrm4-costed-phasic-stdp-s0`, seed 0, `GROW_HORMONES = 4`, `GROW_COST_HORMONE = 0.0002`, held-out seeds `0..31`, top-8 elites via `experiments/ablate_phasic_stdp.py` and `experiments/test_plasticity_dropin.py`):

| Metric | Tonic `hrm4-costed` | + Phasic + STDP | `phasic_off` (`delta`) | `stdp_off` (`delta`) | `hormones_off` | `learning_off` |
|---|---:|---:|---:|---:|---:|---:|
| `food-v1` | **626.8** | 581.7 | 536.7 (`-45.0`) | 582.7 (`+1.0`) | 76.5 | 161.2 |
| `patch-v3` | **442.8** | 99.4 | 107.6 (`+8.2`) | 99.0 (`-0.4`) | 26.0 | 46.9 |
| `water-v3` | **468.8** | 78.6 | 85.1 (`+6.4`) | 77.6 (`-1.0`) | 24.1 | 53.8 |
| `cue-rand-v1` | **156.9** | 149.6 | 153.6 (`+4.0`) | 145.6 (`-4.0`) | 16.4 | 52.9 |
| `flip-v1` | 288.3 | **337.0** | 336.9 (`0.0`) | 347.5 (`+10.6`) | 55.2 | 102.8 |
| Unseen `water-64-v2` | **563.4** | 122.0 | 125.6 (`+3.6`) | 124.0 (`+2.0`) | 41.2 | 64.5 |
| Total active weights | **138.4** | 163.5 | — | — | — | — |

Honest verdict:

- **Genuine phasic signal on sparse food only:** `phasic_off` caused a `-45.0` drop on `food-v1` (`294.1 -> 277.1` survival steps), while `stdp_off` stayed near zero across all 6 arenas.
- **No online reversal breakthrough:** `cue-rand-v1` stayed one-polarity (`273.6` on `edible > poison` against `40.3` on `edible < poison`), and `flip-v1 = 337.0` stayed 2-quadrant (`++ = 585.8`, `+- = 428.2`, `-+ = 50.9`, `-- = 55.4`). On unseen `reversal-flip-v1`, `freeze_at_200` (`308.8`, post `127.6`) still beat `live` (`302.9`, post `121.7`).
- **Keep off by default:** adding phasic and STDP parameters lowered `mixed3` mean share (`1.91%` peak against `3.07%` tonic-only) and collapsed navigation (`patch-v3`, `water-v3`, `water-64-v2`). Keep both flags optional (`False` by default) until training directly rewards mid-life reversals or shared spatial representations.
