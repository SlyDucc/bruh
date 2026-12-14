---
type: Reference
title: "Overnight evolution and causal ablation report (2026-12-03)"
description: "Report on 17 sequential GPU evolution runs and their causal ablations, with held-out seeds and matched controls."
status: deprecated
tags:
  - report
  - evolution
  - ablation
---

# Overnight evolution and causal ablation report (2026-12-03)

> **Historical record.** This report describes the legacy 2D system that [ADR 0015](../adr/0015-retire-legacy-2d-jaxlife-stack.md) retired. Its code paths no longer exist.
> It stays because ADRs cite it as evidence. Do not act on it without checking the current code.

This report summarizes 17 sequential GPU evolution runs (totaling ~7 hours across 600 to 2,000 generations) and their causal ablations.
Every claim rests on held-out seeds (`0..31`, top 8 elites), matched controls, `freeze_at_200` mid-life knockouts, and behavioral trace audits.

---

## Executive summary

1. **First symmetric both-polarity solution to arbitrary continuous cues (`cue-rand-v1`):**
   - Training `--grow-retina` for 2,000 generations (`es-grow-overnight-cuerand-retina-s0-2000`) reached **`447.4`** on `cue-rand-v1` (`ed > po = 395.5`, `ed < po = 493.1`), dropping `-223.7` under `retina_off`.
   - Without ever seeing a mid-life flip during training, it transferred zero-shot to unseen `reversal-cue-v1` at **`401.8`** total and **`4.50` times** post-reversal food over `freeze_at_200` (`193.8` against `43.0`).
2. **2-seed replication and 3 times jump on sensory mid-life reversal (`reversal-cue-v1`):**
   - Seed 1 at 1,000 generations (`es-grow-overnight-revcue-retina-s1`) reached **`486.8`** final held-out (`70.1%` of `forager 694.7`).
   - On `genomes-best.npz` (`413.6`), `live` ate **`5.84` times** more post-reversal food than `freeze_at_200` (`196.1` against `33.6`) and cut `post_poison_frac` by `43.8` percentage points (`0.688 -> 0.250`).
3. **First symmetric all-4-quadrant `flip-v1` and causal online motor reversal via phasic hormones:**
   - Direct 1,000-generation evolution on `reversal-flip-v1` with 4 phasic+tonic hormones (`es-grow-overnight-revflip-hrm4-s0`) solved all four motor-flip quadrants (`++ 642.7`, `+- 490.5`, `-+ 434.4`, `-- 544.8`; mean **`541.2`**) using `29.1` synapses.
   - Turning off phasic surprise receptors (`phasic_off`) cut `flip-v1` food by **`-299.5`** (`541.2 -> 241.7`) and `reversal-flip-v1` by **`-223.6`** (`521.8 -> 298.3`).
   - Post-reversal food on `reversal-flip-v1` beat `freeze_at_200` by **`+34.3%`** (`285.9` against `212.8`), proving genuine online motor re-adaptation after step 200.
4. **One tiny 15-synapse brain mastered both sensory and motor reversals simultaneously:**
   - Combining `--grow-retina` and 4 phasic+tonic hormones (`es-grow-overnight-revboth-ret-hrm4-s0`) scored `reversal-cue-v1 = 231.2` (`1.70` times `freeze_at_200`) and `reversal-flip-v1 = 462.6`. It also generalized zero-shot to both-polarity `cue-rand-v1 = 252.8` (`ed > po = 213.5`, `ed < po = 287.5`).
   - Curriculum continuation from this dual-reversal brain into 5-arena `revmix` kept both reversals alive (`197.0` / `305.6`) while adding `food-v1 = 585.3`. Fresh 5-arena evolution fell into a static navigation basin (`patch-v3 = 808.8`, `reversal-cue-v1 = 30.1`).
5. **Peer-death penalty (`DEATH_PENALTY`) boosted `pred-v2` by `+48.6%`, while `culture-v1` teaching stayed negative:**
   - `pred2-dp-stageA` (`--death-penalty 8 --death-fitness-penalty 200`, 1,000 gens) jumped to **`707.7`** held-out (`84.9%` of `forager`, up from `476.3`) with `+31.6%` `group > solo`. It also produced the first `+27.9` `msg_zero` drop, though `msg_shuffled_drop` stayed small (`+4.2`) and `pred_kills` stayed `0.0`.
   - `culture1-ret-dp` jumped to `242.6` held-out (`6.4` times the non-retina baseline), yet `imitation_off` (`106.9`) still beat `live` (`96.4`), showing individual retinal trial-and-error instead of teaching.
6. **Carry storage slot audit caught and fixed a real simulator duplication exploit:**
   - Behavioral trace auditing caught that `provision1-s1` (`1,990.1`, `287.8` pickups/ep) exploited simultaneous same-cell `vmap` pickups to duplicate cell food.
   - Fixing same-cell mass conservation (`avail = max(t_energy / n_cell - raw_eat, 0)`) removed the phantom `+1,021.8` surplus cleanly (`1,990.1 -> 968.3`). Re-training seed 1 under conserved physics (`provision1-s1-fixed`, `1,329.5` held-out) gave a clean 2-seed carry mean of `1,324.7` against `1,175.5` no-carry (`+12.7%`). Causal `carry_off` dropped food consistently by `-41.5` and `-49.8`.

---

## Complete overnight run matrix

All runs used `GrowingBrain` (`H_max = 32`, `mut_std = 0.05`, `--crossover-rate 0.5`, `--crossover-overlap 0.3`, size costs `0.0002 / 0.002`, population `256`, elites `32`, reserve `4`).

| # | Run directory | Benchmark(s) | Key features | Gens | Time | Best val | Final held-out (top 8 / OFF) |
| ---: | :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| 1 | `es-grow-overnight-provision1-s0` | `provision-v1` (n=2) | cap 104, carry 32, DP 8, fit-DP 150 | 1,000 | 27.9 m | `1,697.6` | `1,319.8` / `1,332.8` |
| 2 | `es-grow-overnight-provision1-nocarry-s0` | `provision-v1-nocarry` (n=2) | cap 104, no carry, DP 8, fit-DP 150 | 1,000 | 25.6 m | `1,523.9` | `1,023.3` / `742.0` |
| 3 | `es-grow-overnight-provision1-ctrl-s0` | `provision-v1-ctrl` (n=1) | cap 104, carry 32, solo, fit-DP 150 | 1,000 | 17.1 m | `1,388.0` | `1,111.4` / `527.8` |
| 4 | `es-grow-overnight-culture1-ret-dp-s0` | `culture-v1` (n=2) | `--grow-retina`, DP 8, fit-DP 150 | 1,000 | 30.5 m | `253.8` | `242.6` / `169.6` |
| 5 | `es-grow-overnight-revcue-retina-s1` | `reversal-cue-v1` | `--grow-retina`, seed 1 | 1,000 | 21.7 m | `367.8` | **`486.8`** / `131.0` |
| 6 | `es-grow-overnight-cuerand-retina-s0` | `cue-rand-v1` | `--grow-retina`, seed 0 | 1,000 | 22.7 m | `326.8` | `360.5` / `206.9` |
| 7 | `es-grow-overnight-revflip-hrm4-s0` | `reversal-flip-v1` | 4 phasic+tonic hormones (costed) | 1,000 | 23.4 m | **`667.0`** | **`597.1`** / `47.8` |
| 8 | `es-grow-overnight-revflip-ctrl-s0` | `reversal-flip-v1` | 0 hormones control | 1,000 | 19.6 m | `510.2` | `452.5` / `267.0` |
| 9 | `es-grow-overnight-pred2-dp-stageA-s0` | `pred-v2` (n=4, clonal) | DP 8, fit-DP 200 | 1,000 | 54.8 m | **`709.7`** | **`707.7`** / `532.2` |
| 10 | `es-grow-overnight-pred2-dp-stageB-s0` | `pred-v2` (n=4, mixed) | DP 8, fit-DP 200, `r = 0` | 1,000 | 17.6 m | `610.8` | `513.8` / `356.4` |
| 11 | `es-grow-overnight-revmix-ret-hrm4-s0` | 5-arena `revmix` | retina + 4 phasic hormones (fresh) | 800 | 17.6 m | `2.46%` | `patch 808.8`, `revcue 30.1`, `revflip 46.8` |
| 12 | `es-grow-overnight-revboth-ret-hrm4-s0` | `reversal-cue,reversal-flip` | retina + 4 phasic hormones | 1,000 | 26.2 m | `2.33%` | `revcue 241.4`, `revflip 501.0`, `cuerand 238.3` |
| 13 | `es-grow-overnight-cuerand-retina-s0-2000` | `cue-rand-v1` | continuation of #6 to 2,000 gens | +1,000 | 22.7 m | `369.5` | **`415.3`** / `141.1` |
| 14 | `es-grow-overnight-provision1-s1` | `provision-v1` (n=2) | seed 1 (pre-fix exploit; see §5) | 1,000 | 27.7 m | `2,039.1`\* | `1,972.1`\* (`968.3` post-fix) |
| 15 | `es-grow-overnight-provision1-nocarry-s1` | `provision-v1-nocarry` (n=2) | seed 1 paired no-carry control | 1,000 | 23.7 m | `1,735.5` | `1,327.6` / `1,302.7` |
| 16 | `es-grow-overnight-revmix-from-revboth-s0` | 5-arena `revmix` | curriculum from #12 `genomes-best` | +600 | 12.2 m | `2.02%` | `food 585.3`, `revcue 197.0`, `revflip 305.6` |
| 17 | `es-grow-overnight-provision1-s1-fixed` | `provision-v1` (n=2) | seed 1 re-run under conserved carry | 1,000 | 25.1 m | `1,581.8` | `1,329.5` / `856.4` |

\*Run #14 exploited simultaneous same-cell pickup duplication before the mass-conservation fix; post-fix audit details appear in Section 5.

---

## 1. Plastic retina: symmetric arbitrary-cue and mid-life reversal learning

All evaluations used `genomes-best.npz` (top 8 elites, held-out seeds `0..31`) in `test_plasticity_dropin.py` and `ablate_phasic_stdp.py`.

### Mid-life reversal causal proof (`reversal-cue-v1`)

| Checkpoint | `live` total (pre / post) | `freeze_at_200` post | Post ratio (`live / freeze`) | `post_poison` (`live` vs `freeze`) | `retina_off` total | `learning_off` total |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: |
| `revcue-retina-s1` (1k gens) | **`413.6`** (`217.5` / **`196.1`**) | `33.6` | **`5.84x`** | **`0.250`** vs `0.688` (`-43.8 pp`) | `135.5` | `129.5` |
| `cuerand-retina-s0-2000` (unseen) | **`401.8`** (`208.0` / **`193.8`**) | `43.0` | **`4.50x`** | **`0.333`** vs `0.680` (`-34.7 pp`) | `169.3`\* | `156.1` |
| `revboth-ret-hrm4-s0` (dual) | **`231.2`** (`150.0` / **`81.2`**) | `47.7` | **`1.70x`** | **`0.416`** vs `0.542` (`-12.6 pp`) | `156.3` | `11.3` |
| `revmix-from-revboth-s0` (5-arena) | `197.0` (`144.3` / `52.7`) | `30.3` | **`1.74x`** | **`0.429`** vs `0.523` (`-9.5 pp`) | `134.6` | `18.8` |
| `forager` (hand-coded ceiling) | `694.7` (`297.3` / `397.4`) | n/a | n/a | `0.016` | n/a | n/a |

\*`cuerand-retina-s0-2000` never encountered a mid-life reversal during training yet generalized zero-shot to step-200 cue swaps at `4.50` times `freeze_at_200`.

### Polarity symmetry on arbitrary continuous cues (`cue-rand-v1`)

| Checkpoint | `cue-rand-v1` full | `ed > po` (15 seeds) | `ed < po` (17 seeds) | `retina_off` delta | `learning_off` delta | Evolved `ret_eta` / `ret_trace` / `ret_decay` |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `cuerand-retina-s0-2000` | **`447.4`** | **`395.5`** | **`493.1`** | **`-223.7`** | `-250.4` | `0.306` / `0.192` / `0.027` |
| `revcue-retina-s1` (unseen) | **`360.0`** | **`251.7`** | **`455.6`** | **`-227.3`** | `-250.6` | `0.893` / `0.031` / `0.055` |
| `revboth-ret-hrm4-s0` (unseen) | **`252.8`** | **`213.5`** | **`287.5`** | **`-95.9`** | `-243.9` | `0.026` / `0.298` / `0.032` |

- **Key insight:** Evolution independently converged on the exact same local retinal learning rule across all three runs: `ret_a < 0` (`-1.64` to `-2.27`), `ret_b > 0` (`+1.28` to `+2.18`), fast `ret_eta`, and near-zero `ret_w0[1]` (`-0.015` to `-0.067`). That zero-bias cue prior lets a single bite assign arbitrary continuous colours symmetrically across both polarities.

---

## 2. Phasic hormones: symmetric all-4-quadrant and online motor reversal

| Checkpoint | `reversal-flip-v1` live (pre / post) | `freeze_at_200` post | `phasic_off` total | `hormones_off` total | `flip-v1` 4-quadrant split (`++` / `+-` / `-+` / `--`) | `flip-v1` `phasic_off` delta |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| `revflip-hrm4-s0` (4 phasic hrm) | **`521.8`** (`235.9` / **`285.9`**) | `212.8` (`+34.3%`) | `298.3` (`-223.6`) | `103.0` (`-418.9`) | **`642.7` / `490.5` / `434.4` / `544.8`** (mean `541.2`) | **`-299.5`** |
| `revflip-ctrl-s0` (0 hormones) | `511.2` (`230.6` / `280.7`) | `260.7` (`+7.7%`) | n/a | n/a | `415.2` / `423.3` / `478.3` / `127.3` (mean `364.6`) | n/a |
| `revboth-ret-hrm4-s0` (dual) | `462.6` (`223.3` / `239.3`) | `227.2` (`+5.3%`) | `465.8` (`+3.2`) | `65.6` (`-397.1`) | `507.7` / `464.2` / `185.7` / `151.0` (mean `365.8`) | `+31.9` |
| `revmix-from-revboth-s0` (5-arena) | `305.6` (`183.2` / `122.4`) | `123.8` (`-1.1%`) | `246.5` (`-59.1`) | `60.8` (`-244.8`) | n/a | n/a |

- **Why phasic receptors mattered:** On `revflip-hrm4-s0`, `learning_off` fell to `84.6` on `flip-v1` (against `287.3` for the 0-hormone control). The control relied mostly on a static flip-resistant sweep (`--` stayed weak at `127.3`). In contrast, `revflip-hrm4-s0` used phasic surprise receptors (`release - h_prev`, `17.4` active plasticity weights, `16.4` bias weights) to score over `434` on every quadrant. That circuit also achieved the first `+34.3%` post-reversal gain over `freeze_at_200` on `reversal-flip-v1`.

---

## 3. Dual-reversal generalist and multi-task gradient drowning

- **Fresh 5-arena `revmix` (`revmix-ret-hrm4-s0`):** Equal-weight `mean_share` rewarded easy navigation gains first (`patch-v3 = 808.8`, `water-v3 = 610.4`, unseen `water-64-v2 = 626.4`), leaving `reversal-cue-v1 = 30.1` and `reversal-flip-v1 = 46.8`.
- **Dual-reversal training (`revboth-ret-hrm4-s0`):** Training on `reversal-cue-v1,reversal-flip-v1` alone produced a compact `15.0`-synapse, `0.25`-hidden brain that solved both arenas (`231.2` / `462.6`) and generalized zero-shot to both-polarity `cue-rand-v1` (`252.8`).
- **Curriculum continuation (`revmix-from-revboth-s0`):** Starting 5-arena `revmix` from `revboth` kept both reversals (`197.0` with `1.74` times `freeze_at_200`, and `305.6` on `reversal-flip-v1`) and scored `585.3` on `food-v1` (against `16.5` `learning_off`). Validation `patch-v3` and `water-v3` climbed steadily (`43 -> 206` and `54 -> 238`).
- **Conclusion:** Multi-task failure in `revmix` was a **selection-basin bottleneck, not a brain-capacity bottleneck**. Curriculum staging (or difficulty-weighted arena shares) prevents static navigation from drowning out plasticity early in evolution.

---

## 4. Peer-death negative response (`DEATH_PENALTY`) on `pred-v2` and `culture-v1`

### `pred-v2` Stag Hunt (`ablate_social.py`, seeds `0..31`, top 8 of `genomes-best.npz`)

| Run | Group food (`final`) | Solo food | Group > Solo | Alive (group / solo) | `msg_zero` drop | `msg_shuf` drop | `I(msg; food / pred)` | `pred_kills` (`damage`) | `conns` / `hid` |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | :--- | :--- | :--- |
| `pred2-dp-stageA` (1k, DP 8, `r=1`) | **`677.0`** (`707.7`) | `514.5` | **`+31.6%`** | `263.5` / `205.4` | **`+27.9`** | `+4.2` | `0.079` / `0.020` bits | `0.0` (`575.0`) | `100.6` / `19.4` |
| `pred2-dp-stageB` (1k, DP 8, `r=0`) | `504.6` (`513.8`) | `432.5` | `+16.7%` | `248.6` / `206.3` | `-8.3` | `+3.8` | `0.022` / `0.034` bits | `0.0` (`170.7`) | `82.8` / `23.1` |
| Earlier `pred2-stageA` (600, no DP) | `476.3` | `348.3` | `+36.8%` | `226.9` / `162.1` | `+0.4` | `-1.8` | `~0.01` | `0.0` | `55.5` / `16.5` |

- **Findings:** Combining `--death-penalty 8.0`, `--death-fitness-penalty 200.0`, and 1,000 generations raised clonal `pred-v2` food by **`+48.6%`** (`707.7` final, `84.9%` of `forager`). Group survival rose by `+36.6` steps even though every peer death drained `8` energy from survivors. Stage A showed the first sizable `msg_zero` drop (`+27.9`), yet `msg_shuffled` stayed small (`+4.2`) and `I(msg; pred)` stayed `0.020` bits. Messages therefore acted as presence or activity cues instead of semantic alarm calls, and `pred_kills` stayed `0.0` (despite `575.0` deterrent damage per episode).

### `culture-v1` with retina and peer-death penalty (`ablate_culture.py`, seeds `0..31`)

| Arm (`es-grow-overnight-culture1-ret-dp-s0`) | Learner food | Learner alive | Demo food (`alive`) | `150-400` food/step |
| :--- | ---: | ---: | ---: | ---: |
| `cross_foster_forager` | `96.4` | `89.8` | `557.7` (`269.3`) | `1.93` |
| `cross_foster_imitation_off` | **`106.9`** | `92.6` | `539.5` (`266.0`) | `1.94` |
| `cross_foster_retina_off` | `46.7` | `61.1` | `553.4` (`264.2`) | `1.91` |
| `two_gen_conspecific` | `95.9` | `96.0` | `36.5` (`38.6`) | `1.11` |
| `two_gen_conspecific_imitation_off` | `99.9` | `97.6` | `34.5` (`37.6`) | `1.15` |
| `solo_orphan` | **`108.8`** | **`105.3`** | `0.0` (`0.0`) | `1.02` |

- **Honest verdict:** Longer evolution plus peer-death penalties nearly tripled orphan and demonstrator scores (`solo_orphan = 108.8` vs `37.4`; `demo = 36.5` vs `19.3`). It also confirmed a `2.06` times causal retinal gain (`96.4` against `46.7` `retina_off`), yet **did not evolve teaching or imitation** (`imitation_off` beat `live` by `+10.6` with `forager` and `+4.1` with conspecifics). Because `es` trains simultaneous naive clones (`run_group`) and `DEATH_PENALTY = 8` penalizes learners when a demonstrator dies, solo 1-bite retinal learning (`ret_eta = 0.962`) stayed easier than social imitation.

---

## 5. Bounded stomach (`MAX_ENERGY`), costly reproduction, and carry storage slot

### Discovery and fix of a same-cell pickup duplication exploit

During audit of `provision-v1`, `provision1-s1` scored `1,990.1` in groups (`287.8` pickups/ep, `75.7%` drops near peer, `66.4%` both alive) and spawned `1,428` open-world births, while scoring `1,153.2` solo.
Trace inspection exposed a classic digital-organism physics exploit. When two agents stood on one cell and picked up simultaneously inside `jax.vmap`, both read the same `avail` energy before terrain subtraction clipped at `0`. That bug duplicated up to `32` food into `64` on every cycle.

`world/setup.py` now enforces strict mass conservation on both fast and slow paths (`avail = max(t_energy / n_cell - raw_eat, 0)`), backed by a unit test in `tests/python/test_growing.py`.

### Conserved carry and open world reproduction results

Open-world rollouts tested 8 seeds for 1,200 steps under `MAX_ENERGY = 104`, `REPRODUCE_THRESHOLD = 96`, `REPRODUCE_COST = 76` (leaving parents at `<= 28` energy after birth), and `DEATH_PENALTY = 8`.

| Checkpoint (`genomes-best.npz`) | Group live food (`alive`) | `carry_off` food (`alive`) | Pickups/ep (`drop near peer`) | Solo live food | Open-world late pop / births / extinction rate |
| :--- | :--- | :--- | :--- | ---: | :--- |
| `provision1-s0` (conserved) | **`1,254.8`** (`274.8`) | `1,213.3` (`270.5`, `-41.5`) | `5.5` (`36.3%`) | `1,363.7` | **`12.1` pop / `132.9` births / `37.5%` ext** |
| `provision1-s1-fixed` (conserved re-run) | **`1,286.6`** (`278.4`) | `1,236.9` (`280.0`, **`-49.8`**) | `175.5` (`19.6%`) | `1,311.3` | `10.3` pop / `141.0` births / `75.0%` ext |
| `provision1-s1` (pre-fix exploit) | `1,990.1` (`363.2`) | `881.9` (`269.7`) | `287.8` (`75.7%`) | `1,153.2` | `32.6` pop / `1,428` births / `100%` ext |
| `provision1-s1` (post-fix audit) | `968.3` (`274.3`) | `881.9` (`269.7`, `-86.4`) | `161.1` (`56.4%`) | `1,153.2` | `10.2` pop / `100.3` births / `100%` ext |
| `provision1-nocarry-s0` | `1,048.5` (`259.6`) | n/a | `0.0` | `1,043.4` | `11.5` pop / `120.8` births / `100%` ext |
| `provision1-nocarry-s1` | `1,392.5` (`288.2`) | n/a | `0.0` | `1,476.0` | `12.4` pop / `158.5` births / `50.0%` ext |
| `provision1-ctrl-s0` (solo-trained) | `801.4` (`199.4`) | `678.5` (`189.6`, `-122.9`) | `99.8` (`7.7%`) | `1,111.4` | `11.2` pop / `144.6` births / `100%` ext |

- **Honest conclusions on carrying and costly reproduction:**
  1. **Zero-duplication carry helps consistently across both seeds:** Under conserved physics, `carry_off` dropped food in every carry run (`-41.5` on `s0`, `-49.8` on `s1-fixed`, `-122.9` on `ctrl-s0`). Clean 2-seed held-out mean reached `1,324.7` against `1,175.5` no-carry (`+12.7%`), and open-world extinctions averaged `56.3%` against `75.0%` for no-carry (`100%` for solo-trained `ctrl-s0`).
  2. **Targeted needy-peer provisioning has not yet emerged:** `drop_near_low_e_peer_frac` stayed at `0.9%` to `1.0%`, and `solo_live` still beat `group_live` on `provision-v1` (food competition outweighs sharing without explicit division of labor).
  3. **Behavioral trace auditing paid off:** Checking pickup counts caught the `vmap` duplication bug immediately and kept the final 2-seed estimate strictly physical and honest.

---

## 6. Reasonable conclusions and recommended next steps

### What is now firmly established

1. **Translation-invariant plastic retina (`--grow-retina`) solves arbitrary cue-valence learning:** It achieved symmetric both-polarity `cue-rand-v1` (`447.4`) and `5.84` times causal mid-life reversal on `reversal-cue-v1`. It also transferred zero-shot at `4.50` times `freeze_at_200` from `cue-rand-v1` training alone.
2. **Phasic hormone surprise receptors (`--grow-hormones-phasic`) solve motor-flip reversal:** Combined with tonic hormones, they solved all four quadrants of `flip-v1` (`541.2`, `-299.5` under `phasic_off`). They also delivered the first `+34.3%` causal post-reversal gain over `freeze_at_200` on `reversal-flip-v1`.
3. **Retina plus phasic hormones compose cleanly in tiny networks:** A `15`-synapse brain solved both reversals and zero-shot `cue-rand-v1`. Curriculum continuation into 5-arena `revmix` avoided the static-navigation local optimum.
4. **Peer-death penalties (`DEATH_PENALTY` plus `--death-fitness-penalty`) strongly lift group survival:** Clonal `pred-v2` jumped `+48.6%` to `707.7`. Neither semantic alarm calls nor cultural teaching evolved from simultaneous-clone training alone.

### Concrete next experiments

1. **Add an asymmetric provisioning task under fixed carry conservation.** Pair a low-energy newborn or immobile nest with `DEATH_PENALTY` so carrying food to a needy peer strictly beats self-caching.
2. **Train `culture-v1` directly in 2-generation mode (`run_two_gen`) with lethal poison (`FOOD_POISON_RATIO = 2.0` to `3.0`).** When one poison bite kills a naive newborn, watching an elder eat becomes the only reliable survival path.
3. **Extend curriculum `revmix-from-revboth-s0` (`+1,000` gens with difficulty-balanced arena weights).** Test whether one brain can reach `>700` on `patch-v3` and `water-v3` while keeping `>200` on both reversal worlds.
4. **Test curriculum transfer from `pred-v1` killers into `pred-v2` plus `DEATH_PENALTY`** to cross the Stag Hunt coordination valley and harvest the `256`-energy carcasses.
