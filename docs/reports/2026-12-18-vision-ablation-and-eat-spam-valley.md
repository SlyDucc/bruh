---
type: Reference
title: "Foveated ray vision ablations and the eat-spam local optimum"
description: "Documents ray-sensor fixes in pull request 298 and counterfactual vision ablations across six non-hardcoded Stage 1 experiments."
status: active
tags: [evolution, foraging, vision, rays, ablation, selection]
generated:
  by: human+agent
  at: "2026-12-18T16:00:00Z"
sources:
  - id: adr-0003
    title: "ADR 0003: growing Hebbian agents in a growing environment"
    resource: ../adr/0003-growing-hebbian-agents-and-environment.md
  - id: adr-0013
    title: "ADR 0013: evolution curriculum in the material world"
    resource: ../adr/0013-matter-evolution-curriculum.md
  - id: adr-0026
    title: "ADR 0026: selection under noisy fitness"
    resource: ../adr/0026-selection-under-noisy-fitness.md
  - id: adr-0028
    title: "ADR 0028: energy costs for turning and eating"
    resource: ../adr/0028-turn-and-eat-costs.md
  - id: report-1000g
    title: "Stage 1 foraging over 1,000 generations with eight agents and generation selection"
    resource: 2026-12-17-stage1-8agents-1000-generations.md
  - id: pr-298
    title: "Pull request 298: opt-in foveated 27-ray vision and evolvable multi-channel retina"
    resource: https://github.com/SlyDucc/bruh/pull/298
stale_after: "2027-06-18"
---

# Foveated ray vision ablations and the eat-spam local optimum

Counterfactual vision ablations on [pull request 298](https://github.com/SlyDucc/bruh/pull/298) show two separate findings.
First, three concrete bugs in the initial ray prototype weakened visual signal and broke the scripted `ReactiveForager` baseline.
Fixing those bugs in commit `d02d952` raises `ReactiveForager` on `arid 48 x 16 x 48` from `3.125` to `102.500` (`+127.8%` over patch vision `45.000`).
When food disappears from observations, `ReactiveForager` drops from `75.63` to `0.00`, which confirms that the ray sensor works.

Second, across six non-hardcoded evolution experiments, evolved `GrowingBrain` agents still ignore food visually and rely on blind roaming plus `eat` spam.
Replacing every edible cell with `sand` inside observations leaves evolved scores unchanged or higher across both `MemorySelection` and `OpenAI-ES`.
The underlying cause is a deceptive fitness valley in Stage 1 where gross-food selection rewards high-rate `eat` spam from generation 0.

## Bugs identified and fixed in pull request 298

Auditing the initial `feat/foveated-rays-evolvable-retina` branch (`e133554`) against its `arid 48 x 16 x 48` and `ecosystem 32 x 16 x 32` champions exposed four bugs.
Commit `d02d952` resolves all four bugs on the pull request branch.

1. **Steep ray pitch angles missed terrain food.**
   `PITCH_ANGLES_DEG = (-18.0, 0.0, 18.0)` sent all nine upward rays into empty sky and hit the floor two cells ahead on downward rays.
   Across 287 spawn cells within 24 voxels of food on `arid 48 x 16 x 48` (seed `31000`, best cardinal facing), 53.3% saw zero edible cells.
   Upward `+18` degree rays hit zero edible cells across all 287 spots (`12` down, `207` level, `0` up).
   Switching to `PITCH_ANGLES_DEG = (-6.0, 0.0, 6.0)` and `YAW_ANGLES_DEG = (-50.0, -32.0, -18.0, -8.0, 0.0, 8.0, 18.0, 32.0, 50.0)` lifts `arid` visibility from `48.3%` to `60.5%` and raises edible ray hits from `219` to `400` (`127 / 203 / 70`).
2. **Slot-8 `hit_flag` created a constant retinal DC offset.**
   The near patch and `aim_features` store `sound` in channel 8, whereas `rays.py` placed `hit_flag = 1.0` in channel 8.
   Because both views share one plastic matrix `ret_w` trained on `aim_features`, evolution assigned large negative weights to `ret_w0[8, :]` (`-0.653`, `-0.492`, `-0.476`).
   Every ray hit then produced a near-identical negative vector regardless of material (`sand` and `fruit` differed little), turning rays into a constant motor bias.
   Zeroing channel 8 on ray hits deletes this collision while keeping `proximity` in channel 7.
3. **Scripted `ReactiveForager` misread ray slots as a `3 x 3 x 3` cube.**
   In ray mode, `ReactiveForager` decoded `spatial[27:]` as `(forward, up, right)` offsets and chased `sand` under its `exp(-4 * dist)` tolerance.
   Its `arid 48 x 16 x 48` score collapsed from `45.000` (patch) to `3.125` (rays).
   Adding `ReactiveForager(vision_rays=True)` with ray direction mapping and sharper RGB matching (`exp(-16 * dist)`) restores an honest baseline of `102.500`.
4. **Retina mask gaps in `mutate.py` and `synapses.py`.**
   Deleting an active retinal channel when all channels held synapses wiped out wired synapses and dropped `syn_mean` from `16.0` to `7.2`.
   Restricting `_del_retina_channel` to unused channels (`0` synapses) prevents bulk synapse loss, and applying `ret_mask` in `_setup_dense_state` and `_list_grow` closes a RigL mask leak.

## Ray geometry benchmark across biomes

The geometry sweep tests 250 sampled safe spawn cells per biome on seed `31000` within `[2, 24]` voxels of edible food, facing the nearest food cardinal direction.
Each cell reports the share of spots with at least one edible ray hit and the total edible hits per pitch band `(down / level / up)`.

| Ray geometry | Mean hit share | `arid` (`48x16x48`) | `ecosystem` (`32x16x32`) | `forest` (`32x16x32`) | `highlands` (`32x16x32`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Old `(-18, 0, +18)` | 69.6% | 48.3% (`12/207/0`) | 54.6% (`23/263/65`) | 89.9% (`23/335/15`) | 85.5% (`57/223/192`) |
| Shallow `(-8, 0, +8)` | 69.8% | 55.5% (`100/207/60`) | 62.3% (`123/263/197`) | 88.6% (`234/335/221`) | 72.7% (`184/223/251`) |
| Shallow `(-6, 0, +6)` | 70.4% | 59.7% (`127/207/72`) | 63.8% (`152/263/223`) | 88.0% (`265/335/257`) | 70.3% (`193/223/236`) |
| Chosen `(-6, 0, +6)` + mid yaws | **71.8%** | **60.5%** (`127/203/70`) | **64.7%** (`154/271/216`) | **90.5%** (`279/338/266`) | 71.5% (`196/226/237`) |

## Counterfactual vision ablation protocol

Headline food scores alone cannot distinguish visual steering from blind sweeping or DC motor bias.
Each ablation runs eight unseen [ADR 0026](../adr/0026-selection-under-noisy-fitness.md) holdout worlds (`31000` through `31007`, eight agents per world, `physics_ticks = 1`, `1,000` steps unless noted).
Four sensing interventions change observations while keeping real food present in the world physics:

- **`normal`:** unmodified observations.
- **`food_invisible`:** replaces every edible material with `sand` inside `sense_all` only; agents can still eat real food if they bump into it.
- **`const_sand_rays`:** replaces all 27 ray vectors with a fixed `sand` vector at distance 5 (zero spatial ray information, constant DC level preserved).
- **`blind`:** zeroes all 54 spatial slots and `aim_features`.

A genuine visual forager must drop sharply under both `food_invisible` and `const_sand_rays`.
`ReactiveForager(vision_rays=True)` confirms this diagnostic on `arid 48 x 16 x 48`: `normal = 75.63` (`alive = 403.2`), `food_invisible = 0.00` (`100.0%` zero-food, `alive = 337.5`).

## Ablation results across six non-hardcoded experiments

All evolved runs keep zero hardcoded spatial pooling, steering rules, or material names.
Every run uses the `d02d952` fixed ray sensor except the two pre-fix baselines at the top of the table.

| Run and method | Biome | Best eval | `normal` | `food_invisible` | `const_sand_rays` | `blind` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Pre-fix `arid48` rays (`be04188`, `MemorySelection`, 200g) | `arid` | 79.69 | 43.44 | **49.06** | **62.19** | 1.88 (`no_rays` 5.63) |
| Pre-fix `ecosystem` rays (`0f0c122`, `MemorySelection`, 200g, 500s) | `ecosystem` | 399.22 | 156.88 | — | 156.88 (`no_rays`) | **142.50** |
| Fixed rays (`d02d952`, `MemorySelection`, `init_conns=16`, 200g) | `arid` | 91.02 | 73.44 | **70.00** | **66.56** | 55.63 (`no_rays`) |
| Fixed rays + dense start (`MemorySelection`, `init_conns=512`, `ret=4`, 120g) | `arid` | 27.81 | 16.88 | **21.88** | 10.00 | 10.31 |
| Fixed rays + RigL (`MemorySelection`, `init_conns=64`, `lifetime_rigl=True`, 120g) | `arid` | 41.64 | 37.50 | 27.19 | **36.88** | 5.63 |
| Fixed rays + `OpenAI-ES` CRN (`init_conns=dense`, `ret=4`, 150g) | `ecosystem` | 251.88 | 149.38 | **196.25** | **151.56** | 1.25 |
| `OpenAI-ES` CRN + strict costs (`eat=4.0, move=0.5, turn=0.25`, 150g) | `ecosystem` | 20.63 | 18.13 | **26.25** | **20.31** | 0.94 |
| `OpenAI-ES` CRN + strict costs + real `M(t)` action loss (150g, 800s) | `ecosystem` | 18.75 | 20.94 | 14.06 | **23.44** | 14.69 |

Circuit inspection explains the scores:

- The pre-fix `arid48` champion (`18` synapses) wired 8 of its 14 ray synapses to `+18` degree sky rays and had only 1 synapse into `out[turn]`.
  Hormone biases (`||hormone_rec_bias|| = 6.55`) pinned `int:eat` at `+0.884` (`91.0%` eat rate) while ray DC drove `side` at `-0.861` (`94.9%` of steps).
- The fixed-ray `arid48` champion (`eval_plastic = 91.02`, `holdout_plastic = 69.10`) shrank to **8 synapses total**: zero synapses into `out[turn]`, zero into `out[int:eat]`, `scalar[2] -> out[fwd]`, and `scalar[1] (health) -> out[side]`.
- The `ecosystem` `OpenAI-ES` champion (`eval = 251.88`) learned to use near vision to keep moving (`blind = 1.25`) while ignoring food completely (`food_invisible = 196.25` exceeds `normal = 149.38`).

## Action-cost sweep and the eat-spam fitness valley

Evaluating the blind `ecosystem` champion (`0f0c122`) against `ReactiveForager(vision_rays=True)` on `ecosystem 32 x 16 x 32` (8 holdout seeds, 1,000 steps) reveals why food-blind sweeping dominates under current [ADR 0028](../adr/0028-turn-and-eat-costs.md) defaults:

| Action costs | `BlindRoomba` (`0f0c122`) | `ReactiveForager(vision_rays=True)` |
| :--- | ---: | ---: |
| Current (`eat=0.1, move=0.35, turn=0.05`) | **203.44** (med `80.0`, alive `414.5`) | 175.94 (med `130.0`, alive `386.8`) |
| Higher (`eat=2.5, move=0.5, turn=0.25`) | 25.94 (med `0.0`, alive `67.8`) | **156.56** (med `120.0`, alive `286.9`) |
| Strict (`eat=4.0, move=0.5, turn=0.25`) | 20.31 (med `0.0`, alive `54.7`) | **156.56** (med `120.0`, alive `284.5`) |

Under current defaults, a completely blind eat-spammer outscores `ReactiveForager(vision_rays=True)` (`203.44` vs `175.94`).
Raising physical `eat_cost` to `4.0` cuts the blind eat-spammer tenfold (`203.44 -> 20.31`, lifetime `54.7` steps) while leaving selective visual foraging intact (`156.56`, `7.7x` higher).

However, evolving from scratch under `eat_cost = 4.0` still fell into the eat-spam local optimum (`eat_rate = 74.9%`, `best_eval = 20.63`).
Letting `reward_delta` include real action energy loss (`baseline = life_cost` only, so missed `eat` yields `M(t) = tanh(-4/8) = -0.46`) suppressed `eat_rate` to `0.1%` at generation 0 (`food = 0.00`).
By generation 30, evolution inverted the Hebbian plasticity signs (`abcde`) so negative `M(t)` amplified `eat_rate` back to `96–100%` (`best_eval = 18.75`, `normal = 20.94` vs `const_sand_rays = 23.44`).

Two mechanisms create this deceptive valley:

1. **Four-conjunction cliff for selective eating.**
   Selective eating needs four pieces at once: material discrimination in `ret_w`, 3D steering to food, exact `pitch`/`yaw` aiming, and `argmax == eat` only on food steps.
   Missing any single piece yields `0.00` food and zero fitness gradient, whereas blind `eat` spam scores non-zero food on generation 0.
2. **Gross-food fitness rewards burning starting energy.**
   Stage 1 scores gross `food_eaten` (`+40`), not net energy or reproduction.
   Burning `100` starting energy in 45 steps of `eat` spam for one `+40` plant still beats every zero-food explorer.
   That advantage collapses the population into the eat-spam basin by generation 15.

## Implications for next designs

None of the changes in this list hardcode steering or material rules:

- **Net-energy or hazard-penalized foraging:** Test Stage 2 toxic-vs-edible environments or net lifetime energy fitness.
  Indiscriminate `eat` spam then scores strictly worse than selective exploration.
- **Diversity preservation:** Protect low-`eat_rate` lineages with MAP-Elites or behavioral speciation.
  Early eat-spammers then cannot wipe out developing visual circuits in generations 0 through 15.
- **Learned spatial inductive bias or gradient credit assignment:** Test an evolved convolutional readout over the `(3, 9)` ray grid, or test policy-gradient / BPTT baselines.
  Both keep all weights learned and test whether shared spatial parameters cross the four-conjunction cliff.
- **Standardize the invisible-food ablation:** Include `food_invisible` and `const_sand_rays` checks alongside holdout scores before claiming visual navigation on future runs.

## Verification

Git ignores `runs/`, so raw Stage 1 checkpoints stay local.
The primary fixed-ray benchmark ran on commit `d02d952` of [pull request 298](https://github.com/SlyDucc/bruh/pull/298) with this command:

```bash
PYTHONPATH=$PWD/src .venv/bin/python -u experiments/evolve/stage1.py \
  --agents-per-world 8 --pop 64 --elites 8 --seeds 4 --eval-seeds 4 --eval-every 10 --holdout-seeds 8 \
  --physics-ticks 1 --steps 4000 --grid 48 16 48 --gens 200 --seed 0 \
  --selection memory --lcb-weight 0.15 --environment arid --spawn spread \
  --mut-std 0.05 --survival-weight 0.05 \
  --vision-rays --vision-range 24 --retina-channels 6 --evolve-retina --retina-init-channels 2 \
  --out-dir runs/stage1-8agents-1tick-200g-s0-mem-arid48-rays-fix
```

All pull request 298 checks passed on commit `d02d952` (`780 passed, 99 skipped` plus `39 passed, 2 skipped` after the `foraging_eval.py` stub fix, `ruff`, `check_code_size.py --require-empty`, and all 7 GitHub CI jobs).
