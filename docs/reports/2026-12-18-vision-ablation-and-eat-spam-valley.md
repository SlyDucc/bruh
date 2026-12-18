---
type: Reference
title: "Foveated ray vision ablations and the eat-spam local optimum"
description: "Documents ray-sensor fixes in pull request 298, counterfactual vision ablations across non-hardcoded evolution and curriculum experiments, and retinal separability limits."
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

Counterfactual vision ablations on [pull request 298](https://github.com/SlyDucc/bruh/pull/298) show four main findings.
First, four concrete bugs in the initial ray prototype weakened visual signal and broke the scripted `ReactiveForager` baseline.
Fixing those bugs in commit `d02d952` raises `ReactiveForager` on `arid 48 x 16 x 48` from `3.125` to `102.500` (`+127.8%` over patch vision `45.000`).
When food disappears from observations, `ReactiveForager` drops from `75.63` to `0.00`, which confirms that the ray sensor works.

Second, direct evolution without a curriculum on bumpy `ecosystem` or `arid` terrain ignores food visually.
Those runs fall into blind `eat` spam (often `62–100%` eat rate) or zero-eat collapse (`0%`).
Third, growing-environment curriculum transfer from a flat soil arena to 3D `ecosystem` yields the first zero-backprop `GrowingBrain` agents with real spatial ray steering.
They score `198.75` normal vs `61.88` `food_as_air` on flat worlds, and `46.88` vs `29.06` constant rays on `ecosystem`.
Fourth, retinal analysis shows why those pre-attention agents steer toward solid silhouettes instead of food colors.
`plant`, `fruit`, and `seed` span wide `(R, G)` corners that overlap `sand`, `rock`, `wood`, and `soil`, while `GrowingBrain` uses a bias-free retina (`tanh(spatial @ ret_w)`) with zero active hidden neurons.

## Bugs identified and fixed in pull request 298

Auditing the initial `feat/foveated-rays-evolvable-retina` branch (`e133554`) against its `arid 48 x 16 x 48` and `ecosystem 32 x 16 x 32` champions exposed four bugs.
Commit `d02d952` resolves all four bugs on the pull request branch.

1. **Steep ray pitch angles missed terrain food.**
   `PITCH_ANGLES_DEG = (-18.0, 0.0, 18.0)` sent all nine upward rays into empty sky and hit the floor two cells ahead on downward rays.
   In the 250-spot biome sweep on `arid 48 x 16 x 48` (seed `31000`, best cardinal facing), `48.3%` of spots saw edible food (`51.7%` saw zero).
   Upward `+18` degree rays hit zero edible cells (`12` down, `207` level, `0` up).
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
Five sensing interventions change observations while keeping real food present in the world physics:

- **`normal`:** unmodified observations.
- **`food_invisible` (`food_as_sand`):** replaces every edible material with `sand` inside `sense_all` only; agents can still eat real food if they bump into it.
- **`food_as_air`:** replaces every edible material with `air` inside `sense_all` only, which deletes both color and solid-silhouette cues on flat floors.
- **`const_sand_rays`:** replaces all 27 ray vectors with a fixed `sand` vector at distance 5 (zero spatial ray information, constant DC level preserved).
- **`blind`:** zeroes all 54 spatial slots and `aim_features`.

A genuine visual forager must drop sharply under both `food_invisible` and `const_sand_rays`.
`ReactiveForager(vision_rays=True)` confirms this diagnostic on `arid 48 x 16 x 48`: `normal = 75.63` (`alive = 403.2`), `food_invisible = 0.00` (`100.0%` zero-food, `alive = 337.5`).

## Ablation results across eight baseline and direct-evolution runs

All evolved runs keep zero hardcoded spatial pooling, steering rules, or material names.
Every run uses the `d02d952` fixed ray sensor except the two pre-fix prototype baselines (`e133554`, local run IDs `be04188` and `0f0c122`) at the top of the table.

| Run and method | Biome | Best eval | `normal` | `food_invisible` | `const_sand_rays` | `blind` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Pre-fix `arid48` rays (run `be04188`, `MemorySelection`, 200g) | `arid` | 79.69 | 43.44 | **49.06** | **62.19** | 1.88 (`no_rays` 5.63) |
| Pre-fix `ecosystem` rays (run `0f0c122`, `MemorySelection`, 200g, 500s) | `ecosystem` | 399.22 | 156.88 | — | 156.88 (`no_rays`) | **142.50** |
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
   Burning `100` starting energy in roughly 22 to 45 steps of `eat` spam (at `eat_cost = 4.0` or `2.0`) for one `+40` plant still beats every zero-food explorer.
   That advantage collapses the population into the eat-spam basin by generation 15.

## Follow-up non-hardcoded directions

Testing each proposed direction on GPU (`eat_cost = 2.0` or `4.0`, `move_cost = 0.5`, `turn_cost = 0.25`, 8 holdout seeds) separates credit-assignment limits from environment and architecture limits.
The PPO probe uses backprop only as a diagnostic upper bound to test sensor learnability.
Every following agent-candidate experiment stays strictly zero-backprop and zero-hardcoding ([ADR 0003](../adr/0003-growing-hebbian-agents-and-environment.md)).

| Direction and setup | Eval world | `normal` | `food_as_sand` | `food_as_air` | `const_sand_rays` | `blind` | `eat_rate` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| PPO diagnostic (`food - action_cost`, `eat=2.0`, 200 upd) | `ecosystem` | 0.00 | 0.00 | — | 0.00 | 0.00 | 0.0% |
| PPO diagnostic (pure `food/40`, `eat=2.0`, 240 upd) | `ecosystem` | **56.88** | 79.69 | — | **17.81** | 17.19 | 26.8% |
| Net-eat ES (`GrowingBrain`, `food - 4*eats`, 150g) | `ecosystem` | 0.00 | 0.00 | — | 0.00 | 0.00 | 0.0% |
| Stage 2 toxic-vs-edible ES (`GrowingBrain`, `eat=2.0`, 120g) | Stage 2 `chem_a` | **210.94** | **185.63** | — | **157.50** | 61.88 | 96.8% |
| MAP-Elites (`5 x 4` `eat_rate x disp`, `eat=4.0`, 200g) | `ecosystem` | 10.94 | 7.19 | — | 9.06 | 1.25 | 5.1% |
| Evolved 2D/3D Conv ES (`2,107` params, `eat=2.0`, 200g, best) | `ecosystem` | 50.63 | 47.50 | 54.69 | 46.25 | 0.00 | 75.9% |
| Local `TD(lambda)` dopamine ES (inherited + lifetime `w_v`, 150g) | `ecosystem` | 15.63 | 21.88 | 18.44 | 12.19 | 13.75 | 62.3% |
| Local `TD(lambda)` dopamine ES (zero-init lifetime `w_v`, 150g) | `ecosystem` | 25.94 | 27.50 | 25.00 | 22.81 | 9.38 | 93.8% |
| Curriculum A1 (flat soil, 36 foods, `eat=2.0`, 120g) | Flat | **198.75** | 190.94 | **61.88** | **101.88** | 0.63 | 91.8% |
| Curriculum B1 (A1 transferred to 3D `ecosystem`, 120g, final) | `ecosystem` | **46.88** | 48.44 | **37.19** | **29.06** | 19.69 | 90.0% |
| Curriculum A2 (flat + 108 `sand`/`rock`/`wood` distractors, 140g) | Flat + dist | **114.69** | 122.19 | 105.31 | **71.56** | 0.00 | 99.9% |
| Curriculum B2 (A2 transferred to 3D `ecosystem`, 120g, final) | `ecosystem` | **55.63** | 67.81 | **46.25** | **42.81** | 0.00 | 99.8% |
| Retinal bias `ret_b` only (0 hidden, `3,185` conns, A2, 140g, best) | Flat + dist | 40.31 | 33.44 | 37.50 | 25.63 | 5.31 | 88.4% |
| Retinal bias `ret_b` + 16 hidden (`7,569` conns, A2 -> B2, final) | `ecosystem` | 33.13 | 34.38 | 35.63 | 30.63 | 33.13 | 89.2% |
| `OpticTectum` 300g A2 -> B2 (`2,827` params, `eat=2.0`, final) | `ecosystem` | **47.19** | **37.81** | **30.94** | **23.13** | 17.50 | 92.1% |
| `OpticTectum` 160g direct (no curriculum, `eat=2.0`, best) | `ecosystem` | 31.25 | 34.06 | 25.00 | 29.38 | 10.94 | 96.1% |
| `OpticTectum` 600g A2 (300g, zero-shot, `eat=2.0`) | `ecosystem` | **43.75** | **34.69** | 37.81 | **30.00** | 23.13 | 92.9% |
| `OpticTectum` 600g B2 (`eat=2.0`, final) | `ecosystem` | **58.44** | 66.88 | **55.63** | **50.63** | 29.38 | 65.0% |
| `OpticTectum` 600g B2 best (ADR 0028 std costs, 1,000s) | `ecosystem` | **101.25** | **79.69** | **92.19** | **78.44** | **47.50** | 51.4% |

Key findings from these follow-up tests:

- **Double-sided eat cliff:** Subtracting wasted `eat` cost (`food - 4 * eat_attempts`) flips ES from the `100%` eat-spam wall straight to the `0%` zero-eat wall by generation 15 (`0.00` holdout food).
  Subtracting `move_cost + turn_cost` in PPO similarly collapses agents to standing still (`alive = 354.5`, `food = 0.00`).
- **Per-step credit assignment learns ray navigation:** Pure-food PPO (`eat_cost = 2.0`) avoided 95% eat-spam (`26.8%`) and dropped `3.2x` under `const_sand_rays` (`56.88 -> 17.81`).
  This confirms that the fixed ray sensor is learnable on `ecosystem`.
- **Architecture and local TD do not bypass cold-start sparse terrain:** Both the 2D/3D Conv (`food_as_air = 54.69 > normal = 50.63`) and local `TD(lambda)` (`15.63` / `25.94`) stayed in eat-spam on `ecosystem`.
  MAP-Elites kept low-`eat_rate` niches alive (`5.1%`).
  However, 4-seed noise let lucky-spawn outliers (`disp = 2.6`) fill the archive (`10.94` holdout).
- **Growing-environment curriculum unlocks zero-backprop ray steering:** Evolving `GrowingBrain` on a flat soil floor (Curriculum A1) produced **3.2x visual steering**.
  Holdout scores dropped from `198.75` normal (`0.0%` zero-food) to `61.88` under `food_as_air` and `101.88` under `const_sand_rays`.
  Transferring A1 to 3D `ecosystem` (B1) gave the first zero-backprop `GrowingBrain` on `ecosystem` that drops sharply under constant rays (`46.88 -> 29.06`, `-38%`, both near `90%` `eat_rate`).
- **Optic-Tectum attention + curriculum unlocks color discrimination:** Hit-gated scene contrast and plastic WTA salience heads (`3` far, `2` near) solved 3D `ecosystem` under `A2 -> B2` transfer.
  Results depend on curriculum transfer and checkpoint selection.
  Direct evolution without a curriculum (`160g direct`) stayed color-blind (`food_as_sand = 34.06 > normal = 31.25`).
  The `600g B2` final checkpoint at `eat_cost = 2.0` also scored higher under `food_as_sand` (`66.88` vs `58.44`), even though `eat_rate` dropped to `65.0%` and `const_sand_rays` fell to `50.63`.
  By contrast, at 300 generations (`eat_cost = 2.0`), scores dropped from `47.19` normal to `37.81` (`food_as_sand`, `-20%`), `30.94` (`food_as_air`, `-34%`), `23.13` (`const_sand_rays`, `-51%`), and `17.50` (`blind`, `-63%`).
  At 600 generations under standard [ADR 0028](../adr/0028-turn-and-eat-costs.md) costs (`1,000` steps), the `B2` best checkpoint scored `101.25` normal (`alive = 283.8`, `eat_rate = 51.4%`) vs `79.69` (`food_as_sand`, `-21.3%`), `78.44` (`const_sand_rays`, `-22.5%`), and `47.50` (`blind`, `-53.1%`).
  Inspecting the 600-generation ray salience logits confirmed zero-hardcoding specialization: `head0` (`+3.16`) and `head2` (`+5.44`) peaked on red `fruit`, while `head1` (`+0.00`) peaked on green `plant` over all non-edible terrain (`-0.59` to `-1.14`).

## Retinal separability and hidden-layer bottleneck

Curriculum A1 and A2 exposed why pre-attention runs steered toward solid silhouettes (`normal >> const_sand_rays`) while showing weak or absent color sensitivity.
A1 dropped steeply on `food_as_air` (`-68.9%`), whereas A2 dropped only `-8.2%`; `food_as_sand` stayed within `4%` on A1 and exceeded `normal` on B1, A2, and B2:

- The three edible materials in `ecosystem` sit in wide `(R, G)` corners (`plant = [0.28, 0.69, 0.31]`, `fruit = [0.88, 0.31, 0.28]`, `seed = [0.78, 0.67, 0.31]`).
  Non-edible terrain spans overlapping red and green values between them (`sand = [0.86, 0.75, 0.47]`, `rock = [0.51, 0.51, 0.53]`, `wood = [0.57, 0.41, 0.26]`, `soil = [0.43, 0.31, 0.20]`), although their blue values sit outside the narrow edible blue band (`0.28–0.31`).
  `seed` and `sand` are only `0.19` apart in 5D material space.
- `GrowingBrain` encodes each cell as `tanh(obs.spatial @ ret_w)` with no retinal bias term, and `matter_brain_config` starts with zero active hidden neurons (`node_mask[:64] == 0.0`).
- Fitting a multi-distance linear readout over ray hits (`d in {1, 5, 15}`) plus sky misses (`all zeros`) shows that a 1-channel retina cannot separate `{plant, fruit, seed}` from non-edible matter (`margin = -0.070`).
  With 4 retinal channels, adding a retinal bias (`tanh(spatial @ ret_w + ret_b)`) cuts peak non-edible response fourfold (`+0.275 -> +0.066`) and widens the edible margin from `+0.545` to `+0.690` (`tanh(relu(...))` scored worse at `+0.038`).
- Testing `ret_b` directly under ES on Curriculum A2, however, performed worse than the bias-free 0-hidden baseline (`114.69`).
  Adding `ret_b` + 16 dense hidden neurons (`7,569` connections) drowned the 32-pair ES gradient and collapsed to blind behavior (`24.06` vs `26.88` blind on A2; `33.13` vs `33.13` blind on B2).
  Adding `ret_b` alone (0 hidden, `3,185` connections) scored `40.31` best (`33.44` `food_as_sand`, `25.63` `const_sand_rays`) and `34.69` final (`39.06` `food_as_sand`), because a uniform `ret_b` injects a non-zero DC value (`tanh(ret_b)`) onto every empty sky ray.

## Implications for next designs

None of the changes in this list hardcode steering or material rules:

- **Growing-environment curriculum:** Pre-evolve visual steering on flat arenas before transferring into bumpy 3D biomes, directly matching [ADR 0003](../adr/0003-growing-hebbian-agents-and-environment.md).
- **Hit-gated retinal bias or sparse hidden growth:** Keep empty sky rays at zero when testing retinal bias (`mask * tanh(spatial @ ret_w + ret_b)`).
  Grow hidden neurons gradually instead of initializing `7,569` dense ES weights at once.
- **Standardize the five-mode ablation:** Include `food_as_sand`, `food_as_air`, `const_sand_rays`, and `blind` checks alongside holdout scores before claiming visual food discrimination on future runs.

## Verification

Git ignores `runs/`, so raw Stage 1 checkpoints stay local.
Follow-up code from this study lives in [pull request 300](https://github.com/SlyDucc/bruh/pull/300) (flat curriculum biomes) and [pull request 301](https://github.com/SlyDucc/bruh/pull/301) (counterfactual vision ablation utility).
Salience attention and hidden-cap upgrades live in [pull request 303](https://github.com/SlyDucc/bruh/pull/303) and [pull request 304](https://github.com/SlyDucc/bruh/pull/304).
The one-off PPO, MAP-Elites, Conv ES, and local `TD(lambda)` diagnostic probes were temporary local runs outside tracked `src/`.
The primary fixed-ray benchmark ran on commit `d02d952` of [pull request 298](https://github.com/SlyDucc/bruh/pull/298) using the CLI flags added in that pull request:

```bash
PYTHONPATH=$PWD/src .venv/bin/python -u experiments/evolve/stage1.py \
  --agents-per-world 8 --pop 64 --elites 8 --seeds 4 --eval-seeds 4 --eval-every 10 --holdout-seeds 8 \
  --physics-ticks 1 --steps 4000 --grid 48 16 48 --gens 200 --seed 0 \
  --selection memory --lcb-weight 0.15 --environment arid --spawn spread \
  --mut-std 0.05 --survival-weight 0.05 \
  --vision-rays --vision-range 24 --retina-channels 6 --evolve-retina --retina-init-channels 2 \
  --out-dir runs/stage1-8agents-1tick-200g-s0-mem-arid48-rays-fix
```

All pull request 298 checks passed on commit `d02d952` (`780 passed, 99 skipped`, `ruff`, `check_code_size.py --require-empty`, and all 7 GitHub CI jobs).
Commit `ce1eb05` added a follow-up fix for diagonal `ReactiveForager` livelock.
