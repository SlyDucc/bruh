---
type: ADR
title: "0011: a roadmap to higher agent intelligence"
description: "Defines operational intelligence measures, diagnoses the five scaling bottlenecks, and ranks the next experiments across search, brain plasticity, environments, and compute."
status: accepted
tags:
  - architecture
  - roadmap
  - benchmark
  - plasticity
  - evolution
  - open-endedness
generated:
  by: human+agent
  at: "2026-12-09T23:58:00Z"
sources:
  - id: poet
    title: "Paired Open-Ended Trailblazer (POET)"
    resource: https://arxiv.org/abs/1901.01753
  - id: paired
    title: "Emergent Complexity and Zero-shot Transfer via Unsupervised Environment Design"
    resource: https://arxiv.org/abs/2012.02096
  - id: accel
    title: "Evolving Curricula with Regret-Based Environment Design"
    resource: https://arxiv.org/abs/2203.01302
  - id: jaxued
    title: "JaxUED: A simple and useable UED library in Jax"
    resource: https://arxiv.org/abs/2403.13091
  - id: doya-neuromodulation
    title: "Metalearning and neuromodulation"
    resource: https://doi.org/10.1016/s0893-6080(02)00044-8
  - id: genomic-bottleneck
    title: "Testing the Genomic Bottleneck Hypothesis in Hebbian Meta-Learning"
    resource: https://arxiv.org/abs/2011.06811
stale_after: "2027-06-09"
---

# ADR 0011: a roadmap to higher agent intelligence

- **Status:** Accepted
- **Date:** 2026-12-09
- **Changes:** Supersedes [ADR 0010](0010-communication-curriculum.md). The communication levels and controls of ADR 0010 stay as step 5 of this roadmap, in the new order. This ADR also extends [ADR 0003](0003-growing-hebbian-agents-and-environment.md), [ADR 0005](0005-cooperative-ecosystem-design.md), and [ADR 0006](0006-evolved-artificial-hormones.md).

## Context

Evolved `GrowingBrain` agents now solve fast reactive foraging, obstacle avoidance, and 1-step online rule reversals:

- **Sparse plastic foraging:** `es-grow-patch3-rigl-list-s0` (`experiments/representation-comparison.json`) reaches `1,002.3` on `patch-v3` and `683.2` on unseen `water-64-v2` at `1.04` seconds for each generation.
- **Sensory cue reversal:** `es-grow-overnight-cuerand-retina-s0-2000` ([2026-12-03 report](../reports/2026-12-03-overnight-experiments.md)) scores `447.4` symmetrically on `cue-rand-v1` and transfers zero-shot to `reversal-cue-v1` at `4.50` times `freeze_at_200`.
- **Motor reversal:** `es-grow-overnight-revflip-hrm4-s0` solves all four `flip-v1` quadrants (`541.2`, `-299.5` under `phasic_off`) and beats `freeze_at_200` by `+34.3%` on `reversal-flip-v1`.
- **Compact composition:** `es-grow-overnight-revboth-ret-hrm4-s0` solves both reversals and zero-shot `cue-rand-v1` (`252.8`) with `15.0` synapses.

However, every test beyond reactive reflexes stalled across more than 100 GPU runs:

- **Coordination valleys:** `pred-v2` recorded `0.0` predator kills in every run despite `575.0` deterrent damage (`pred2-dp-stageA`).
- **Social learning:** `culture-v1` failed to evolve teaching; `imitation_off` beat live runs in every test (`66.9` against `55.1`, and `106.9` against `96.4`).
- **Referential communication:** `signal-cue-v1` (`2,000` generations), `scout-pred-v1`, six `scout-pred-v2` runs, and `recruit-v1` failed to produce repeatable content-bearing calls. In `recruit-v1`, 1 solo agent (`755`) matched the best group of 4 (`769`).
- **Multi-task generality:** Fresh 5-arena `revmix` collapsed into static navigation (`patch-v3 = 808.8`, `reversal-cue-v1 = 30.1`) unless manually seeded from `revboth`.
- **Low task ceiling:** A 140-line stateless heuristic (`ForagerBrain` in `brains/reference.py:104-250`) still sets the upper bound on almost every benchmark in `bench/arena.py`.

A higher score on one arena does not equal higher intelligence.
[ADR 0010](0010-communication-curriculum.md) adds valuable controls (`forager-oracle` against `forager-mute`, `-mute`, and 2-seed replication), but putting an 8-level communication ladder first skips missing individual cognition and search foundations.
All next steps keep the project hard rules: no hand-wired brain pathways, all randomness from seeds, and broad architecture or world changes only.

## Decision

### What "more intelligent" means and how to measure it

The project measures progress with a five-axis **intelligence profile** instead of one arena score.
An agent lineage becomes more intelligent only when it advances across these five axes without losing earlier skills.
Every score uses held-out seeds (`0..31`, top `8` genomes) with causal knockouts.

| Axis | Capability tested | Primary benchmarks | Causal proof and pass bar |
| :--- | :--- | :--- | :--- |
| 1. Rapid adaptation | Few-shot learning and mid-life re-learning in one life | `cue-rand-v1`, `reversal-cue-v1`, `reversal-flip-v1`, and a new `1,200`-step multi-reversal arena | `live / freeze_at_shift >= 2.0` times; symmetric across polarities and all 4 motor quadrants |
| 2. Working memory | Keep transient spatial or rule cues across `20` to `100` silent steps | New solo `memory-v1` (brief cue vanishes, target appears `30` to `60` steps later) | `state_reset` knockout (zero `state` and `hormones` during delay) drops food by `>= 30%` |
| 3. Delayed planning | Pay upfront energy or detour costs for rewards `30` to `100` steps later | New `cache-v1` (seasonal famine with `ALLOW_CARRY`) and `farm-v1` (`terrain_energy_gain`) | Beats stateless `ForagerBrain` by `>= 25%`; drops `>= 20%` under `learning_off` or `td_off` |
| 4. General transfer | Zero-shot transfer to unseen maps, rules, and feature pairs | Fixed 6-arena held-out battery (never in training): `water-64-v2`, `cue-rand-64`, unseen map benchmark (ADR 0008), both reversals, and held-out rule pairs | Score with **median** normalized share across all 6 arenas so easy maps cannot hide collapse |
| 5. Social intelligence | Synchronized group action and displaced referential signaling | `nut-v1`, `hunt-v1`, `taste-v1`, `lookout-v1`, `vocab-v1`, `where-what-v1` | `forager-oracle >= 1.5` times `forager-mute`, `msg_shuffled` drop `> 15%` on 2 seeds, and `full > -mute` |

Every milestone also runs a behavioral trace audit (as in `provision1-s1`, which exposed a same-cell `vmap` duplication bug) so simulator exploits never count as intelligence.

### Diagnosis of the five main bottlenecks

Evidence from the codebase and `runs/` isolates five bottlenecks that now cap brains at roughly `15` to `116` synapses.

#### 1. Search method (`es/search.py` and `brains/growing.py`)

- **No behavioral diversity archive:** `ArenaSearch.step` (`es/search.py:364-401`) runs plain `(32, 256)` truncation selection on one scalar mean. `select_elites` (`es/search.py:126-165`) reserves only `4` slots by structural size `(active_hidden, active_conns // 4)`, not by behavior. Truncation kills stepping stones in coordination valleys (`pred-v2` `0.0` kills) and sender-receiver valleys (`signal-cue1-retina-s0-2000`, where unused `ret_msg_w` drifted to `-4.54` before a sender edge formed).
- **Multi-task gradient drowning:** `MultiArenaSearch.step` (`es/search.py:460-465`) averages raw `food_share` across arenas. Easy arenas with large variance (`patch-v3`: `0%` to `7%`) swamp hard arenas (`reversal-cue-v1`: `0%` to `1.5%`), collapsing fresh `revmix` runs into static navigation.
- **Mutational error catastrophe and blind wiring:** `mutate_growing` (`brains/growing.py:529-559`) adds fixed `mut_std = 0.05` Gaussian noise to every continuous leaf at once. Perturbing every weight, hormone receptor, and learning scalar together stalls growth past roughly `100` synapses. Meanwhile, `_add_connection` (`brains/growing.py:405-423`) samples uniformly over all inactive pairs (probability under `0.0002` per child for one specific edge in `signal-cue-v1`).
- **Seed variance:** `8` random seeds per generation cause large fitness swings on `recruit-v1` (`fit best` jumps from `+130.2` to `-40.3` to `+429.1` in `runs/es-grow-recruit-v1-dense-s1.es.log:3-7`).

#### 2. Brain capacity, plasticity, and credit assignment (`brains/growing.py`)

- **No temporal-difference (`TD`) credit assignment:** `M(t)` uses instantaneous `net_dE` only (`brains/growing.py:1066-1068`). Between bites `M(t) = 0`, so actions `30` to `100` steps before a reward get blurred or zero credit. ADR `0003` listed a learned local value neuron (`delta = r + gamma V(next) - V(now)`), and the repo never built it.
- **Single global plasticity timescale:** `log_eta`, `logit_trace`, and `log_decay` are single scalars for the entire network (`brains/growing.py:800-802`). One brain cannot hold fast episodic memory alongside slow, stable navigation skills.
- **Sensory and social representation limits:** `GROW_RETINA` collapses 4 cell features into 1 scalar per cell (`brains/growing.py:1240`), hiding object type when food, water, and landmarks coexist. `obs.agents[:K]` concatenates distance-sorted neighbour slots (`brains/growing.py:914-931`), so crossing neighbours swap slots and scramble recurrent state and Hebbian traces.
- **One recurrent tick per step and steep size tax:** One CTRNN tick per world step (`brains/growing.py:1302-1303`) lags a 3-hop circuit by 2 full world steps. Fixed size costs (`0.0002` per synapse, `0.002` per hidden neuron) add `0.23` energy per step at `500` synapses and `64` hidden neurons, nearly doubling `LIFE_COST = 0.25`.

#### 3. Environment richness and horizon (`bench/arena.py`)

- **Short reactive episodes:** Every benchmark runs `400` steps (`bench/arena.py:441`) with `INITIAL_ENERGY = 32.0` and often `START_NEAR_FOOD = 1..3`. Agents die in `30` to `50` steps without immediate bites, leaving no time for exploration, map memory, or long-horizon investment.
- **Missing cognitive pressures:** Zero benchmarks test silent working memory (`20` to `100` steps), delayed payoff (`terrain_energy_gain` farming or seasonal famine caching), or multi-feature composition.

#### 4. Open-endedness and curriculum rigidity

- **Open-world selection stalled:** `train/loop.py` stayed at `0.03` skill (`docs/adr/0003`, line 291) because survival luck dominated `30` to `40` agents.
- **Static benchmark overfitting:** Fixed single-arena ES builds brittle specialists (`es-grow-patch3` scores `935.8` on `patch-v3` and `54.7` on `food-v1`). Without procedural environment generation, regret-based difficulty sampling, or archive-backed co-evolution, human-coded arenas cap agent complexity.

#### 5. Compute throughput

- **Unused 2.2 times speedup:** A 600-generation 4-agent dense float run (`es-grow-recruit-v1-dense-s1`) takes `148.7` minutes (`2.5` hours) on a rented 5080 (`$0.25` per hour). Yet `es-grow-patch3-rigl-list-s0` (`GROW_SYNAPSE_LEVELS = 15`, `GROW_SYNAPSE_SLOTS = 256`, `experiments/representation-comparison.json`) runs `2.24` times faster (`1.04` against `2.33` seconds per generation) and scores `+21%` higher (`1,002.3` against `826.7`). Running dense float matrices with flat 8-seed scoring wastes 3 to 4 times the GPU budget.

### Ranked roadmap of next steps

Steps run in dependency order.
Compute estimates use a vast.ai 5080 (`$0.25` per GPU hour) after Step 1 cuts run times by at least `2.5` times.

#### Step 1: make synapse-list level brains and 2-stage seed racing the default engine

- **Hypothesis:** `GROW_SYNAPSE_LEVELS = 15` and `GROW_SYNAPSE_SLOTS = 256..512` work with hormones, retina, and social I/O. Pairing them with 2-stage seed racing (`256` genomes on `4` seeds, top `64` on `16` seeds) cuts runtime `>= 2.5` times and lowers elite noise.
- **Experiment:** Add parity tests for synapse-list brains with hormones, retina, and multi-agent arenas; add `--race-seeds 4,16` to `es/search.py`; run 2 seeds each on `patch-v3` and `nut-v1` (or `recruit-v1`).
- **Implemented:** `--race-seeds S1,S2` is off by default. Stage 1 scores all genomes on `S1` new training seeds. Stage 2 scores the top `64` genomes again on `S2` new training seeds (or all genomes when the population is smaller). Selection and elites use only the stage-2 scores. Both stage seed sets come from the training seed stream. They are disjoint from each other and from held-out seeds `0..31`. Each raced generation logs `stage1_mean`, `stage1_max`, `stage2_mean`, `stage2_max`, `stage1_seeds`, `stage2_seeds`, and `race_kept` in `log.jsonl`.
- **Control:** Same seeds with dense float `GrowingBrain` and flat 8-seed scoring.
- **Pass rule:** Wall-clock speedup `>= 2.5` times, held-out food `>= 95%` of dense control on both seeds, and lower generation-to-generation elite turnover.
- **GPU cost:** `2` to `3` GPU hours (`~$0.75`).
- **Fit with ADR 0010:** Keeps ADR 0010 unchanged and makes every ADR 0010 run and control (`-ctrl`, `-mute`, 2 seeds) 3 times cheaper.

#### Step 2: upgrade search with epsilon-lexicase, behavioral archives, and self-adaptive mutation

- **Hypothesis:** Epsilon-lexicase selection (Spector, 2012; Helmuth and others, 2015) replaces flat `mean_share` and stops multi-task gradient drowning. A behavioral archive (MAP-Elites; Mouret and Clune, 2015) replaces size bins in `select_elites` across generic axes (movement, interaction, plasticity delta) to protect valley stepping stones. Per-genome `log_mut_std` and sparse-subset weight mutation prevent meltdown past `100` synapses.
- **Experiment:** Run fresh 5-arena `revmix` (2 seeds) with epsilon-lexicase. Run `pred-v2` (2 seeds) and `nut-v1` (after `arena/hunt-and-nut` merges) with the behavioral archive and self-adaptive mutation.
- **Control:** Current `(32, 256)` truncation ES with `mean_share`, size-bin reserve `4`, and fixed `mut_std = 0.05`.
- **Pass rule:** Fresh `revmix` hits `patch-v3 >= 600`, `reversal-cue-v1 >= 150` (`live / freeze >= 1.5` times), and `reversal-flip-v1 >= 250` with no manual staging. On `pred-v2`, behavioral archive achieves `pred_kills >= 1.0` per episode on at least 1 of 2 seeds or lifts held-out food by `>= 15%`.
- **GPU cost:** `6` to `8` GPU hours (`~$2.00`).
- **Fit with ADR 0010:** Directly attacks the Stag Hunt valley blocking Level 6 (`hunt-v1`) and the sender-receiver valley blocking Levels 3 to 7.

#### Step 3: build individual working-memory and delayed-investment benchmarks with oracle gates

- **Hypothesis:** Solo cognitive arenas (`memory-v1` delayed heading, `cache-v1` 100-step seasonal famine, and `farm-v1` `terrain_energy_gain` over `1,000` steps) expose the cognitive gaps of `GrowingBrain`. Applying ADR 0010's oracle gate makes sure these tasks reward genuine memory and planning over stateless `ForagerBrain`.
- **Experiment:** Implement `memory-v1`, `cache-v1`, and `experiments/eval_intelligence_profile.py` for all 5 axes. Check that `forager-oracle >= 1.8` times reactive `ForagerBrain` on `32` seeds, then run 2 baseline `GrowingBrain` seeds on each arena.
- **Control:** Stateless `ForagerBrain` and baseline `GrowingBrain` with `state_reset` and `learning_off` knockouts.
- **Pass rule:** Oracle exceeds reactive `ForagerBrain` by `>= 1.8` times on `32` seeds; baseline runs finish and log the full intelligence profile with zero simulator exploits.
- **GPU cost:** `4` GPU hours (`~$1.00`).
- **Fit with ADR 0010:** **Amends ADR 0010's order.** `memory-v1` becomes a prerequisite gate before Level 3 (`lookout-v1`). Prove a solo brain holds a transient 2D heading for `30` steps before evolving two agents to transmit it.

#### Step 4: brain upgrade A — per-neuron timescales, local `TD` value, and multi-tick settling

- **Hypothesis:** Three broad, non-hand-wired brain changes unlock working memory and delayed credit assignment:
  1. **Per-neuron plasticity rates:** change `log_eta`, `logit_trace`, and `log_decay` (`brains/growing.py:800-802`) from scalars to shape `(M,)` so fast memory circuits coexist with slow navigation circuits.
  2. **Local `TD(lambda)` value neuromodulator (`GROW_TD_VALUE`):** add an evolved value readout `v = tanh(w_v @ state)` trained locally by `w_v <- w_v + eta_v * delta * e_v`. Its error `delta = net_dE / M_SCALE + gamma * v_t - v_{t-1}` feeds `M(t)` or a hormone channel (Doya, 2002; Schultz and others, 1997; Frémaux and Gerstner, 2016; ADR 0003).
  3. **Multi-tick internal settling (`GROW_SUBSTEPS = 2`):** run `2` CTRNN ticks per world step so multi-hop hidden circuits respond without 2-step motor lag.
- **Experiment:** Test each flag separately (2 seeds each) on `memory-v1`, `cache-v1`, and `revmix`, then test the winners together on the 6-arena held-out transfer battery. Anneal size costs gently when testing larger `H_max = 64` brains.
- **Control:** Baseline `GrowingBrain` (scalar plasticity, raw `net_dE`, `1` tick per step), plus causal knockouts `td_off`, `state_reset`, and `learning_off`.
- **Pass rule:** At least `+25%` held-out gain over baseline on `memory-v1` and `cache-v1` across 2 seeds, higher score than reactive `ForagerBrain` on `cache-v1`, and `>= 20%` causal drop under `td_off` or `state_reset`.
- **GPU cost:** `10` to `12` GPU hours (`~$3.00`).
- **Fit with ADR 0010:** Supplies the working memory and delayed credit assignment that Levels 3 to 7 need.

#### Step 5: brain upgrade B — multi-channel plastic retina and shared neighbour encoder

- **Hypothesis:** Expanding `GROW_RETINA` from `1` output scalar per cell (`brains/growing.py:1240`) to `3` shared plastic channels lets one brain separate food, water, and landmarks. Replacing distance-sorted `obs.agents[:K]` concatenation (`brains/growing.py:914-931`) with a shared per-neighbour encoder pooled across neighbours (max, mean, nearest; Zaheer and others, 2017) stops slot-swap aliasing.
- **Experiment:** Run 2 seeds on combined `water + cue-rand` for the 3-channel retina. Run 2 seeds on `nut-v1` and `taste-v1` for the shared neighbour encoder, plus zero-shot transfer from `n = 4` to `n = 8`.
- **Control:** Current 1-channel retina and concatenated `obs.agents` slots, matched for active weight cost.
- **Pass rule:** `>= 20%` gain on combined `water + cue` and zero-shot group-size transfer, plus `>= 15%` knockout drop under `retina_off` or `social_enc_off`.
- **GPU cost:** `6` to `8` GPU hours (`~$2.00`).
- **Fit with ADR 0010:** Directly prepares `lookout-v1`, `vocab-v1`, `where-what-v1`, and zero-shot scaling to larger groups (`relay-v1`).

#### Step 6: run the refocused ADR 0010 communication and cooperation ladder

- **Hypothesis:** Fast list brains, behavioral archives, working memory, and shared social encoders clear the sender-receiver valley. Paired with ADR 0010's oracle gate and audible actions (help #1 in ADR 0010), displaced signaling evolves reliably.
- **Experiment:** Reorder ADR 0010 by payoff-to-compute ratio:
  1. Run `forager-oracle` against `forager-mute` and build `MUTE_MESSAGES` first (already in Week 1).
  2. Run `nut-v1` -> `hunt-v1` (from `arena/hunt-and-nut`) and **`taste-v1`** (ADR 0010 Level 5, moved ahead of Levels 2 and 3). `taste-v1` is config-only, uses 2 agents with lethal poison (`FOOD_POISON_RATIO = 2.0`), pairs with the plastic retina, and each run sets audible eating explicitly (off unless `AUDIBLE_ACTIONS` is on).
  3. Run **`lookout-v1`** (Level 3, only after `memory-v1` passes) and **`vocab-v1`** (Level 4).
  4. Run **`where-what-v1`** (Level 7, with held-out `(where, what)` composition pairs) and **mixed groups** (Level 8).
  5. Demote **`relay-v1`** (Level 2) until after `lookout-v1`, or shrink it to `6` agents on `48` by `48`. Eight agents on `64` by `64` triple GPU cost, and chained relaying is harder than 1-hop displaced calls.
- **Control:** ADR 0010's `-ctrl`, `-mute`, `msg_zero`, and `msg_shuffled` controls on every level.
- **Pass rule:** ADR 0010's bar: `forager-oracle >= 1.5` times `forager-mute`, `msg_shuffled` receiver drop `> 15%` on 2 seeds, `full > -mute`, and positive mutual information `I(msg; target)`.
- **GPU cost:** `15` to `25` GPU hours across the ladder (`~$4` to `$6`).
- **Fit with ADR 0010:** Keeps all ADR 0010 controls and arenas. Moves cheap 1-bit displaced signals (`taste-v1`) ahead of expensive 8-agent relays (`relay-v1`).

##### Build and reference test of `nut-v1` and `hunt-v1`

Both arenas use physical bots with a new config `PRED_BEHAVIOR` (default `hunt`, which keeps the old results). The bots never bite.

Two more flags are part of the arenas. `HIT_AGENTS` False (default True) makes a hit harmless to agents. `HIT_MAX` 1.0 (default off) caps the hit of every brain at 1.0. So an agent pays only `HIT_COST`, and no brain can crack a nut alone with a large hit.

The fast arena step and `World.step` give the same results, also through a kill and the carcass drop.

- **`nut-v1`** (`static`): a nut never moves. It has 12 copies, health 100, `PRED_REGEN` 7, and a carcass of 256 food. It comes back 100 steps later at a new place.
- **`hunt-v1`** (`flee`): prey runs away at speed 1.0 (agents move at 2.0) when an agent is within 3 cells. It has 6 copies, health 34, `PRED_REGEN` 14, and a carcass of 256 food.
- **Damage:** a hit deals `7 * exp(-(d + 0.1) * 0.08)`, with `d` in pixels (8 per cell). At `d` = 0 this is 6.94 for each agent.
- **Order in a step:** the hits subtract the damage, the bot dies if its health is 0, and only a living bot regains its regeneration.
- **Why `nut-v1` needs 2:** 1 agent deals 6.94, less than the regeneration of 7. 2 agents deal 13.89 and win 6.89 for each step. The health is 10.4 after 13 steps, so the nut cracks at step 14. The hits cost 42 energy in all (21 for each agent) for 256 food.
- **Why `hunt-v1` needs 3:** 2 agents deal 13.89, less than the regeneration of 14. 3 agents deal 20.83, so the health goes 34, 13.2, 27.2, 6.3, 20.3, and the prey dies at step 3. The hits cost 13.5 energy in all for 256 food.
- **Map:** both use `VISION_RANGE` 4, a start with the group together (`SPAWN_MIN_SEP` 1, `SPAWN_MAX_SEP` 3), and the map food of `pred-v2` (2 items for each step and 2 patches). Agents see a bot only up to 4 cells away.
- **Carcass:** it lands on 5 cells (64 in the middle, 48 on each side). Each cell holds at most `FOOD_MAX_PER_CELL` (128), so the excess food is lost.

The scripted `hunter` is the forager that also walks to the nearest bot. It hits from 1.5 cells when another agent is in view. It is not in `REFERENCE_BRAINS`, so the logs of the evolution search stay the same. A first test with hits that hurt allies killed the hunters before any kill, so `HIT_AGENTS` False is part of the arena.

`experiments/hunt_reference.py` ran on only 4 seeds of 400 steps, as a quick check on the local GPU. The full test on 32 seeds runs on the rented box.

| Arena | Food for each agent | Food for the group | Kills in an episode | Episodes with a kill | Group food with a kill | Group food without |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `hunt-v1` | 713.3 | 2,853 | 1.00 | 2 of 4 | 3,703 | 2,004 |
| `hunt-v1-ctrl` | 892.7 | 893 | 0.00 | 0 of 4 | none | 893 |
| `nut-v1` | 812.7 | 3,251 | 1.25 | 2 of 4 | 2,583 | 3,919 |
| `nut-v1-ctrl` | 1,490 | 1,490 | 0.00 | 0 of 4 | none | 1,490 |

The solo control never kills. Groups kill in 2 of 4 episodes in both arenas. With 4 seeds the food split between episodes with and without a kill is noisy: for `nut-v1` the 2 episodes without a kill had more food. The 32-seed run must decide if kills pay. Each agent of a group eats less than a solo agent on `nut-v1-ctrl` because 4 agents share the same map food.

The 32-seed test on the rented box (2026-12-10) gave this result:

| Arena | Food for each agent | Food for the group | Kills in an episode | Episodes with a kill | Group food with a kill / without |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `hunt-v1` | 744.3 | 2,977 | 1.31 | 22 of 32 | 3,227 / 2,427 |
| `hunt-v1-ctrl` | 1,084.3 | 1,084 | 0.00 | 0 of 32 | none |
| `nut-v1` | 772.9 | 3,091 | 2.72 | 29 of 32 | 3,106 / 2,952 |
| `nut-v1-ctrl` | 1,049.8 | 1,050 | 0.00 | 0 of 32 | none |

The v1 arenas fail the gate. A kill gives only 1.33 times (hunt) and 1.05 times (nut) the group food. A solo agent eats more than each agent of a group.

The map food is too plentiful, so a carcass is a small part of the food. Evolution does not run on v1.

##### `nut-v2` and `hunt-v2`: less map food, larger carcass

- **Map food:** 1 item for each step, no patches, 32 cells at the start, and a decay of 0.01.
- **Carcass:** 384 food. Each cell holds at most 160, so the carcass (96 in the middle, 72 on each side) loses no food.
- **`nut-v2` health:** 60, so 2 agents crack a nut at step 9 (27 hit energy in all). 1 agent still never cracks it.
- **`nut-v2-pair`:** 2 agents, the minimum for a nut. An evolution run with 2 agents costs about half of a run with 4.
- **Gate (`experiments/hunt_reference.py`):** it compares the scripted `hunter` (hits only with an ally in view) with the scripted `forager` (never hunts). The arena passes with 3 conditions. The solo hunter gets 0 kills. The hunter group gets at least 1.5 times the food of the forager group. Each agent of the hunter group eats more than the best solo agent.

`pred-v2` (ADR 0005) did not evolve group hunting: it got 0.0 kills, because of the Stag Hunt valley. An agent that hits alone pays `HIT_COST` and gets nothing, so evolution never reaches the group that kills. The planned help is to start from the genomes of the level before, and audible hits (help #1 in ADR 0010).

#### Step 7: procedural arenas, regret-based level replay, and archive co-evolution

- **Hypothesis:** Parameterized procedural arenas vary maps, lake mazes, patch speed, reversals, famine length, predators, and group size. Prioritized Level Replay (`PLR`, regret-based UED; POET, PAIRED, ACCEL, JaxUED) plus hall-of-fame co-evolution beats any fixed arena mix on zero-shot transfer.
- **Experiment:** Build a `proc-v1` generator and `PLR` sampler inside `es/search.py`. Evolve one generalist population (`H_max = 128`, `slots = 512`) and score on the 6-arena held-out battery plus unseen ADR 0008 map benchmarks.
- **Control:** Uniform random sampling over the same procedural space, and fixed multi-arena `revmix`.
- **Pass rule:** `PLR` plus co-evolution beats uniform and fixed controls by `>= 20%` on median normalized score across the 6 held-out arenas. It also matches or beats earlier specialists on at least 4 of 6 arenas.
- **GPU cost:** `20` to `30` GPU hours (`~$5` to `$8`).
- **Fit with ADR 0010:** Turns ADR 0010's communication levels into one dimension of an open-ended generalist curriculum instead of isolated single-task specialists.

#### Step 8: indirect developmental encoding and return to large open-world ecology

- **Hypothesis:** Once procedural UED and co-evolution push list brains past roughly `250` synapses, direct `(M, N_nodes)` genomes hit a search ceiling. Low-rank cell-type affinity wiring assigns each neuron `8`-dim affinity vectors `u_i, v_i` that set connection probability and starting scale (genomic bottleneck hypothesis). Local Hebbian and RigL plasticity then refine `256+` hidden neurons and `1,000+` synapses, seeding `256+`-agent multi-biome open-world runs.
- **Experiment:** Implement affinity-based indirect initialization behind `GROW_AFFINITY_DIM = 8` and test on `proc-v1` and the 6-arena held-out battery. Then seed 100,000-step multi-biome open-world rollouts with local sexual mating.
- **Control:** Direct-encoded `GrowingBrain` matched for wall-clock GPU hours.
- **Pass rule:** Indirect encoding grows `>= 256` hidden neurons / `>= 1,000` active synapses and beats direct encoding by `>= 15%` on the held-out intelligence profile.
- **GPU cost:** `30` to `50` GPU hours (`~$8` to `$13`).
- **Fit with ADR 0010:** Tests whether evolved signaling and cooperation survive and diversify under open-world ecological selection.

### Concrete plan for the next 2 weeks

Total compute budget: about `30` GPU hours (`~$7.50` on a rented vast.ai 5080, or mixed local plus vast.ai).
Every code change goes on its own branch and pull request, leaving `arena/hunt-and-nut` and dashboard PRs #1 to #8 untouched.

| Days | Branch / PR | Deliverable and runs | GPU hours | Exit check |
| :--- | :--- | :--- | ---: | :--- |
| Days 1–2 | `bench/oracle-mute-gate` | Implement `MUTE_MESSAGES` and `forager-oracle` against `forager-mute` (ADR 0010). Gate `recruit-v1`, `taste-v1`, `nut-v1`/`hunt-v1` (once merged), and prototype `memory-v1` and `cache-v1`. | `0.5` h | Every arena kept for evolution passes `oracle >= 1.5` times `mute`. |
| Days 2–4 | `perf/list-brain-racing` | Extend `GROW_SYNAPSE_SLOTS` + `GROW_SYNAPSE_LEVELS` parity to hormones, retina, and multi-agent arenas; add `--race-seeds 4,16`. Benchmark 2 seeds on `patch-v3` and `nut-v1`. | `3.0` h | `>= 2.5` times speedup with `>= 95%` dense score parity. |
| Days 5–7 | `es/lexicase-qd` | Add epsilon-lexicase to `MultiArenaSearch`, behavioral archive reserve to `select_elites`, and per-genome `log_mut_std`. Run fresh `revmix` (2 seeds) and `pred-v2` (2 seeds) against controls. | `8.0` h | Fresh `revmix` solves both reversals without staging; `pred-v2` breaks `0.0` kills or gains `>= 15%`. |
| Days 8–9 | `bench/intelligence-profile` | Add `memory-v1`, `cache-v1`, and `experiments/eval_intelligence_profile.py` (6-arena held-out battery + knockouts). Run oracle gates and 2-seed baselines. | `4.0` h | Oracle beats `ForagerBrain` `>= 1.8` times; baseline profile table recorded. |
| Days 10–12 | `brain/timescales-td-ticks` | Add per-neuron plasticity rates, `GROW_TD_VALUE` (`td_off`), and `GROW_SUBSTEPS = 2` (all off by default). Run 2-seed ablations on `memory-v1`, `cache-v1`, and `revmix`. | `9.5` h | `>= 25%` gain over baseline on `memory-v1` and `cache-v1`; `>= 20%` knockout drop. |
| Days 13–14 | `exp/taste-and-nut` | Run `taste-v1` (lethal poison, plastic retina, audible eating set per run; 2 seeds + `-ctrl` + `-mute`) and `nut-v1` (2 seeds + controls) on the upgraded engine. Score all runs on `eval_intelligence_profile.py`. | `5.0` h | First repeatable displaced-signal check (`> 15%` `msg_shuffled` drop on 2 seeds) and Week-2 go/no-go review. |

**Week-2 go/no-go rule:** Move to `lookout-v1` only if `memory-v1` passes.
If `taste-v1` passes and `memory-v1` passes, start Step 5 (3-channel retina and shared per-neighbour encoder) and `lookout-v1` in Week 3.
If `memory-v1` or `cache-v1` stalls, diagnose with trace audits before adding harder communication levels.

## G1 gate, as built

The gate flags default to off. `MUTE_MESSAGES` zeroes received messages in the observation. It zeroes the caller message before the detection test. A muted caller outside vision gives no position.

Under `MUTE_MESSAGES` the bot program columns (from `3 + BOT_MEMORY_SIZE`) also read zero. Bot memory columns stay, because bot memory is not a message channel. The slow predator path writes no `message_other` into a bot program.

Each run sets `AUDIBLE_ACTIONS` explicitly. It adds a fixed pulse to message channel 0 while an agent eats. The pulse adds to the brain's own channel-0 delta before the world applies `tanh`. It never overwrites the brain message, and the world `tanh` clips the channel to the (-1, 1) bounds. A brain keeps channel 0 for signalling and an eating brain makes the sound stronger.

The pulse charges no `MESSAGE_COST`. Only the agent's own `message_other` pays that cost.

A poison bite makes no pulse, because the gain after the cue rule is zero. The slow step and the fast step apply the same rule. That holds with `GROW_SOCIAL` off too, because the fast step applies the pulse outside its social branch and message fields exist without social wiring.

The pulse decays slowly because there is no message-decay constant. Each step keeps `tanh(old + delta)`. A silent brain therefore leaves `x -> tanh(x)`.

A pulse of `tanh(1)` (about three quarters) falls only to about a sixth after 50 silent steps. It falls to about a sixteenth after 400 steps. It stays over the one-thousandth detection threshold.

A recent eater stays audible for tens of steps. In a 400-step arena it stays audible for the rest of the episode, unless the brain actively cancels channel 0.

A test holds the two steps equal with each flag on and off. The parity test uses a messaging brain, not the forager.

The `taste-v1` arena has 2 agents and lethal poison at ratio 2.0. Each agent tastes a cell to learn the safe colour. No agent receives the polarity in its observation. The solo control is `taste-v1-ctrl`.

The `oracle` reference policy holds private facts on the policy object only. The gate sets facts from the world state inside the jitted step. It clears the facts after each step. Evolved brains never receive these facts. Facts are per agent. The brain heads for its own nearest patch or prey.

It never uses a target picked for agent 0.

At taste polarity -1 the oracle runs its forager core with the true cue guess. It walks to the good cue instead of parking on poison. The `cache` policy picks up food in plenty and eats carried food in famine. The gate script `experiments/oracle_gate.py` accepts any benchmark name. `--seeds N` is a count, as in `experiments/hunt_reference.py`. `--seed-list` takes explicit seeds.

It prints food and kills for two oracle arms, the mute arm, and the reactive arm. The god arm knows its fact from step 0. That fact beats any message, so the god arm never gates the verdict. `--oracle-delay` holds back even the god fact for some steps. The causal arm unlocks a fact only after a living agent could learn it. Receivers must sit inside `HEAR_RANGE` of such an agent.

Taste polarity unlocks after a living agent takes its first bite, food or poison. A recruit patch unlocks after a living agent sees the patch. A patch jump resets the unlock. Memory and cache facts keep causal equal to god.

The prey fact does not. A bot becomes a causal fact only when a living agent sees it in its own vision. That follows the patch unlock pattern, with the scout radius for slot 0. Receivers still need a knower inside `HEAR_RANGE`. The god arm keeps every live bot.

The causal arm gates the verdict. Communication arenas need 1.5 times mute. Cognitive arenas need 1.8 times reactive.

For `nut-*` and `hunt-*` it prints a coordinated oracle group, an uncoordinated forager group that never hunts, and a solo hunter. The scout slot in a recruit arena uses its wider vision for the patch unlock.

## Alternatives considered

- **Run ADR 0010 Levels 1 to 8 linearly as the main roadmap:** Rejected as the primary order. Individual working memory, delayed credit assignment, and valley traversal come before Levels 3 to 7. Also, 8-agent `64` by `64` `relay-v1` costs more and is harder than `taste-v1`.
- **Return immediately to open-world evolution (`train/loop.py`):** Rejected. Open-world runs stalled at `0.03` skill from small-population survival noise. Procedural UED plus co-evolution gives open-ended pressure with low-variance selection first.
- **Replace evolution and local plasticity with backpropagation or RL (`PPO` with communication gradients):** Rejected. That abandons the project's core biological rule (local lifetime plasticity and evolved circuits, ADR `0003` and ADR `0010`).
- **Build indirect developmental encodings (`HyperNEAT` or `NDP`) immediately:** Rejected for the next 2 weeks. Current tasks saturate at `15` to `116` synapses; indirect encoding pays off only after procedural UED and memory tasks push brains past `250` synapses (Step 8).
- **Add hand-wired communication heads or fixed memory slots:** Rejected by the project's hard rule against hand-wired brain pathways.

## Consequences

### Positive

- Replaces single-arena chasing with a five-axis intelligence profile that demands causal ablations, transfer, and beating stateless `ForagerBrain`.
- Unlocks a `2.5` to `4` times GPU throughput multiplier in Week 1 using list-level brains already proven in `experiments/representation-comparison.json`.
- Attacks past failure modes in dependency order: Stag Hunt valley, multi-task drowning, sender-receiver valley, missing delayed credit assignment, and single-timescale plasticity.
- Keeps every safeguard from ADR 0010 (`forager-oracle` gate, `-ctrl`, `-mute`, `msg_shuffled`, 2-seed replication) and extends the oracle gate to individual cognitive tasks.

### Negative and risks

- Search upgrades (lexicase, behavioral archives, seed racing) add complexity to `es/search.py` and need strict same-seed controls to confirm each gain.
- Per-neuron plasticity, `TD` value, and multi-tick settling add brain state and compute. Every new module stays off by default with zero cost when disabled.
- Poorly chosen behavioral archive axes could bias search toward one task; archive axes must stay domain-general (activity, interaction, plasticity delta, spatial coverage).
- New delayed-reward arenas (`cache-v1`, `farm-v1`) carry simulator-exploit risk, as `provision1-s1` showed; every new physics rule needs conservation unit tests and trace audits.
