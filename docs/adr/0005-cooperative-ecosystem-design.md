---
type: ADR
title: "0005: biologically grounded cooperative ecosystem"
description: "Records the draft design for a multi-agent food world where limited vision, sound signals, physical predator combat, ephemeral super-patches, and sexual crossover test cooperation."
status: draft
tags:
  - architecture
  - cooperation
  - signaling
  - predators
  - sexual-reproduction
  - jaxlife
generated:
  by: human+agent
  at: "2026-12-02T00:56:00Z"
stale_after: "2027-06-02"
---

# ADR 0005: biologically grounded cooperative ecosystem

- **Status:** Draft. Captures the biological principles, evaluation controls, and open options before implementation.
- **Date:** 2026-12-02

## Context

In the current arena benchmarks (`food-v1`, `patch-v3`, `water-v3`, `cue-rand-v1`, `flip-v1`), each agent runs alone.
An agent sees a 9 by 9 grid (`TERRAIN_VIEW_RANGE = 4`), ignores other agents, and reproduces by asexual mutation only.
To pursue complex emergent behavior while keeping sample efficiency, the environment must make cooperation physically useful.

Earlier brainstorming rejected two artificial game mechanics because they do not match biology:

- **Magic radius energy bonuses:** real food does not double in calories when two animals stand near it.
- **Hard-coded non-eating scout castes:** outside eusocial insects, scouts have the same body and eyes as other group members.

Cooperation in nature comes from sensory limits, physical group combat, finite shareable resources, and kin or reciprocal selection.

## Reuse of existing JaxLife interfaces

JaxLife and `brains/actions.py` already give most of the required channels:

- **Observations:** `obs.agents` already carries nearby agent positions, energy, IDs (`ID_SIZE = 8`), and received messages.
- **Actions:** `hit`, `message_other`, `self_message`, and `other_message` (`MESSAGE_SIZE`) already exist in the JaxLife action set.

This design reuses those channels instead of inventing parallel ones.
Code changes stay limited to vision masking (`r_vis`), message hearing range (`r_hear`), predator combat rules, and wiring neighbor fields into `GrowingBrain`.

## Design principles (draft)

Four core mechanisms form the active design, with cultural transmission marked as later research:

1. **Fitness and relatedness stages (clonal first, then mixed):**
   - Multi-agent fitness rules decide whether cooperation can evolve or free-riders win. Every cooperative arena has two explicit test stages.
   - **Stage A (clonal group, `r = 1`):** 2 to 4 copies of one genome share an arena and receive mean group food. Kin alignment (`r = 1`) makes honest calls and sharing easy to evolve. Passing Stage A proves the brain can build cooperative circuits, not that cooperation resists free-riders.
   - **Stage B (mixed group, `r = 0`):** each genome plays with random other genomes from the population and gets only its own food and survival. Sharing or alarm calls survive selection only through direct mutualism, mate survival, or reciprocity. Passing Stage B proves resistance to free-riders.

2. **Limited vision with longer-range sound signals:**
   - Every agent shares the same short sight range (for example, `r_vis = 2`, a 5 by 5 window).
   - Outer cells of the 9 by 9 view are zero-masked to keep JAX array shapes fixed.
   - Sound calls reuse `message_other` and travel farther than sight (for example, `r_hear = 8` to `12` cells, decaying with distance).
   - This asymmetry lets scouting and sentinel behavior emerge without hard-coded castes.
   - `GrowingBrain` wires compact neighbor inputs from `obs.agents` (relative position, presence, and message channels) plus message outputs, zero-masked for older checkpoints.

3. **Physical predator combat and finite resources (no magic rules):**
   - **Physical defense via `hit`:** predators do not flee from a magic neighbor count. Prey damage predators physically with JaxLife's existing `hit` action. A predator retreats or dies only when accumulated hit damage drops its health under a threshold. A lone prey loses a 1-against-1 fight, while 2 or more prey landing hits together win physically.
   - Start predators slower than prey (about `0.7` times `MOVE_SPEED`) so early populations can escape or rally before speed increases.
   - **Ephemeral super-patches:** rich patches hold more energy than one agent can eat before `FOOD_DECAY` clears them. In Stage A (`r = 1`), calling kin raises inclusive fitness directly. In Stage B (`r = 0`), sharing pays only through reciprocity or mutual defense.
   - **Large mobile or defensive prey (later option):** uses the same physical `hit` damage threshold so 2 or more hunters bring down one finite carcass.

4. **Sexual crossover in arena ES first, then open world:**
   - ADR `0003` showed that open-world selection stalled at skill `0.03` because survival luck dominated with 16 to 40 agents.
   - Therefore, test **neuron-atomic sexual crossover** in arena ES first (mating pairs of elites, comparing crossover against mutation-only on `patch-v3`, `mixed3`, and `coop-v1`).
   - For `GrowingBrain`, cross global plasticity scalars uniformly and swap whole hidden neurons atomically (incoming row, outgoing column, `abcde`, `retain`, `oja` together). Gate mating by mask overlap so hidden slots stay homologous.
   - Port local sexual mating to the open world only after crossover helps in ES and open-world selection works (larger populations `>= 128` or periodic arena seeding). Two agents within `R_mate` split `48` birth cost for a `32`-energy child, with a costlier asexual fallback against the Allee effect.

5. **Cultural transmission (later research, after Stages 1 to 4):**
   - Passing down learned habits across generations without Lamarckian weight copying needs an explicit learning mechanism beyond scalar energy `M(t)`.
   - **Candidate mechanism A (behavioral imitation):** add observed neighbor eating or action state as an input. Pair it with a gene-weighted imitation term in `M(t)` or local predictive coding (ADR `0004`).
   - **Candidate mechanism B (stigmergy):** reuse JaxLife's `terrain.bits` and `terrain_energy_gain` so parents mark trails or farm patches that outlive them.
   - **Timescales:** 400-step arena runs cannot hold 1,500-step seasons. Use 2-generation arena episodes (200 steps demonstrator alone, then 400 steps with a learner). Longer seasonal cycles run in 10,000 to 100,000 step open-world runs.
   - **Proof test (cross-fostering):** move a newborn from Population A into Population B. Check whether it adopts B's habit faster than a solo orphan.

## Metrics for social complexity

Every cooperative run and ablation must report five concrete numbers:

1. **Message ablation drop:** mean food with messages live minus food with received messages zeroed, and minus food with messages shuffled across agents.
2. **Signal-world mutual information:** `I(message; food_dir)` and `I(message; predator_dir)` over logged steps.
3. **Group geometry:** mean nearest-neighbor distance and fraction of steps with at least one ally inside defense or hearing range.
4. **Cooperative gain against solo:** group food per agent and survival steps against a solo run of the exact same genome.
5. **Unconfounded social brain delta:** compare active `conns` and `hidden` in `coop-v1` or `pred-v1` against a **matched-input control**. The control keeps identical neighbor and message input dimensions and size energy cost, with other agents absent or messages shuffled.

## Planned build order

1. **Sensory and signaling inputs (in code, 2026-12-02):** wired `obs.agents` neighbour and message inputs (`GROW_SOCIAL`, `GROW_VIEW_AGENTS`, `GROW_MSG_CHANNELS`) and JaxLife message outputs (`message_other`, `self_message`, `other_message`) into `GrowingBrain` (`brains/growing.py`). Added `VISION_RANGE` grid masking, signed neighbour offsets, and distance-decayed `HEAR_RANGE` gating in `world/setup.py` (`sensory_range_rules`), plus multi-agent fast-path support (`num_alive`, `ACT_SLOTS = num_alive`, `Arena.run_group`) in `bench/arena.py`. All new keys default off; 32-seed `patch-v3` parity against `es-grow-patch3` stays exact (`935.8`, `rank0` `1,013.0`), and 3-agent fast path matches the slow path.
2. **Clonal cooperative arena (`coop-v1`, Stage A; done, 2026-12-02):** added `coop-v1` (4 clones, `r_vis = 2`, `r_hear = 10`, 2 moving patches, `START_NEAR_FOOD = 1`). Added the matched-input solo control `coop-v1-ctrl`, clonal group scoring in `es/search.py`, and `experiments/ablate_social.py`. See the following section for results.
3. **Physical predator arena (`pred-v1`, Stage A and Stage B; done, 2026-12-02):** added physical `hit`-based predators (`predator_bot_rules`), `pred-v1`, `pred-v1-ctrl` (`GROW_CROP_VISION = True`), and Stage B mixed-group ES (`--group-mode mixed`). Added 4 arena GPU optimizations (`fast_food_arena_step`, compact dead agent slots, `bool`/`int16` carry, closure-captured `genome_params`). See the Step 3 section for results.
4. **Sexual crossover in ES (done, 2026-12-02; open-world port deferred):** added neuron-atomic, Jaccard-overlap-gated crossover (`crossover_growing`) and `--crossover-rate` / `--crossover-overlap` in `es/search.py`. Crossover won 3 of 4 paired 600-generation runs (`patch-v3` seeds 0 and 1, `mixed3`) by `+20%` to `+36%` and lost 1 (`pred-v1`, `-11.6%`). Open-world local pair mating stays deferred until open-world selection itself works. See the Step 4 section for results.
5. **Cultural transmission (Step 5 baseline done, 2026-12-02):** added observed neighbour actions and an evolved imitation term in `M(t)` (`GROW_IMITATION`), `culture-v1`, `Arena.run_two_gen`, and `experiments/ablate_culture.py`. Also added the unseen mid-life reversal drop-in suite (`reversal-cue-v1`, `reversal-flip-v1`, `experiments/test_plasticity_dropin.py`). See the Step 5 section for results.

## Step 2 results for `coop-v1`

Both runs trained `growing` (`H_max = 32`, 97 inputs, 9 outputs, `mut_std = 0.05`) for 600 generations (`batch = 128`).
Each run paid `0.0002` energy per synapse and `0.002` per hidden neuron, with 32 validation seeds and 32 held-out seeds (`0..31`).
Winnability check on 96 seeds (`0..31` held-out and 64 train seeds) gave zero failed agents for `forager` on both arenas.
On `coop-v1`, `forager` ate `1,488.8` per agent (`0/128` zeros; `still = 0.0`, `random = 90.7`).
On `coop-v1-ctrl`, `forager` ate `2,004.6` (`0/32` zeros; `still = 0.0`, `random = 93.0`).

| Run (checkpoint) | Held-out ON (group / solo) | Held-out OFF | `msg_zero` drop | `msg_shuf` drop | `I(msg; food)` (null) | `nn_dist` (vis / hear) | `conns` / `hidden` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `es-grow-coop1` (best g560) | `1,162.7` / `1,540.0` | `702.1` | `0.0` | `0.0` | `0.050` (`0.000`) bits | `5.12` (`45%` / `81%`) | `70.8` / `20.0` |
| `es-grow-coop1` (final g600) | `1,187.1` / `1,550.9` | `686.3` | `0.0` | `0.0` | `0.051` (`0.000`) bits | `5.26` (`43%` / `80%`) | `76.9` / `23.5` |
| `es-grow-coop1-ctrl` (8 seeds, best g570) | `649.4` / `1,231.0` | `667.6` | n/a | n/a | n/a | n/a | `52.1` / `11.1` |
| `es-grow-coop1-ctrl` (8 seeds, final g600) | `647.4` / `1,194.1` | `683.0` | n/a | n/a | n/a | n/a | `52.5` / `12.5` |
| `es-grow-coop1-ctrl-s32` (32 seeds, best g590) | `868.2` / `1,287.8` | `874.6` | n/a | n/a | n/a | n/a | `68.1` / `13.9` |
| `es-grow-coop1-ctrl-s32` (32 seeds, final g600) | `859.2` / `1,312.7` | `945.4` | n/a | n/a | n/a | n/a | `71.0` / `14.8` |

Key findings from Step 2:

- **No functional signaling evolved in `coop-v1`:** zeroing or shuffling received messages changes mean food by `0.0` (`1,162.7` and `1,187.1` stay exact). Social-input wiring stays small (`3.0` to `3.9` synapses, against `7.1` to `7.4` in the 32-seed solo control). Those edges feed only dead-end hidden slots or the disabled `reproduce` output. The `0.05` bits of `I(msg; food)` come from neutral drift in hidden-to-message edges (`9.9` edges in `coop1` against `19.8` in `ctrl-s32`).
- **Matching agent-lives cuts most of the synapse gap:** `coop-v1` runs 4 clones across 8 seeds (`32` agent-lives per genome per generation). When `coop-v1-ctrl` also runs `32` seeds (`es-grow-coop1-ctrl-s32`), the synapse delta shrinks from `+18.6` to `+2.6` (best) and from `+24.4` to `+5.9` (final). Variance reduction drove `76%` to `86%` of the raw synapse difference.
- **Competition still improves foraging and hidden depth:** against the 32-seed noise-matched control, `es-grow-coop1` keeps `+6.1` to `+8.8` more hidden neurons (`23.5` against `14.8` at gen 600). It also beats `ctrl-s32` on held-out `coop-v1` (`1,187.1` against `859.2`, `+38%`) and solo `coop-v1-ctrl` (`1,550.9` against `1,312.7`, `+18%`), with a larger plasticity gain (`+500.8` against `+367.3`).
- **Why signaling did not pay in `coop-v1`:** finite food competition makes solo food higher than group food for the same genome (`1,550.9` against `1,187.1`). Calling clones to a patch cannot beat fast independent plastic foraging.
- **Implication for Step 3:** to create `group > solo` pressure and functional calls, the world needs a threat that defeats a lone agent (`pred-v1`). Every Step 3 comparison must also match `32` agent-lives per genome (`pred-v1` clonal `8` seeds, `pred-v1` mixed `32` seeds, and `pred-v1-ctrl` `32` seeds).

## Step 3 results for `pred-v1`

Step 3 adds 3 physical predators on top of `coop-v1`.
Each predator uses `PRED_SPEED = 1.6`, `PRED_INITIAL_ENERGY = 24.0`, `PRED_RETREAT_ENERGY = 8.0`, `PRED_REGEN = 1.0`, `PRED_DAMAGE = 6.0`, and `PRED_RESPAWN_STEPS = 120`.
Prey strike with `HIT_STRENGTH = 8.0`, `HIT_COST = 0.2`, and `HIT_DISTANCE_DECAY = 0.08`.
`GROW_CROP_VISION = True` trims the 9 by 9 grid to the visible 5 by 5 window (`45` inputs, `10` outputs including clamped non-negative `hit`).
Four arena optimizations (`fast_food_arena_step`, compact dead agent slots, `bool`/`int16` carry, and closure-captured `genome_params`) sped up `pred-v1` by `4.4` times (`30` min against `135` min).
Parity error against `world.step` stayed `0.00e+00` on 6 arenas and `3.05e-05` on `pred-v1`.

Winnability check on 96 seeds (`0..31` held-out and 64 train seeds) gave zero failed agents for `forager` on both arenas.
It also gave a `+37.5%` physical group gain: `forager` ate `1,328.3` per agent on `pred-v1` (`0/128` zeros; `random = 42.1`) against `966.1` on `pred-v1-ctrl` (`0/32` zeros; `random = 35.9`).

All three `growing` runs (`H_max = 32`, `mut_std = 0.05`, size costs `0.0002 / 0.002`) matched `32` agent-lives per genome per generation for 600 generations (`batch = 512` group, `1024` solo):

| Run (checkpoint) | Held-out ON (group / solo) | Held-out OFF | `msg_zero` / `msg_shuf` drop | `hit_mean` / `pred_kills` (group / solo) | Alive (group / solo) | `conns` / `hidden` (`from_soc`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `pred1-stageA` clonal (best g520) | `1,212.4` / `1,515.6` | `706.5` | `+2.9` / `+7.8` | `0.074` / `5.22` (`3.06` solo) | `321.7` / `338.7` | `57.8` / `19.0` (`7.5`) |
| `pred1-stageA` clonal (final g600) | `1,170.3` / `1,514.6` | `576.3` | `+13.8` / `-18.0` | `0.078` / `5.12` (`n/a`) | `318.4` / `336.4` | `60.0` / `16.0` (`7.4`) |
| `pred1-stageB` mixed (best/final g600) | `712.9` / `1,400.4` | `618.0` | `-26.1` / `+29.5` | `0.965` / `4.34` (`2.97` solo) | `182.2` / `334.3` | `66.4` / `24.5` (`9.6`) |
| `pred1-ctrl-s32` solo (best/final g600) | `810.0` / `1,426.0` | `335.5` | n/a | n/a (`2.51` solo) | `245.6` / `345.5` | `44.2` / `10.2` (`4.2`) |

Head-to-head invasion tests on held-out seeds `0..31` (top 8 genomes of Stage A best, Stage B final, and `ctrl-s32` best):

| Group mix | Mean food by role | Mean steps alive by role | Group mean food |
| :--- | :--- | :--- | :--- |
| `4A` (all Stage A) | `A = 1,212.4` | `A = 321.7` | `1,212.4` |
| `3A + 1B` (1 Hawk invades 3 Doves) | `A = 956.8`, **`B = 1,198.5`** | `A = 253.1`, **`B = 341.1`** | `1,017.2` |
| `2A + 2B` | `A = 857.3`, **`B = 873.3`** | `A = 207.0`, **`B = 244.4`** | `865.3` |
| `4B` (all Stage B) | `B = 712.9` | `B = 182.2` | `712.9` |
| `3A + 1C` (1 solo control with 3 Stage A) | `A = 1,144.5`, `C = 1,140.2` | `A = 297.9`, `C = 323.2` | `1,143.4` |
| `4C` (all solo control) | `C = 810.2` | `C = 245.6` | `810.2` |

Key findings from Step 3:

- **Physical predator combat evolved without magic rules:** all three runs learned to fight and kill predators with `action.hit`. Solo episodes killed `2.51` to `3.06` predators, and group episodes killed `4.34` to `5.22`.
- **Kin alignment (`r = 1`) against unrelated groups (`r = 0`) produced a Hawk-Dove Tragedy of the Commons:** JaxLife's `hit` damages nearby agents as well as predators. Under `r = 1`, Stage A evolved restraint (`hit_mean = 0.074`, `to_hit_out = 1.0`), lived `321.7` steps in group, stayed closer (`nn_dist = 5.60`), killed more predators (`5.22`), and ate `1,212.4`. Under `r = 0`, Stage B evolved near-constant hitting (`hit_mean = 0.965`, `to_hit_out = 4.88`). One Stage B invader beats 3 Stage A residents by `+241.7` food (`1,198.5` against `956.8`) and `+88` survival steps (`341.1` against `253.1`). Stage B still wins at `2A + 2B`. Once Stage B takes over (`4B`), conspecific violence cuts survival from `334.3` solo to `182.2` and drops group food by `41%` (`712.9` against `1,212.4`).
- **Large unconfounded social brain delta:** all runs matched `32` agent-lives per genome per generation. Stage A grew `+13.5` to `+15.8` more synapses and `+5.8` to `+8.8` more hidden neurons than `pred1-ctrl-s32`. Stage B grew `+22.1` synapses and `+14.2` hidden neurons (`from_social_in = 7.5` to `9.6` against `4.2`). Stage A also beat `pred1-ctrl-s32` in both group (`1,212.4` against `810.0`, `+50%`) and solo (`1,515.6` against `1,426.0`, `+6.3%`).
- **Still no reliable informative signaling:** message ablation signs flipped between checkpoints. Shuffled drop moved from `+7.8` at Stage A gen 520 to `-18.0` at gen 600, and Stage B zeroed drop was `-26.1`. Mutual information `I(msg; pred)` stayed `0.003` bits in Stage A (`0.092` in Stage B). One plastic agent can already solo-kill a `24`-HP predator (`1,515.6` solo against `1,212.4` group), so alarm calls were not yet required. Harder predators (higher HP and regen so solo kills fail) stay an open option for future signaling tests.

### Step 3b follow-up: `pred-v2` Stag Hunt (higher `HIT_COST` + tough predators + physical carcass)

To stop Stage B's constant melee-aura exploit and prevent solo kills, `pred-v2` raises `HIT_COST` from `0.2` to `1.5` and lowers `HIT_STRENGTH` to `7.0`.
Predators now have `44.0` health, `4.0` regen, and `7.0` bite damage (`FOOD_SPAWN_PER_STEP = 2`).
When a predator dies, it drops a physical `256`-energy carcass across a 5-cell plus pattern (`PRED_CARCASS_FOOD = 256.0`).
On 96 seeds, `forager` had zero failed agents and a `+31.4%` physical group gain (`831.1` on `pred-v2` against `632.4` on `pred-v2-ctrl`; `random = 20.7`).

All three 600-generation runs matched `32` agent-lives per genome per generation (`seeds 0..31` held-out, top 8 genomes):

| Run (checkpoint) | Held-out ON (group / solo) | Held-out OFF | `hit_mean` / `pred_kills` | Alive (group / solo) | `conns` / `hidden` (`from_pred` / `to_hit`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `pred2-stageA` clonal (best/final g600) | **`476.3`** / `348.3` (`+36.8%`) | `281.7` | `0.0026` / `0.0` | **`226.9`** / `162.1` | `55.5` / `16.5` (`4.0` / `3.0`) |
| `pred2-stageB` mixed (best g570; final `491.2`) | **`470.3`** / `374.2` (`+25.7%`) | `315.0` | `0.0067` / `0.0` | **`237.9`** / `178.5` | `42.6` / `7.5` (`3.6` / `0.0`) |
| `pred2-ctrl-s32` solo (best g550; final `353.5`) | `313.1` / `338.8` | `226.1` | n/a / `0.0` | n/a | `51.2` / `7.4` (`3.0` / `3.0`) |

Key findings from `pred-v2`:

- **Higher `HIT_COST` eliminated the Hawk-Dove collapse:** Stage B pruned `to_hit_out` to `0.0` synapses (`hit_mean = 0.0067`), lived `237.9` steps in group, and matched Stage A (`491.2` final against `476.3`), reversing `pred-v1`'s `-41%` collapse.
- **First true `group > solo` advantage for evolved genomes:** Stage A scored `+36.8%` higher in a group than solo (`476.3` against `348.3`; `+40%` survival). Stage B scored `+25.7%` higher in a group than solo (`470.3` against `374.2`; `+33%` survival). Both beat `pred2-ctrl-s32` in groups by `+50%` to `+52%` (`476.3` and `470.3` against `313.1`).
- **Evolved Hare equilibrium (evasion and selfish-herd dilution), not Stag hunting:** both runs wired `3.6` to `4.0` predator-vision synapses (triple `pred-v1`) and dodged predators cleanly (`0.0` kills). The `256`-energy carcasses went unharvested (`forager` reached `831.1`). Because a lone attacker loses energy against `4.0` regen and `1.5` hit cost, fresh genomes hit a classic Stag Hunt coordination valley. Curriculum transfer from `pred-v1` killers into `pred-v2` stays an open follow-up to cross that valley.
- **Messages remained non-causal:** `msg_zero` and `msg_shuf` drops stayed near zero (`+0.3` to `+0.6` in Stage B, `-1.8` shuffled in Stage A).

## Step 4 results for neuron-atomic sexual crossover

`crossover_growing` in `brains/growing.py` gates mating on active-connection Jaccard overlap (`--crossover-overlap 0.3`, with asexual fallback under threshold).
It crosses global scalars and direct `in -> out` edges uniformly.
Each hidden neuron slot `h` moves as one intact module: `node_mask[h]`, `abcde[:, h]`, `retain[h]`, `oja[h]`, its incoming row, and its outgoing motor column all stay together from the same parent.

All four paired tests ran `growing` (`H_max = 32`, `mut_std = 0.05`, size costs `0.0002 / 0.002`) for 600 generations with `--crossover-rate 0.5` against `--crossover-rate 0.0` on identical seeds:

| Benchmark (seed) | Mutation-only (`0.0`) held-out ON / unseen `water-64-v2` | Crossover (`0.5`) held-out ON / unseen `water-64-v2` | Delta (in-dist / unseen) | `conns` / `hidden` (mut vs xover) |
| :--- | :--- | :--- | :--- | :--- |
| `patch-v3` (seed 0) | `894.9` (`best 935.8`) / `578.0` | **`1,135.2`** (`rank0 1,164.1`) / **`740.5`** | **`+26.9%`** / **`+28.1%`** | `57.2 / 10.9` vs `56.6 / 18.9` |
| `patch-v3` (seed 1) | `998.5` (`rank0 1,067.5`) / `591.3` | **`1,195.0`** (`rank0 1,285.0`) / **`740.8`** | **`+19.7%`** / **`+25.3%`** | `72.6 / 17.1` vs `73.0 / 21.4` |
| `mixed3` (5 arenas, seed 0) | `2.61%` (`patch 678.5`, `water 500.8`) / `623.5` | **`3.27%`** (`best 3.44%`, `patch 974.8`, `water 656.6`) / **`849.3`** | **`+25.3%`** / **`+36.2%`** | `49.9 / 12.0` vs `61.6 / 17.2` |
| `pred-v1` Stage A (seed 0) | **`1,170.4`** (`best 1,212.4`) / n/a | `1,034.7` (`best val 1,039.2`) / n/a | `-11.6%` / n/a | `60.0 / 16.0` vs `55.0 / 14.4` |

Key findings from Step 4:

- **Strong, repeatable foraging and generalization win:** crossover beat mutation-only on both `patch-v3` seeds (`+26.9%` and `+19.7%` in-distribution) and raised unseen `water-64-v2` transfer from `578–591` to `740.5–740.8` (`+25%` to `+28%`). On 5-arena `mixed3`, crossover raised validation `mean_share` from `2.61%` to `3.27%` (`3.44%` peak) and unseen `water-64-v2` from `623.5` to `849.3` (`+36.2%`).
- **Faster sample efficiency:** on `patch-v3`, crossover reached `900` validation food by gen `180` to `200` (against gen `340` to `450` for mutation-only). On `mixed3`, crossover matched mutation-only's gen-600 share (`2.64%`) by gen `290`.
- **Honest exception on `pred-v1`:** crossover lagged mutation-only on `pred-v1` Stage A (`1,034.7` against `1,170.4`, `-11.6%`). Recombining elites early on the tighter 45-input combat task slowed the gen 80 to 160 ramp (`525` against `948`).
- **Open-world mating stays deferred:** local pair mating moves to the open world only after open-world selection itself works.

## Step 5 results for cultural transmission and unseen reversal drop-in

### Cultural transmission (`culture-v1`, Candidate A behavioral imitation)

`GROW_IMITATION = True` appends visible neighbour actions `(x_move, y_move, eat)` to `GrowingBrain` inputs and adds evolved `imitation_w` and `social_eat_w` modulation to `M(t)`.
`Arena.run_two_gen` runs a demonstrator alone for `200` steps, spawns a naive newborn learner with fresh `initialize_carry` (no Lamarckian weight copying) `1` cell away, and scores `400` shared steps.

A 400-generation `culture-v1` run (`es-grow-culture1`, `--crossover-rate 0.5`, `11.4` min) reached `37.9` held-out (`44.5` best val at gen `260`, `31.7` OFF; `random = 16.1`, `forager = 769.3`).
Cross-fostering evaluation (`experiments/ablate_culture.py`, seeds `0..31`, top 8 genomes of `genomes-best.npz`, `imitation_w = 0.66`, `social_eat_w = 0.98`):

| Cross-fostering arm | Learner food | Learner steps alive | Demonstrator food | Steps `0-50` food/step |
| :--- | ---: | ---: | ---: | ---: |
| `cross_foster_forager` (live learner + `forager`) | `16.8` | `52.0` | `564.7` | `0.33` |
| `cross_foster_imitation_off` (`imitation_w = social_eat_w = 0`) | `16.2` | `56.2` | `573.2` | `0.30` |
| `cross_foster_learning_off` (`eta = 0`) | `15.9` | `54.3` | `601.8` | `0.29` |
| `two_gen_conspecific` (same evolved genome) | `11.1` | `55.5` | `0.0` | `0.12` |
| `solo_orphan` (no demonstrator, same world warmup) | `10.8` | `55.4` | `0.0` | `0.12` |

- **Honest negative on cultural colour transmission:** cross-fostered newborns ate `+6.0` (`+55%`) more than solo orphans (`16.8` against `10.8`), yet `imitation_off` (`16.2`) and `learning_off` (`15.9`) kept almost the entire gain. The `+6.0` gain came from spatial local enhancement (spawning beside `forager` inside an active food patch), not learned cultural imitation of the edible colour. Because `GrowingBrain` still lacks shared visual cue encoders (ADR `0003`) or dense local prediction errors (ADR `0004`), neither conspecific demonstrators nor learners solved arbitrary food-vs-poison cues.

### Step 5b follow-up: `culture-v1` with observational plastic retina and peer-death penalty

When both `GROW_RETINA` and `GROW_IMITATION` are active, `GrowingBrain` tracks a 4-weight social trace `ret_e_soc` at the nearest visible neighbour's exact grid cell.
Two zero-initialized evolved weights (`ret_soc_eat_w` for neighbour `eat` and `ret_soc_de_w` for neighbour energy change) can update `ret_w` from observation alone, and `imitation_off` zeros all four social terms (`imitation_w`, `social_eat_w`, `ret_soc_eat_w`, `ret_soc_de_w`).

A matched 400-generation `culture-v1` run with `--grow-retina` (`es-grow-culture1-retina-s0`, `12.9` min) reached `201.4` best val (`rank0 = 208.8`, `off = 93.7`) and `160.9` held-out (`off = 106.2`), a `4.25` times jump over the `37.9` non-retina baseline.
Cross-fostering audit (`experiments/ablate_culture.py`, seeds `0..31`, top 8 of `genomes-best.npz`, `ret_eta = 0.374`, `ret_trace = 0.112`, `imitation_w = 0.99`, `ret_soc_eat_w = -0.27`, `ret_soc_de_w = +0.42`):

| Cross-fostering arm (`es-grow-culture1-retina-s0`) | Learner food | Learner steps alive | Demonstrator food (`alive`) | Steps `150-400` food/step |
| :--- | ---: | ---: | ---: | ---: |
| `cross_foster_forager` (live learner + `forager`) | `55.1` | `73.5` | `570.0` (`272.0`) | `1.65` |
| `cross_foster_imitation_off` | `66.9` | `80.5` | `568.0` (`273.6`) | `1.44` |
| `cross_foster_retina_off` | `36.8` | `60.6` | `584.4` (`272.6`) | `0.93` |
| `cross_foster_learning_off` | `37.8` | `63.9` | `576.7` (`273.6`) | `0.39` |
| `two_gen_conspecific` | `36.4` | `68.5` | `19.3` (`22.1`) | `0.67` |
| `two_gen_conspecific_imitation_off` | `37.8` | `69.0` | `17.7` (`21.6`) | `0.67` |
| `solo_orphan` | `37.4` | `68.9` | `0.0` (`0.0`) | `0.44` |

- **Strong individual retinal learning, still no evolved teaching:** adding `--grow-retina` tripled cross-fostered learner food (`55.1` live and `66.9` `imitation_off` against `16.8` before; `36.8` `retina_off`). Conspecific demonstrators also survived into phase 2 (`19.3` food, `22.1` steps against `0.0` before).
- **Honest negative on `imitation_off`:** turning imitation off raised cross-fostered food (`66.9` against `55.1`, `-11.9` drop) and slightly raised conspecific food (`37.8` against `36.4`). Evolution solved `culture-v1` through fast individual 1-bite retinal trial-and-error (`ret_eta = 0.374`) because `es` trained two naive simultaneous clones (`run_group`) with no penalty when a peer died.
- **Peer-death penalty options added for follow-up runs:** `DEATH_PENALTY` (`--death-penalty`, default `0.0`) subtracts `DEATH_PENALTY * n_died` energy from every surviving agent when any peer dies. That uncompensated energy drop triggers an immediate negative `M(t)` response in `GrowingBrain`. `--death-fitness-penalty` (default `0.0` in `es/search.py` and `es/__main__.py`) also subtracts `penalty * (1 - steps_alive / steps)` from ES training fitness while keeping reported validation food pure.
- **2026-12-03 overnight follow-ups (`MAX_ENERGY`, `ALLOW_CARRY`, `provision-v1`, and 1,000-gen `DEATH_PENALTY` runs):** Full tables and causal ablations appear in [2026-12-03 Overnight Experiments Report](../reports/2026-12-03-overnight-experiments.md). Peer-death penalties lifted clonal `pred-v2` `+48.6%` to `707.7` (`+27.9` `msg_zero` drop, `+4.2` `msg_shuffled` drop, `0.0` kills) and lifted `culture-v1` to `242.6` (still individual retinal learning). Adding `MAX_ENERGY = 104`, `REPRODUCE_COST = 76`, and 1-item `ALLOW_CARRY` gave `+41.5` to `+86.4` causal carry gains over `carry_off` after fixing a simultaneous same-cell pickup duplication bug in `world/setup.py`.

### Information asymmetry for referential signaling (`signal-cue-v1`, `scout-pred-v1`)

In `pred2-dp-stageA`, symmetric sensors produced a contact beacon (`msg_zero` drop `-27.9`), not content-bearing signaling (`msg_shuffled` drop `-4.2`, `I(msg; pred) = 0.020` bits).
To create genuine evolutionary pressure for referential communication without modifying `vendor/jaxlife`, three optional asymmetry rules now exist (all off by default):

- **`SCOUT_VISION_RANGE` (`--scout-vision-range`, default `0`):** slot `0` uses a wider Chebyshev vision radius for grid cells, peers, and predators while slots `1..N-1` keep `VISION_RANGE`.
- **`ASYM_CUE_POLARITY` (`--asym-cue-polarity`, default `False`):** in `FOOD_CUES` worlds, slot `0` privately senses `(episode_polarity, 1.0)` in `obs.self[-2:]` (`+2` inputs on `GrowingBrain`), while peers read `(0.0, 0.0)`.
- **`SPAWN_MIN_SEP` / `SPAWN_MAX_SEP` (default `0.0`):** `spawn_separation_rules` places slots `1..N-1` in a toroidal annulus around slot `0` (for example, `4` to `7` cells: outside `VISION_RANGE = 2`, inside `HEAR_RANGE = 10`).
- **Top-down retinal modulation (`ret_msg_w`, `ret_scent_w`):** with `GROW_RETINA` plus `GROW_SOCIAL` or `ASYM_CUE_POLARITY`, zero-initialized weights let heard messages (`nbr0_msg`) and private scent modulate retinal valence across the grid. Both signs and gains evolve freely, and legacy checkpoints without these keys stay backward-compatible.
- **Two asymmetric benchmarks and role-split ablations:** `signal-cue-v1` (2 clones, uniform `1.5` times poison, `ASYM_CUE_POLARITY = True`, `4..7`-cell spawn annulus, `DEATH_PENALTY = 8`) and `scout-pred-v1` (`pred-v2` with `VISION_RANGE = 1` peers and `SCOUT_VISION_RANGE = 4` scout). `experiments/ablate_social.py` now reports `I(msg_slot0; polarity)` and separate scout (`role0`) against receiver (`role1`) food across `full`, `msg_zero`, and `msg_shuffled`.

First 800-generation baseline and 2,000-generation follow-up on `signal-cue-v1`, plus 1,000-generation `scout-pred-v1` (`pop 256`, `mut_std 0.05`, `ablate_social.py`, 32 held-out seeds, top 8 elites):

| Run | Gens | Held-out full (`off`) | Scout `role0` full (`alive`) | Receiver `role1` full (`alive`) | `role1` `msg_zero` / `shuf` drop | Key MI & wiring |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| `signal-cue1-retina-s0` | 800 | `256.5` (`114.3`) | `245.4` (`144.5`) | `267.6` (`149.1`) | `-8.6` / `+2.3` | `I(msg; pol) = 0.075` bits, `msg_std = 0.325` |
| `signal-cue1-retina-s0-2000` | 2,000 | `326.6` (`83.4`) | **`397.5`** (`224.2`; solo `476.7`) | `255.7` (`148.4`) | `-9.0` / `-8.9` | `I(msg; pol) = 0.001` bits, `msg_std = 0.014`, `0` scent edges |
| `scout-pred1-s0` (`DP 8`, `fit-DP 200`) | 1,000 | **`519.6`** (`348.3`; solo `480.2`) | **`745.4`** (`315.1`) | `444.3` (`207.2`) | `-2.2` / `-1.1` | `I(msg; pred) = 0.025` bits, `msg_std = 0.622`, `0.38` social-in |

- **Honest diagnosis — the sparse sender-receiver bootstrap valley:** both asymmetric arenas created massive role fitness gaps (`+141.8` to `+221.0` food in `signal-cue-v1`; `+301.2` food in `scout-pred-v1`). Yet neither evolved causal referential communication.
  - In `signal-cue-v1` at gen 2,000, the scout solved private scent foraging via dense `ret_scent_w` (`ret_scent_w[1] = -0.62`, jumping `role0` to `397.5` and solo to `476.7`). However, sparse mutation left `0` connections from `scent_polarity` (`input 35`) to message outputs while unused `ret_msg_w` drifted to `-4.54` on the food channel. Once the unused decoder turned toxic, evolution silenced broadcasts (`msg_std: 0.325 -> 0.014`).
  - In `scout-pred-v1` at gen 1,000, the `9` by `9` scout reached `745.4` (`315.1` steps alive) and emitted loud calls (`msg_std = 0.622`, `13.6` message-output synapses). Near-blind `3` by `3` peers stayed in hearing range `71.9%` of the time. Yet peers wired only `0.375` social-input synapses on average, so `msg_zero` and `msg_shuffled` stayed flat (`-2.2` / `-1.1`), and the `+39.4` `group > solo` gain came from predator dilution.
- **Architectural takeaway:** evolving sparse sender encoding and sparse or drifting receiver decoding in one ES loop hits a double-mutation bootstrap valley. Breaking it needs a dense communication head with weight decay on silent channels, or a staged curriculum with a fixed beacon first.
- **`scout-pred-v2` (1 predator):** `scout-pred-v1` with `PREDATORS = 1` and `NUM_BOTS = 1`. The other rules do not change. Deaths measured in 8 arena replays of `es-grow-scout-pred1-s0` (`genomes-best.npz`, genome `0`, seeds `0` to `7`, `4` agents for each seed):
  - On `scout-pred-v1`, `29` of `32` agents died. `13` deaths were within `2` cells of a predator. The other `16` agents starved. Agents moved almost all the time: move costs (`4,507` energy) were almost equal to life and age costs (`4,843` energy).
  - On `scout-pred-v2` with the same genomes, `13` of `32` agents died. Only `2` deaths were within `2` cells of the predator. Most of the deaths were starvation, not predation.
- **`scout-pred-v2` runs (2026-12-05):** 6 runs tested broad architecture changes and more inputs, with no hand-wired pathways. See [the `scout-pred-v2` report](../reports/2026-12-05-scout-pred-v2-experiments.md).
  - No run evolved referential signaling. The largest receiver drop with shuffled messages was `+10.0` food.
  - `scout-pred-v2-wide` (`3` view agents, `4` message channels) gave a call-presence effect only: `msg_zero` cut receiver food by `30.4`, and `msg_shuffled` did not.
  - `64` hidden neurons with `64` starting connections, or `4` phasic hormones, reached the base score (`718.9` at `1,000` generations) in `600` generations (`725.7` and `720.3`).
  - `4` of `5` group genomes ate less in the group than alone (base `718.9` against `829.7`), so the arena rewards spreading out more than listening.

### Specialized unseen mid-life reversal drop-in test (`experiments/test_plasticity_dropin.py`)

Trained `mixed3` checkpoints ran in unseen mid-life reversal worlds (`reversal-cue-v1` flips polarity at step `200`; `reversal-flip-v1` flips motor axes at step `200`; `32` seeds, top 8 genomes).
Each checkpoint ran live against `freeze_at_200` (weights frozen right before the reversal) and `learning_off`:

| Checkpoint | `reversal-cue-v1` pre / post food (`post_poison`) | `reversal-flip-v1` pre / post food (`live` vs `freeze_at_200` vs `lrn_OFF`) |
| :--- | :--- | :--- |
| `mixed3-xover50` (`0` hormones) | `43.2` / `0.4` (`0.874`; `freeze_at_200 = 0.4`) | `83.0` / `6.9` vs `7.5` vs `5.5` |
| `mixed3-xover50-hrm4-costed` (`4` hormones) | `86.1` / `7.6` (`0.694`; `freeze_at_200 = 7.0`) | `174.4` / `93.8` vs `103.8` vs `56.3` (`hrm_OFF = 7.5`) |
| `forager` (adaptive reference) | `297.3` / `397.4` (`0.016`) | `600.6` / `793.9` |

- **`freeze_at_200` cleanly separates self-assembly from reversal learning:** on `reversal-flip-v1`, `mixed3-hrm4-costed` beat `learning_off` post-reversal (`93.8` against `56.3`), yet freezing weights at step `200` scored `103.8`. The post-reversal gain over `learning_off` came from pre-reversal self-assembly (`0` to `199`), not online re-learning after the step-200 flip. Solving mid-life reversal and cultural colour transmission points directly to shared sensory encoders or predictive coding (ADR `0004`).

## Open questions and risks

- **Zero-gradient cold start:** keep `START_NEAR_FOOD` and ramp `r_vis` and predator speed smoothly so early generations have nonzero signal.
- **Weight-sharing gap carries over:** `cue-rand-v1` stays unsolved because 81 visual pixels do not share weights. `obs.agents` neighbor slots have the exact same permutation and non-sharing issue (a lesson about slot 0 does not transfer to slot 1). Fallback: add a shared per-cell or per-neighbor encoder (as in ADR `0003`) or HyperNEAT before testing `ID` memory.
- **Cheap-talk noise:** random messages can jam receivers. Add a small metabolic cost for emitting loud messages and always run the zeroed/shuffled message ablation.
- **Lotka-Volterra predator crashes:** keep evolved reseeding and slow starting predators in multi-generation worlds.
