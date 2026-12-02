---
type: ADR
title: "0005: biologically grounded cooperative ecosystem"
description: "Records the draft design for a multi-agent food world where limited vision, sound signals, predators, ephemeral super-patches, and sexual reproduction make cooperation necessary."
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
  at: "2026-12-02T00:32:00Z"
stale_after: "2027-06-02"
---

# ADR 0005: biologically grounded cooperative ecosystem

- **Status:** Draft. Captures the agreed biological principles and open design options before implementation.
- **Date:** 2026-12-02

## Context

In the current arena benchmarks (`food-v1`, `patch-v3`, `water-v3`, `cue-rand-v1`, `flip-v1`), each agent runs alone.
An agent sees a 9 by 9 grid (`TERRAIN_VIEW_RANGE = 4`), ignores other agents, and reproduces by asexual mutation only.
To study the social brain hypothesis with `GrowingBrain`, the world must make cooperation necessary for survival and reproduction.

Earlier brainstorming rejected two artificial game mechanics because they do not match biology:

- **Magic radius energy bonuses:** real food does not double in calories when two animals stand near it.
- **Hard-coded non-eating scout castes:** outside eusocial insects, scouts have the same body and eyes as other group members.

Cooperation in nature comes from physical limits, sensory asymmetries, predator risk, finite shareable resources, and kin or mate selection.

## Design principles (draft)

Four biologically grounded mechanisms work together in one energy-conserving world, with a fifth pillar for non-genetic knowledge pass-down:

1. **Limited vision with longer-range sound or chemical signals:**
   - Every agent shares the same short sight range (for example, `r_vis = 2`, a 5 by 5 window).
   - To keep JAX tensor shapes fixed, mask outer cells of the 9 by 9 view to zero instead of changing array sizes.
   - Sound or chemical calls (`message`) travel farther than vision (for example, 8 to 12 cells, decaying with distance).
   - This asymmetry lets scouting and sentinel behavior emerge naturally without hard-coded roles.
   - `GrowingBrain` adds compact neighbor and message inputs from `obs.agents` (nearest agents: relative position, presence, and message channels) plus message outputs.

2. **Predators and group defense:**
   - Predator bots chase the nearest agent in range and kill or drain isolated agents (`1` against `1`).
   - When 2 or more prey agents stay within defense radius `R_def` (about 3 cells), the predator flees or takes counter-damage.
   - Limited vision makes spread-out eyes and long-range alarm calls vital for survival.
   - Start predators slower than prey (about `0.7` times `MOVE_SPEED`) so early populations can learn to escape or rally before predator speed increases.

3. **Finite shareable resources (no magic multipliers):**
   - **Ephemeral super-patches:** rich clusters hold more energy than one agent can eat before `FOOD_DECAY` clears them. Sharing costs the finder almost nothing while feeding nearby kin or mates.
   - **Large mobile or defensive prey (later option):** a large prey bot flees or fights off a lone hunter. Two or more flanking agents bring it down and split the finite carcass.

4. **Local sexual reproduction with module-safe crossover:**
   - Two living agents within mating radius `R_mate` (about 2 cells) can mate if each has at least 64 energy. They split the birth cost (`24` each for a child that starts with `32`).
   - Children spawn near their parents, creating local kin clusters that support cooperation (Hamilton's rule) and mate availability.
   - Naive weight averaging breaks neural networks (the permutation problem). For `GrowingBrain`, cross global plasticity scalars uniformly and swap whole hidden neurons atomically (row, column, `abcde`, `retain`, `oja` together).
   - Gate mating by structural mask overlap or local ancestry so hidden slots stay homologous.
   - To avoid sparse-population extinction spirals (Allee effect) during early training, keep a costlier asexual fallback. For example, set asexual birth to `140` energy against `64` each for sexual birth until populations stabilize.

5. **Overlapping generations and cultural transmission (passing down knowledge):**
   - Social inheritance beats genes and solo learning when local rules change every 3 to 5 lifetimes (for example, seasonal cues every 1,500 steps).
   - Children spawn next to experienced parents with active Hebbian plasticity (`GrowingBrain`) and imitate parents (behavioral inheritance) or read terrain marks (`terrain.bits` stigmergy).
   - Check real non-genetic inheritance with a **cross-fostering test**. Move a newborn from Population A into Population B and compare its adaptation speed against a solo orphan.

## Planned build order

1. **Sensory and signaling inputs:** add nearest-agent and message inputs and outputs to `GrowingBrain` (zero-masked by default so older checkpoints still load).
2. **Cooperative multi-agent arena (`coop-v1`):** test 2 to 4 agents with limited vision (`r_vis = 2`), longer-range messages, and ephemeral super-patches. Compare learning ON against OFF, messages ON against OFF, and active brain size against solo `patch-v3`.
3. **Predator defense arena (`pred-v1`):** add group-deterred predator bots on top of `coop-v1` and check alarm calls and rallying.
4. **Open-world sexual reproduction (`train` and `viewer`):** add local pair mating and neuron-atomic crossover to the 64-agent world, then transplant arena-bootstrapped `growing` genomes.

## Open questions and risks

- **Zero-gradient cold start:** if limited vision and predators kill newborns before they eat, selection stalls. Keep the `START_NEAR_FOOD` pattern and ramp vision mask, predator speed, and mating rules gradually.
- **Lotka-Volterra cycles:** predators can wipe out small prey populations. Keep evolved reseeding and slow starting predators.
- **Cheap-talk noise:** random message noise can flood nearby receivers. Add a small metabolic cost for emitting loud messages, or test message ablation (zeroing received messages) as a standard check.
- **Social brain test:** measure whether active synapses and hidden neurons in `GrowingBrain` grow larger in `coop-v1` and `pred-v1` than in solo `patch-v3` under the same size energy cost.
