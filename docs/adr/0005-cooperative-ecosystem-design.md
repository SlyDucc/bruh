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
2. **Clonal cooperative arena (`coop-v1`, Stage A):** 2 to 4 clones, `r_vis = 2`, `r_hear = 10`, ephemeral super-patches, `START_NEAR_FOOD`. Measure all five social metrics and run the matched-input social-brain control.
3. **Physical predator arena (`pred-v1`, Stage A then Stage B):** add `hit`-based predators on top of `coop-v1`, then test mixed-genome Stage B groups for free-rider resistance.
4. **Sexual crossover in ES, then open world:** add neuron-atomic crossover to `es/search.py` and check that it beats mutation-only. Then port local pair mating to a large-population open world.
5. **Cultural transmission (later):** add behavioral imitation inputs/modulator or stigmergy and run the cross-fostering test.

## Open questions and risks

- **Zero-gradient cold start:** keep `START_NEAR_FOOD` and ramp `r_vis` and predator speed smoothly so early generations have nonzero signal.
- **Weight-sharing gap carries over:** `cue-rand-v1` stays unsolved because 81 visual pixels do not share weights. `obs.agents` neighbor slots have the exact same permutation and non-sharing issue (a lesson about slot 0 does not transfer to slot 1). Fallback: add a shared per-cell or per-neighbor encoder (as in ADR `0003`) or HyperNEAT before testing `ID` memory.
- **Cheap-talk noise:** random messages can jam receivers. Add a small metabolic cost for emitting loud messages and always run the zeroed/shuffled message ablation.
- **Lotka-Volterra predator crashes:** keep evolved reseeding and slow starting predators in multi-generation worlds.
