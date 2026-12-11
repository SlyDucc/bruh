---
type: ADR
title: "0013: evolution curriculum in the material world"
description: "Defines a six-stage evolution curriculum for plastic GrowingBrain agents in the 3D material world, from basic foraging to communication, with pass bars and fixed-weight knockout controls at every stage."
status: accepted
tags:
  - architecture
  - curriculum
  - evolution
  - plasticity
  - matter
generated:
  by: human+agent
  at: "2026-12-10T23:45:00Z"
sources:
  - id: adr-0011
    title: "ADR 0011: intelligence roadmap"
    resource: docs/adr/0011-intelligence-roadmap.md
  - id: adr-0012
    title: "ADR 0012: a material world with physics and chemistry"
    resource: docs/adr/0012-material-world.md
stale_after: "2027-06-10"
---

# ADR 0013: evolution curriculum in the material world

- **Status:** Accepted
- **Date:** 2026-12-10
- **Changes:** Connects [ADR 0011](0011-intelligence-roadmap.md) to [ADR 0012](0012-material-world.md). Replaces ad-hoc JaxLife training runs with a staged curriculum in `matter/`.

## Context

[ADR 0012](0012-material-world.md) builds a 3D material world where physics, chemistry, and local senses replace hand-coded arena rules.
Before agents build structures or cooperate, the project needs a clear sequence of evolutionary stages. The sequence climbs from basic foraging to complex social behavior. Each stage needs an explicit pass bar, a baseline to beat, and a knockout test. The knockout test checks whether in-life plasticity does real work.

## Decision

### 1. Hard rules for every stage

1. **Plastic brains only:** every evolved agent uses `GrowingBrain` (`matter_brain_config`) with in-life plasticity on.
2. **No hand-wired brains:** the project codes only the general senses (`matter/senses.py`) and general actions (`matter/actions.py`). Agents never receive material IDs or scripted overrides inside the brain.
3. **Knockout control at every stage:** the project evaluates the same evolved genome with learning off
   (`brains.growing.learning_off`) on held-out seeds. The score measures the causal value of in-life learning. The
   knockout contract is exact. `learning_off` freezes or zeroes synaptic plasticity and decay, lifetime growth and
   pruning, the retina, predictive coding, STDP, and all hormone emission and receptor weights. It keeps inherited
   starting weights, fixed retinal encoder weights, structural masks, and recurrent retention intact. Exploration noise
   (`log_noise`) stays inherited because noise is not learning. Removing noise only in the knockout arm would handicap
   the control. With the same per-step RNG key, actions and state stay bit-identical when the reward signal changes. The
   contract makes no claim across different RNG keys, because inherited noise uses the key.
4. **Seeded randomness and held-out seeds:** every run takes an explicit seed. Training rotates or samples world seeds, and evaluation uses held-out seeds so evolution cannot memorize one map.
5. **Capacity logging:** every generation logs active hidden slots (mean, max, and fraction of the population within 10% of `GROW_HIDDEN_MAX`) and active synapse count. The project sees capacity limits early.
6. **GPU discipline:** run one local GPU job at a time, always under `timeout`.

### 2. Six-stage curriculum

Each stage opens only after its world physics gates pass.

| Stage | Task | Primary fitness | Baselines | Pass bar |
| :--- | :--- | :--- | :--- | :--- |
| 1. Forage | Seeded ecosystem world (`scenarios/ecosystem.py`) | Unclipped non-toxic food energy eaten plus small survival term | `RandomAgent`, scripted `ReactiveForager` | Evolved food `>= 3x` random on held-out seeds, and `learning_off` knockout scores lower |
| 2. Forage under change | Ecosystem or open floor with mid-life valence shift or held-out material | Post-shift non-toxic food energy eaten | `RandomAgent`, `FixedForager`, `AdaptiveForager` | Post-shift food `>= 1.5x` `learning_off` knockout on the same genome, and `>= 3x` random |
| 3. Tool and terrain use | Dammed water and dry soil terrace (Slice 8 Depth task) or heat-reaction chain | Non-toxic food energy eaten | `ReactiveForager`, `WaitNearWater`, `ChainAgent` | Evolved food `>= 1.3x` both `ReactiveForager` and `WaitNearWater` with a verified multi-step chain, and plastic beats `learning_off` |
| 4. Building | Rain, cold, or flood world (after Slice 9 `support.py` and persistent worlds), or step-up ledge (`scenarios/step_up.py`) | Food energy eaten and survival | Same evolved genome with `place` disabled, scripted builder | Evolved agents achieve `>= 1.5x` food or survival over the no-`place` ablation, and plastic beats `learning_off` |
| 5. Cooperation | Heavy matter (`mass > push_strength`), animals, and shared building (after Slice 10) | Group food energy eaten per agent | Same evolved genome evaluated solo, scripted pair | Pair or group food per agent `>= 1.5x` solo evaluation, and plastic beats `learning_off` |
| 6. Communication | Stage 5 tasks with asymmetric local cues (after Slice 10) | Group food energy eaten per agent | Same evolved group with `signal` muted (oracle-against-mute) | Active `signal` group food `>= 1.5x` muted group, and plastic beats `learning_off` |

### 3. Stage 1 details

- **Fitness:** `food_energy_eaten + 0.05 * alive_steps`, where `food_energy_eaten` is the sum of unclipped non-toxic eating energy over the episode. Using unclipped eating energy avoids the `max_energy` ceiling hiding extra food eaten while full.
- **Role of the Stage 1 knockout:** Stage 1 environments vary across seeds (different layouts and mixes of `plant`, `seed`, `fruit`, and toxic `rot`). In-life plasticity can still help. Stage 1 logs and gates the `learning_off` knockout. Stage 2 gives the decisive mid-life shift test if stationary foraging narrows the plastic gap.
- **Replay:** every Stage 1 run saves its best genome to disk so the viewer (`evolutionary_neural_networks.viewer.matter --genome PATH`) can replay it live.

### 4. Stage 4 task redesign (step-up building)

The first Stage 4 water-retention dam runs (`stage4-run1` and `stage4-run2`) showed that the `dam -> water -> soil -> seed -> plant -> fruit` chain is too slow and weak inside 500 steps. Even the scripted `DamBuilder` gained only `+20` food on width-2 worlds and lost food on width-1 worlds. Evolution cannot discover building when placing does not pay.

Stage 4 therefore moves to a **step-up ledge building** task (`scenarios/step_up.py`), while the Slice 9b dam remains as a physics gate:

- **Task:** food (`fruit`, `max_age = 0`) sits on top of an undiggable `rock` plateau `2` cells high (`ledge_height = 2`, rising to `3` for multi-block building). Carryable `brick` blocks sit plentifully on the near floor at least `2` cells away from the ledge, leaving a clear `1`-cell apron next to the wall.
- **Physics:** without `place`, a body cannot climb a `2`-high rock wall (mid-air climbing is impossible and `rock` hardness exceeds `dig_strength`), so `allow_place = False` scores zero. Placing `1` brick in the apron against the wall lets the body climb straight up and reach `600+` food energy at once. At `ledge_height = 3`, climbing needs a `2`-block cantilever (held by `support_pass`) or a `3`-block staircase.
- **Gate-first rule:** before any Stage 4 evolution starts, a scripted `StepBuilder` must beat its own `allow_place = False` ablation by at least `2x` food on `8` held-out rotated seeds. It must also beat the Stage 3 best genome on those same seeds.
- **Rules unchanged:** fitness stays `food_eaten + 0.005 * alive_steps`, layouts rotate across all `4` cardinal sides, and evaluation runs both `allow_place = False` and `learning_off` controls.

## Alternatives considered

- **Start straight at building or cooperation:** random initialization gets zero reward on multi-step chains and stalls evolution. Rejected.
- **Use raw final energy as Stage 1 fitness:** `BodyConfig.max_energy` clips energy at `150.0`, so agents that eat several fruits look identical to agents that eat one. Rejected in favor of unclipped `food_eaten`.
- **Train fixed-weight networks first and add plasticity later:** risks designing worlds and search loops around fixed policies that do not need in-life learning. Rejected by project rules.

## Consequences

### Positive

- Gives one clear ladder from basic foraging to communication with objective pass bars.
- Checks in-life plasticity with a causal knockout at every stage.
- Saves replayable genomes for visual inspection in the 3D viewer.

### Negative and risks

- Stage 1 may need tuning mutation step size or episode length if random genomes rarely touch food on `32 x 16 x 32`.
- Stages 4 to 6 depend on Slices 9 and 10 and cannot run until those slices merge.

## Results

### Stage 1: forage (`experiments/results/stage1-run1/`)

- **Setup:** `300` generations, `64` agents (`8` per world), `400` steps on a `32 x 16 x 32` ecosystem world, `2,374.5` seconds on one RTX 5070 Ti Laptop GPU.
- **Held-out scores at generation `299`:** plastic `126.2`, `learning_off` knockout `13.4` (`9.4x` plastic gain), `RandomAgent` `27.5` (`4.59x` random).
- **Network growth:** active hidden neurons grew from `0` to `9.3` mean (`11` max of `64`, `0%` near cap), and active synapses grew from `16` to `41` mean.
- **Verdict:** PASS.

### Stage 1 re-evolution under limited vision (`experiments/results/stage1-limited-vision/`)

- **Setup:** `300` generations, `64` agents (`8` per world), `400` steps on a `32 x 16 x 32` ecosystem world under limited vision. Runtime was `1245.5` seconds on one RTX 5070 Ti Laptop GPU.
- **Held-out scores at generation `299`:** plastic `186.5`, `learning_off` knockout `6.4` (`29.1x` plastic gain), `RandomAgent` `39.4` (`4.74x` random). Best checkpoint plastic score was `314.0`.
- **Verdict:** PASS. Re-evolution under limited vision clears the Stage 1 bar. Zero-shot re-evaluation had scored `133.0` for the old Stage 1 genome under limited vision.

### Stage 2: forage under change (`experiments/results/stage2-run1/`)

- **Setup:** `150` generations warm-started from the Stage 1 best genome, `64` agents (`4` per world), `400` steps on a `20 x 10 x 20` balanced two-cue world. Per-seed polarity and mid-life valence shift stay unpredictable. Runtime was `558.5` seconds on one RTX 5070 Ti Laptop GPU.
- **Held-out post-shift scores at generation `149`:** plastic `103.1`, `learning_off` knockout `11.3` (`9.2x` plastic gain), `RandomAgent` `18.8` (`5.5x` random), `FixedForager` `15.0`, `AdaptiveForager` `88.1`.
- **Network growth:** active hidden neurons grew to `13.4` mean (`15` max of `64`, `0%` near cap), and active synapses grew to `44` mean.
- **Verdict:** PASS.

### Stage 3: tool and terrain use (`experiments/results/stage3-run1/`)

- **Setup:** `200` generations warm-started from the Stage 2 best genome, `64` solo agents, `500` steps on a `16 x 10 x 16` rotated depth-task world. Runtime was `834.9` seconds on one RTX 5070 Ti Laptop GPU.
- **Held-out scores at generation `199`:** plastic `247.5`, `learning_off` knockout `10.0` (`24.8x` plastic gain), `ReactiveForager` `35.0` and `WaitNearWater` `35.0` (`7.1x` each), `ChainAgent` `352.5`, verified chain `1.00`.
- **Network growth:** active hidden neurons grew to `21.1` mean (`22` max of `64`, `0%` near cap), and active synapses grew to `54.8` mean.
- **Verdict:** PASS.

### Stage 4: building (`experiments/results/stage4-run1/`)

- **Setup:** `200` generations warm-started from the Stage 3 best genome, `64` solo agents, `500` steps on a `16 x 10 x 16` rotated dam world with inventory size `4`. Runtime was `2856.3` seconds on one RTX 5070 Ti Laptop GPU.
- **Held-out scores at generation `199`:** plastic `32.5`, no-place ablation `32.5` (`1.00x` food and survival), `learning_off` knockout `5.0`, `DamBuilder` `57.5` with verified building `0.88`, `RandomAgent` `0.0`. Placed count and verified building stayed `0.00` in every generation.
- **Network growth:** active hidden neurons grew to `30.0` mean (`31` max of `64`, `0%` near cap), and active synapses grew to `68.6` mean.
- **Verdict:** FAIL. The evolved agents forage directly and never discover the pickup, place, and seal chain. The scripted `DamBuilder` passes the building gate on the same held-out seeds. The task is solvable, but this warm start did not find building in `200` generations.

### Stage 4 retry: width-1 curriculum (`experiments/results/stage4-run2/`)

- **Setup:** `200` generations warm-started from the Stage 3 best genome. `64` solo agents, `500` steps on a `16 x 10 x 16` dam world with a one-cell breach, six bricks, and inventory size `4`. Runtime was `2762.8` seconds on one RTX 5070 Ti Laptop GPU.
- **Held-out scores at generation `199`:** plastic `52.5`, no-place ablation `52.5` (`1.00x`), `learning_off` knockout `5.0`, `DamBuilder` `40.0` with verified building `0.63`, `RandomAgent` `12.5`.
- Placed count and verified building stayed `0.00` in every generation. The width-2 run did not start, per the stop rule.
- **Diagnosis:** the best genome has wired `pick_up` and `place` outputs. It attempts pickups but never succeeds. Its inventory stays empty in the probe. The scripted `DamBuilder` also gains no food from placing on width-1 worlds, although sealed worlds keep more garden cells wet.
- **Network growth:** active hidden neurons grew to `36.8` mean (`39` max of `64`, `0%` near cap), and active synapses grew to `79.2` mean.
- **Verdict:** FAIL. The one-cell curriculum run also never places. The full width-2 retry did not run.
- **Note:** Stage 4 runs after the limited-vision PR use the new senses.

### Stage 4 step-up gate (`experiments/results/matter_step_up_gate.json`)

- **Setup:** `8` held-out rotated seeds (`40000` to `40007`), `300` steps, `14 x 10 x 14` grid, inventory size `4`, under limited vision. The scripted `StepBuilder` ran with placing on and off. The Stage 3 best genome and the Stage 1 limited-vision best genome ran zero-shot.
- **Height `2` scores:** `StepBuilder` food `547.5` with verified building `0.75`. The no-place ablation, both evolved genomes, and `RandomAgent` all scored `0.0` food with verified `0.00`.
- **Height `3` scores (report only):** `StepBuilder` food `480.0` with verified building `0.75`. All other agents scored `0.0`.
- **Verdict:** PASS. All five gate clauses hold at height `2`. The gate allowed evolution to start.

### Stage 4 step-up evolution, height 2 (`experiments/results/stage4-stepup-h2/`)

- **Setup:** `200` generations, `64` solo agents, `300` steps on a `14 x 10 x 14` step-up world with ledge height `2` and `14` bricks. The population warm-started half from the Stage 1 limited-vision best genome and half fresh. Runtime was `771.5` seconds on one RTX 5070 Ti Laptop GPU.
- **Held-out scores at generation `199`:** plastic `0.0`, no-place ablation `0.0`, `learning_off` knockout `0.0`, verified building `0.00` at every evaluation. The in-run `StepBuilder` baseline scored food `292.5` with verified `0.50` on the same seeds.
- **Diagnosis:** the best genome never picks up a brick. Its inventory stays empty on all four probe seeds. Its highest body row stays at `y = 3`. Food stayed at zero because the plateau chain never starts.
- **Network growth:** active hidden neurons fell to about `0.1` mean by generation `199`. Survival-only fitness rewarded staying alive without moving.
- **Verdict:** FAIL. The height `3` run did not start, per the stop rule. The task passes its scripted gate, but this warm start did not find the pickup, place, and climb chain in `200` generations.

### Audit-fix re-evaluation (`experiments/results/audit-fix-reval.json`)

The audit fix batch (brief 221) changed exact line of sight, the `learning_off` knockout, action target rules, and physics passes.
Committed stage results therefore use old code.
`experiments/audit_fix_reval.py` re-evaluates each saved best genome on the new code.
It uses the same held-out seeds, evaluation keys, and step counts as each stage run.
It runs no evolution.
The original summary files stay unchanged as historical records.

| Result | Metric | Old plastic | Old knockout | New plastic | New knockout |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `stage1-run1` | food | `126.2` | `13.4` | `83.8` | `6.3` |
| `stage1-limited-vision` | food | `186.5` | `6.4` | `183.1` | `9.4` |
| `stage2-run1` | post-shift food | `103.1` | `11.3` | `75.0` | `13.1` |
| `stage3-run1` | food | `247.5` | `10.0` | `92.5` | `10.0` |

Plastic scores drop on three stages, as expected.
The new knockout freezes hormones and STDP as well as synaptic plasticity.
Exploration noise stays in both arms, per the mail 223 amendment.
Plastic still beats the new knockout on every re-evaluated stage.

One narrowing needs care.
Stage 3 verified-chain fraction falls from `1.00` to `0.75` in both arms on the new code.
Food still separates the arms by about nine times.
The chain claim now rests on food, not on the chain fraction alone.

Stage 4 results (`stage4-run1`, `stage4-run2`, `stage4-stepup-h2`) already fail under the old code.
They stay stale records and need no re-evaluation.
GPU gates 1 to 4 pass on the new code (`matter_gates_audit_fix.json`).
Gate 5 steady generation time improves slightly: `4.27` seconds against `4.57` seconds on pre-fix `main` on the same GPU.
The relative slowdown bar of plus ten percent therefore holds with margin.

### Communication stage (started, brief 216, mail 218)

After Stage 3, a communication stage tests whether agents can use a new vocal channel.
A scout sees fruit through glass in one of two chambers.
A listener behind a baffle cannot see fruit colours.
The listener hears only a signed signal from the scout.
The listener must enter the chamber that holds fruit.

Each life holds six trials of about 60 steps.
After each trial, the listener resets to the walkway.
Chamber food refills for the new side, drawn from the seeded RNG.
Brain state does not reset between trials.
In-life learning across trials is therefore part of the task.

`signal_channels=0` stays bit-identical to the pre-communication code.
With `signal_channels=2`, agents emit and hear two signed channels.

Muted and deaf controls zero one direction each.
Held-out seeds `50000` to `50007` judge the final result only.
Validation seeds `51000` to `51007` guide checkpoint selection.
Training seeds stay under `10000`.
The three seed sets never overlap.

Gate-First applies in this stage.
A scripted scout and listener pair must communicate through the channel first.
Evolution starts only if the gate passes.
Stage 4 building work stays parked while this stage runs.
