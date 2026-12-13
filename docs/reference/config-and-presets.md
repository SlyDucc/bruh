---
type: Reference
title: "Configuration and presets reference"
description: "Lists GrowingBrain keys, matter world constants, and sandbox presets with defaults verified against source code."
status: active
tags:
  - configuration
  - growing-brain
  - matter
  - sandbox
  - presets
generated:
  by: human+agent
  at: "2026-12-12T00:00:00Z"
sources:
  - id: adr-0012
    title: "ADR 0012: the material world"
    resource: ../adr/0012-material-world.md
  - id: adr-0013
    title: "ADR 0013: matter evolution curriculum"
    resource: ../adr/0013-matter-evolution-curriculum.md
stale_after: "2027-06-12"
---

# Configuration and presets reference

This reference lists defaults from source code at the base commit.
Each table names the file that holds the default.
Two brain modes exist.
The JaxLife food world reads `world/config.py` defaults.
The matter world reads `brains/io.py` defaults from `matter_brain_config`.

## Growing brain keys

`GrowingBrain` in `brains/growing.py` reads `GROW_*` keys from a config dict.
A missing key uses the brain code default.

| Key | JaxLife food world | Matter mode | Brain code default | Meaning |
| :--- | :--- | :--- | :--- | :--- |
| `GROW_HIDDEN_MAX` | 64 | 64 | 64 | Fixed hidden neuron slots for JAX batching |
| `GROW_INIT_CONNS` | 8 | 16 | 8 | Active input to output connections at birth |
| `GROW_COST_SYNAPSE` | 0.0 | 0.0 | 0.0 | Energy cost per step per active synapse |
| `GROW_COST_NEURON` | 0.0 | 0.0 | 0.0 | Energy cost per step per active hidden neuron |
| `GROW_COST_HORMONE` | 0.0 | 0.0 | 0.0 | Energy cost per step per active hormone weight |
| `GROW_MUT_ADD_CONN` | 0.25 | not set | 0.25 | Chance per child to add one connection |
| `GROW_MUT_DEL_CONN` | 0.15 | not set | 0.15 | Chance per child to delete one connection |
| `GROW_MUT_ADD_NEURON` | 0.08 | not set | 0.08 | Chance per child to split a connection |
| `GROW_MUT_DEL_NEURON` | 0.04 | not set | 0.04 | Chance per child to delete one hidden neuron |
| `GROW_HORMONES` | 0 | 4 | 0 | Slow hormone channels; 0 uses scalar signal only |
| `GROW_HORMONES_PHASIC` | `False` | `True` | `False` | Phasic surprise receptors on hormone channels |
| `GROW_STDP` | `False` | `False` | `False` | Local differential Hebbian trace term |
| `GROW_LIFETIME_RIGL` | `True` | `False` | `True` | Synapse growth and pruning during life |
| `GROW_SYNAPSE_LEVELS` | 0 | 0 | 0 | Whole level weights; 0 uses float weights |
| `GROW_SYNAPSE_SLOTS` | 0 | 0 | 0 | Synapse list size; 0 uses full matrices |
| `GROW_CANDIDATES` | 32 | 32 | 32 | Candidate connections scored at a time |
| `GROW_RETINA` | `False` | `True` | `False` | Plastic retinal filter over the sensory grid |
| `GROW_PREDICTIVE` | `False` | `False` | `False` | Predictive coding and homeostasis (ADR 0004) |
| `GROW_SOCIAL` | `False` | `False` | `False` | Neighbour and message inputs and outputs |
| `GROW_IMITATION` | `False` | `False` | `False` | Neighbour actions and imitation signal term |
| `GROW_VIEW_AGENTS` | 2 | not set | 2 | Nearest neighbours read when social is on |
| `GROW_MSG_CHANNELS` | 2 | not set | 2 | Message channels used when social is on |
| `GROW_CROP_VISION` | `False` | `False` | `False` | Crop the grid input to the vision patch |

The JaxLife defaults live in `FOOD_DEFAULTS` in `world/config.py`.
The matter defaults live in `matter_brain_config` in `brains/io.py`.
The brain code defaults live in `brains/growing.py`.

Mutation chances also appear as `mutate_growing` argument defaults.
`GROW_HIDDEN_MAX` must be 0 or more.
`GROW_INIT_CONNS` must be at least 1.
Cost keys must be 0 or more.

`GROW_SYNAPSE_LEVELS` must be from 0 to 127.
`GROW_SYNAPSE_SLOTS` greater than 0 needs `GROW_SYNAPSE_LEVELS` greater than 0.
`GROW_CANDIDATES` must be at least 1 for a list brain with lifetime growth.

### Companion keys the brain reads

`GrowingBrain` also reads world keys for inputs and outputs.

| Key | Default in food world | Use |
| :--- | :--- | :--- |
| `BRAIN_IO` | `jaxlife` (brain code) | `matter` chooses the matter observation path |
| `BRAIN_SPATIAL_CELLS` | 54 (matter config) | Sensed cells per body in matter mode |
| `BRAIN_SPATIAL_CHANNELS` | 10 (matter config) | Property channels per sensed cell |
| `BRAIN_SCALAR_INPUTS` | 16 (matter config) | Scalar sense values per body |
| `BRAIN_N_OUTPUTS` | 13 (matter config) | Action logits per body in matter mode |
| `BRAIN_RETINA_OUT_CHANNELS` | 2 (matter config) | Retina output channels in matter mode |
| `VISION_RANGE` | 0 | 0 uses the full view; greater than 0 limits the grid |
| `SCOUT_VISION_RANGE` | 0 | Wider vision radius for slot 0 only |
| `HEAR_RANGE` | 0.0 | 0 uses unlimited message range |
| `ALLOW_CARRY` | `False` | One storage slot with pickup and drop |
| `CARRY_CAPACITY` | 32.0 | Maximum food energy in the storage slot |
| `CARRY_MOVE_COST` | 0.1 | Extra move cost per axis while carrying |
| `ASYM_CUE_POLARITY` | `False` | Private cue polarity sense for slot 0 |
| `PREDATORS` | 0 | Physical predator count; 0 adds no predator input |
| `PRED_INITIAL_ENERGY` | 24.0 | Starting predator health for input scaling |
| `FOOD_MAX_PER_CELL` | 64.0 | Maximum food energy in one terrain cell |
| `MESSAGE_SIZE` | 16 | JaxLife message width in the food world |
| `AGENT_NUM_VIEW_AGENTS` | agents divided by 8 | Cap on neighbours read when social is on |

Matter mode sets `BRAIN_IO` to `matter` and needs no JaxLife config.
Legacy mode outputs four logits by default.
Social mode appends message logits.
Predator mode appends the hit logit.
Carry mode appends the carry logit (symbol `push` in JaxLife).

### Shared plasticity constants

`brains/plasticity.py` holds constants for all Hebbian brains.

| Constant | Value | Meaning |
| :--- | :--- | :--- |
| `OUTPUT_LOGITS` | `(0, 1, 3, 4)` | Move x, move y, eat, reproduce logit indexes |
| `M_SCALE` | 8.0 | Energy change that gives signal value near 1 |
| `W_MAX` | 4.0 | Weight clip bound in magnitude |
| `ENERGY_SCALE` | 5.0 | Log energy divisor for the energy input |
| `REPRODUCE_SIGNAL` | 1.0 | Signal value after a birth |
| `INIT_WEIGHT_STD` | 0.1 | Spread of starting weights in fresh genomes |
| `RETAIN_MAX` | 0.95 | Maximum retained share of the last output |
| `OJA_START` | 0.1 | Oja strength in fresh genomes |
| `TERRAIN_FIELDS` | 7 | Fields in one terrain observation cell |

`brains/growing.py` adds `NEW_CONN_STD` 0.05, `GROW_SAMPLE_FLOOR` 0.05, and `UNIT_START` 0.25.
`DEFAULT_HIDDEN_MAX` is 64 and `DEFAULT_INIT_CONNS` is 8 in brain code.

## Matter grid and cells

The frozen grid config lives in `matter/cells.py` as `Config`.

| Field | Default | Rule |
| :--- | :--- | :--- |
| `size_x` | no default | Even and at least 4 |
| `size_y` | no default | Even and at least 4 |
| `size_z` | no default | Even and at least 4 |
| `cell_size_m` | 0.25 | Edge length of one cell in meters |
| `tick_s` | 0.05 | Length of one physics tick in seconds |

`Cells` in `matter/cells.py` holds eight fields per world.
Six fields have shape `(X, Y, Z)`.
Two coarse fields have shape `(X//2, Y//2, Z//2)`.

| Field | Content |
| :--- | :--- |
| `material` | One material id per cell (`uint8`) |
| `temp` | Temperature per cell in degrees (`bfloat16`) |
| `charge` | Electric charge per cell (`int8`) |
| `burn` | Burn ticks left per cell (`uint8`) |
| `age` | Age in ticks per cell (`uint8`) |
| `light` | Light per cell (`bfloat16`) |
| `odor` | Coarse odor field at half resolution |
| `sound` | Coarse sound field at half resolution |

`initial_cells` fills the interior with air.
A bedrock shell covers all six outer faces.

## Matter chemistry scalars

`compile_catalog` in `matter/chemistry.py` stores five scalars.
Catalog rates use per second units.
The compiler converts rates to per tick chances.

| Scalar or constant | Default | Meaning |
| :--- | :--- | :--- |
| `tick_s` | 0.05 | Compile tick length in seconds |
| `cell_size_m` | 0.25 | Compile cell edge in meters |
| `heat_speedup` | 488000.0 | Dimensionless heat diffusion game speed |
| `geo_temp` | 30.0 | Geothermal heat source in degrees Celsius |
| `sky_temp` | 20.0 | Sky heat source in degrees Celsius |
| `SPREAD_RATE_REF` | 0.02 | Reference rate for liquid spread chance |
| `SPREAD_RATE_MAX_PER_S` | 20.0 | Maximum liquid spread rate per second |

`Chemistry` in `matter/chemistry.py` indexes arrays by material id.
Material ids follow catalog file order.
Air has id 0 in the shipped catalog.
The [generated matter tables](matter-materials.md) list per material numbers.

## Matter world config

`WorldConfig` in `matter/world.py` holds frozen world constants.

| Field | Default | Meaning |
| :--- | :--- | :--- |
| `grid` | required | Grid `Config` from `matter/cells.py` |
| `body` | `BodyConfig()` | Body constants from `matter/bodies.py` |
| `max_agents` | 4 | Fixed body count in one world |
| `physics_ticks` | 4 | Physics ticks per agent step |
| `use_pass_rates` | `True` | Use the default pass rate schedule |
| `persist_world` | `False` | Keep cells across body resets when true |

One agent step in `matter/world.py` senses, applies brains, and resolves actions.
The step then runs `physics_ticks` physics ticks.
Burial and body effects run last.
`WorldState` also holds `tick`, `step`, `last_reward_delta`, and the random key state.

### Body config defaults

`BodyConfig` in `matter/bodies.py` holds frozen body constants.

| Field | Default | Field | Default |
| :--- | :--- | :--- | :--- |
| `inventory_size` | 1 | `signal_amp` | 2.0 |
| `allow_place` | `True` | `passive_move_sound` | 0.3 |
| `initial_energy` | 100.0 | `passive_dig_sound` | 0.6 |
| `max_energy` | 150.0 | `temp_comfort_lo` | 5.0 |
| `max_health` | 100.0 | `temp_comfort_hi` | 45.0 |
| `initial_temp` | 20.0 | `temp_harm_rate` | 0.2 |
| `life_cost` | 0.25 | `fire_damage` | 8.0 |
| `move_cost` | 0.35 | `crush_damage` | 15.0 |
| `action_cost` | 0.5 | `starve_damage` | 4.0 |
| `signal_cost` | 0.1 | `heal_rate` | 0.5 |
| `dig_strength` | 60.0 | `health_m_weight` | 1.0 |
| `eat_max_hardness` | 15.0 | `signal_channels` | 0 |
| `push_strength` | 30.0 | `allow_signal` | `True` |
| `hearing_radius` | 12.0 | `allow_hear` | `True` |

The scripted building agents use a larger inventory.
`matter/scripted_build.py` uses `inventory_size` 4 for the step builder.
Tests also use `inventory_size` 3 for race checks.
The default config keeps one slot.
`Bodies` in `matter/bodies.py` holds position, facing, energy, and health arrays.
It also holds temperature, grounded, inventory, alive, and signal arrays.

### Step passes and rates

`matter/step.py` runs eight passes in a fixed order.
`DEFAULT_PASS_RATES` aligns with that order.

| Order | Pass | Default rate |
| :--- | :--- | :--- |
| 1 | `move` | 1 |
| 2 | `support` | 1 |
| 3 | `react` | 2 |
| 4 | `heat` | 2 |
| 5 | `fire` | 2 |
| 6 | `charge` | 2 |
| 7 | `life` | 8 |
| 8 | `fields` | 2 |

A rate greater than 1 runs the pass only on ticks that are multiples of the rate.
`run_tick` shares one block phase (`tick % 8`) across all passes in a tick.
`run_ticks` runs a static count as a scan with `unroll` 1.
Eager calls loop in Python over ticks.

### Senses and actions

`matter/senses.py` builds one observation per body.
Each body reads one forward shifted 9 by 9 by 9 patch.

| Constant | Value | Meaning |
| :--- | :--- | :--- |
| `SPATIAL_CELLS` | 54 | Near cells (27) plus far cells (27) |
| `SPATIAL_CHANNELS` | 10 | Normalized property channels per cell |
| `SCALAR_INPUTS` | 16 | Scalar values per body in legacy mode |
| `PATCH_SIZE` | 9 | Edge length of the sensed patch |
| `HALO` | 6 | Zero pad cells on each spatial face |
| `OPAQUE_THRESHOLD` | 0.25 | Transparency greater than this value reads as see through |

Vocal configs add scalars.
`scalar_inputs_for` returns 16 plus `signal_channels` plus 2.
Dead bodies read zero spatial, scalar, and aim values.

`matter/actions.py` reads 13 logits by default (`N_ACTIONS`).
Each vocal channel past the first adds one logit.
Logits 0 to 6 cover turn, move, climb, aim, and signal.
Logits 7 to 12 choose none, eat, pick up, place, dig, or push.
`brains/io.py` sets `N_ACTIONS` to 13 for the matter brain config.

## Sandbox presets and scenes

Preset scenes live in `scenarios/sandbox_presets.py`.
The headless scene record lives in `matter/sandbox.py` as `Scene`.
Preset names come from `PRESET_NAMES` in `scenarios/sandbox_presets.py`.

| Preset | Builder | Contents |
| :--- | :--- | :--- |
| `empty` | `build_empty_cells` | Soil floor over air; nothing alive |
| `ecosystem` | `build_ecosystem_preset_cells` | Seeded ecosystem layout |
| `building` | `build_building_preset_cells` | Seeded building task layout |
| `step_up` | `build_step_up_preset_cells` | Step up ledge task layout when present |
| `water_cycle` | `build_water_cycle_cells` | Hot pool and cold vapor bank |
| `fire_cycle` | `build_fire_cycle_cells` | Burning wood pile with short burn counters |
| `plant_cycle` | `build_plant_cycle_cells` | Seeds and plants beside water |
| `support_collapse` | `build_support_collapse_cells` | Pillar, cantilever beam, and floating platform |
| `powder_flow` | `build_powder_flow_cells` | Elevated sand pile over air |
| `comm` | `build_comm_preset_cells` | Communication layout when the module is present |

`step_up` and `comm` appear only when the matching module imports.
`build_preset_scene` uses seed 42 and `max_agents` 8 by default.
A built scene starts at tick and step zero.
All eight passes start enabled at `DEFAULT_PASS_RATES`.
Physics ticks start at 4.
Bodies start dead and empty.

`Scene` in `matter/sandbox.py` stores cells, bodies, seed, and counters.
It also stores pass toggles, pass rates, agent kinds, and the preset name.
Scene files use format version 1 (`SCENE_FORMAT_VERSION`).

### Sandbox starter agents

`AGENT_KINDS` in `scenarios/sandbox_presets.py` lists nine kinds.
Scripted kinds return a fresh brain with default parameters.
The `genome` kind needs a loaded genome.
It wraps the genome in a `GrowingBrain` with the loaded or default matter config.

| Kind | Source |
| :--- | :--- |
| `random` | `RandomAgent` in `matter/scripted.py` |
| `reactive` | `ReactiveForager` in `matter/scripted.py` |
| `wait_near_water` | `WaitNearWater` in `matter/scripted.py` |
| `chain` | `ChainAgent` in `matter/scripted.py` |
| `fixed` | `FixedForager` in `matter/scripted.py` |
| `adaptive` | `AdaptiveForager` in `matter/scripted.py` |
| `dam_builder` | `DamBuilder` in `matter/scripted_build.py` |
| `step_builder` | `StepBuilder` in `matter/scripted_build.py` |
| `genome` | `GrowingBrain` with a loaded genome |

Pass names come from `PASS_NAMES` in `matter/sandbox.py`.
The names are `move`, `support`, `react`, `heat`, `fire`, `charge`, `life`, and `fields`.
Interact names are `none`, `eat`, `pick_up`, `place`, `dig`, and `push`.
