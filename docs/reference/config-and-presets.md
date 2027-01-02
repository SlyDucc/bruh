---
type: Reference
title: "Configuration and presets reference"
description: "Lists BrainConfig fields, matter world constants, and sandbox presets with defaults verified against source code."
status: active
tags:
  - configuration
  - growing-brain
  - matter
  - sandbox
  - presets
generated:
  by: human+agent
  at: "2026-12-29T22:20:22Z"
sources:
  - id: adr-0012
    title: "ADR 0012: the material world"
    resource: ../adr/0012-material-world.md
  - id: adr-0013
    title: "ADR 0013: matter evolution curriculum"
    resource: ../adr/0013-matter-evolution-curriculum.md
stale_after: "2027-06-29"
---

# Configuration and presets reference

This reference lists defaults for the installed Sim library and the PyTorch brains.
The matter world reads brain settings from `matter_brain_config`.

## Brain config

`BrainConfig` in `brains/io.py` is a frozen dataclass that holds every brain setting.
`GrowingBrain` in `brains/growing/brain.py` takes one `BrainConfig`.
A field that you leave out uses the `BrainConfig` default.
`BrainConfig.from_dict` and `to_dict` map the fields to the saved keys.

`matter_brain_config` in `brains/io.py` builds the matter settings.
It accepts the saved keys as overrides, so older experiment scripts still work.
New growing brains start with [one hidden layer](../explanation/agent-loop-and-learning.md#how-the-brain-grows-in-depth)
of 256 neurons. The count excludes the input projection, the 64 memory slots, and the readout.
Older checkpoints keep their original layout. Comparison brains use their own architectures.

<!-- generated:begin brain-config -->

| Field | Saved key | Matter config | `BrainConfig` default | Meaning |
| :--- | :--- | :--- | :--- | :--- |
| `architecture` | `GROW_ARCHITECTURE` | `growing` | `growing` | Brain to build: `growing`, `gru`, `gru_memory`, `lstm`, or `transformer` (ADR 0033) |
| `hidden_max` | `GROW_HIDDEN_MAX` | 64 | 64 | Recurrent memory slots per brain in a batch |
| `init_conns` | `GROW_INIT_CONNS` | 16 | 8 | Active plastic connections to action outputs at birth |
| `lifetime_rigl` | `GROW_LIFETIME_RIGL` | `False` | `True` | Synapse growth and pruning during life |
| `hormones` | `GROW_HORMONES` | 4 | 0 | Slow hormone channels; 0 uses scalar signal only |
| `hormones_phasic` | `GROW_HORMONES_PHASIC` | `True` | `False` | Phasic surprise receptors on hormone channels |
| `stdp` | `GROW_STDP` | `False` | `False` | Local differential Hebbian trace term |
| `synapse_levels` | `GROW_SYNAPSE_LEVELS` | 0 | 0 | Whole level weights; 0 uses float weights |
| `synapse_slots` | `GROW_SYNAPSE_SLOTS` | 0 | 0 | Synapse list size; 0 uses full matrices |
| `candidates` | `GROW_CANDIDATES` | 32 | 32 | Candidate connections scored at a time |
| `retina` | `GROW_RETINA` | `True` | `False` | Plastic retinal filter over the sensory grid |
| `retina_evolve` | `GROW_RETINA_EVOLVE` | `False` | `False` | Evolve the number of active retina channels and the plasticity of each |
| `retina_init_channels` | `GROW_RETINA_INIT_CHANNELS` | 2 | 2 | Active retina channels at the start when `retina_evolve` is on |
| `salience_far_heads` | `GROW_SALIENCE_FAR_HEADS` | 0 | 0 | Plastic WTA salience heads over the 27 far slots; 0 disables |
| `salience_near_heads` | `GROW_SALIENCE_NEAR_HEADS` | 0 | 0 | Evolved WTA salience heads over the 27 near slots; 0 disables |
| `salience_far_rays` | `GROW_SALIENCE_FAR_RAYS` | `True` | `True` | Treat far slots as 27 rays with proximity hit-gating; `False` uses 3x3x3 patch coords |
| `predictive` | `GROW_PREDICTIVE` | `False` | `False` | Predictive coding and homeostasis (ADR 0004) |
| `inherit_decay` | `GROW_INHERIT_DECAY` | `False` | `False` | Synapse and retina weights decay toward their inherited values, not toward zero; excludes `synapse_levels` and `lifetime_rigl` |
| `input_rules` | `GROW_INPUT_RULES` | `False` | `False` | Separate learning rule offsets for each kind of input |
| `mut_add_conn` | `GROW_MUT_ADD_CONN` | 0.25 | 0.25 | Chance per child to add one connection |
| `mut_del_conn` | `GROW_MUT_DEL_CONN` | 0.15 | 0.15 | Chance per child to delete one connection |
| `mut_add_neuron` | `GROW_MUT_ADD_NEURON` | 0.08 | 0.08 | Chance per child to split a connection |
| `mut_del_neuron` | `GROW_MUT_DEL_NEURON` | 0.04 | 0.04 | Chance per child to delete one hidden neuron |
| `mut_add_retina` | `GROW_MUT_ADD_RETINA` | 0.04 | 0.04 | Chance per child to add one retina channel |
| `mut_del_retina` | `GROW_MUT_DEL_RETINA` | 0.04 | 0.04 | Chance per child to delete one retina channel |
| `residual_layers` | `GROW_HIDDEN_LAYERS` | 1 | 0 | Number of square hidden matrices the batch can hold |
| `projection_width` | `GROW_PROJECTION_WIDTH` | 256 | 0 | Input projection width. Zero keeps the direct readout |
| `camera` | `GROW_CAMERA` | `True` | `False` | Add 96 filter peak values from the forward camera |
| `camera_grid` | `GROW_CAMERA_GRID` | `True` | `False` | Add 256 edge, contrast, and depth values from the same camera |
| `td_value` | `GROW_TD_VALUE` | `False` | `False` | Learn from the error in a prediction of future reward |
| `plastic_layers` | `GROW_PLASTIC_LAYERS` | `False` | `False` | Learn camera, projection and hidden weights during a life |

<!-- generated:end brain-config -->

### Lifetime learning and optional mechanisms

[ADR 0013](../adr/0013-matter-evolution-curriculum.md) describes learning within a life and the knockout control.
Stage 1 uses plasticity and skips the knockout by default.
The `False` values for `lifetime_rigl` and `predictive` do not turn off Hebbian weight learning.

[ADR 0003](../adr/0003-growing-hebbian-agents-and-environment.md) gives evolution control of lifetime growth and pruning when RigL is on.
The matter default of `False` prevents this form of structural learning, even though bare `BrainConfig` defaults to `True`.
This is a current config restriction, not an evolved choice.
[ADR 0004](../adr/0004-predictive-coding-learning-signal.md) explicitly rejects predictive coding as a default after earlier 2D experiments.

To test either mechanism, pass `GROW_LIFETIME_RIGL=True` or `GROW_PREDICTIVE=True` to `matter_brain_config`.
The saved config records the selected flags.
See [Agent loop and learning](../explanation/agent-loop-and-learning.md) for the difference between lifetime learning and evolution.

`growing_mutator` in `brains/mutate/mutation.py` reads the six mutation fields from the config.

`BrainConfig` checks its fields when you build it.
Each field must have the type of its default, so a count must be an `int` and a flag must be a `bool`.
Cost fields must be finite and 0 or more.
Mutation chances must be from 0 to 1.

`hidden_max` must be 0 or more.
`init_conns` and `candidates` must be at least 1.

For a new brain with `plastic_layers=True`, `matter_brain_config` connects all features to each action by default.
An explicit `init_conns` sets the count. Plastic layers need an input projection.

`synapse_levels` must be from 0 to 127.
`synapse_slots` greater than 0 needs `synapse_levels` greater than 0.
`synapse_levels` greater than 0 excludes `predictive` and dense `lifetime_rigl` (that is, `lifetime_rigl` with `synapse_slots` at 0).

### Companion fields the brain reads

`BrainConfig` also holds the world fields for inputs and outputs.

<!-- generated:begin brain-companion -->

| Field | Saved key | Matter config | `BrainConfig` default | Use |
| :--- | :--- | :--- | :--- | :--- |
| `brain_io` | `BRAIN_IO` | `matter` | `matter` | The matter observation path; no other value is valid |
| `spatial_cells` | `BRAIN_SPATIAL_CELLS` | 54 | 54 | Sensed cells per body in matter mode |
| `spatial_channels` | `BRAIN_SPATIAL_CHANNELS` | 10 | 10 | Property channels per sensed cell |
| `scalar_inputs` | `BRAIN_SCALAR_INPUTS` | 16 | 16 | Scalar sense values per body |
| `n_outputs` | `BRAIN_N_OUTPUTS` | 13 | 13 | Action logits per body in matter mode |
| `retina_out_channels` | `BRAIN_RETINA_OUT_CHANNELS` | 2 | 2 | Retina output channels in matter mode |

<!-- generated:end brain-companion -->

`spatial_channels`, `n_outputs`, and `retina_out_channels` must be at least 1.
`matter_brain_config` takes these five sizes as named arguments.
Each vocal channel past the first adds one output logit.

### Shared plasticity constants

`brains/plasticity.py` holds constants for all Hebbian brains.

<!-- generated:begin plasticity-constants -->

| Constant | Value | Meaning |
| :--- | :--- | :--- |
| `M_SCALE` | 8.0 | Energy change that gives signal value near 1 |
| `W_MAX` | 4.0 | Weight clip bound in magnitude |
| `REPRODUCE_SIGNAL` | 1.0 | Signal value after a birth |
| `INIT_WEIGHT_STD` | 0.1 | Spread of starting weights in fresh genomes |
| `RETAIN_MAX` | 0.95 | Maximum retained share of the last output |
| `OJA_START` | 0.1 | Oja strength in fresh genomes |

<!-- generated:end plasticity-constants -->

`brains/growing/config.py` adds `NEW_CONN_STD` 0.05, `GROW_SAMPLE_FLOOR` 0.05, and `UNIT_START` 0.25.

## Matter grid and cells

The frozen grid config lives in `sim_adapter/cells.py` as `Config`.

<!-- generated:begin grid-config -->

| Field | Default | Rule |
| :--- | :--- | :--- |
| `size_x` | required | Even and at least 4 |
| `size_y` | required | Even and at least 4 |
| `size_z` | required | Even and at least 4 |
| `cell_size_m` | 0.25 | Edge length of one cell in meters |
| `tick_s` | 0.05 | Length of one physics tick in seconds |

<!-- generated:end grid-config -->

`Cells` in `sim_adapter/fields.py` holds ten fields per world.
Eight fields have shape `(X, Y, Z)`.
Two coarse fields have shape `(X//2, Y//2, Z//2)`.
A batch adds a leading world dimension to each field.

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
| `dig_progress` | Dig actions on an unbroken block (`uint8`) |
| `moisture` | Stored water per cell from 0 to 255 (`uint8`) |

`initial_cells` fills the interior with air.
A bedrock shell covers all six outer faces.

## Matter chemistry scalars

`compile_catalog` in `sim_adapter/chemistry.py` reads the material tables and scalars from Sim.

<!-- generated:begin chemistry-scalars -->

| Scalar | Default | Meaning |
| :--- | :--- | :--- |
| `tick_s` | 0.05 | Tick length in seconds |
| `cell_size_m` | 0.25 | Cell edge in meters |
| `heat_speedup` | 488000.0 | Heat diffusion speed factor |
| `geo_temp` | 30.0 | Geothermal heat source in degrees Celsius |
| `sky_temp` | 20.0 | Sky heat source in degrees Celsius |

<!-- generated:end chemistry-scalars -->

`Chemistry` indexes per-material tensors by id. Air has id 0 in the default catalog.
The [material tables](matter-materials.md) list the properties, reaction slots, and transforms.

## Matter world config

`WorldConfig` in `scenarios/world/state.py` holds frozen world constants.

<!-- generated:begin world-config -->

| Field | Default | Meaning |
| :--- | :--- | :--- |
| `grid` | required | Grid `Config` from `sim_adapter/cells.py` |
| `body` | `BodyConfig()` | Body constants from `sim_adapter/fields.py` |
| `max_agents` | 4 | Fixed body count in one world |
| `physics_ticks` | 4 | Physics ticks per agent step |
| `use_pass_rates` | `True` | Use the default pass rate schedule |
| `persist_world` | `False` | Keep cells across body resets when true |
| `fluid_flow` | `False` | Use the full grid for pressure and fluid transport ([ADR 0020](../adr/0020-fluid-flow.md)) |
| `season_ticks` | 0 | Physics ticks in one cycle of regional daylight. Zero keeps sunlight constant |

<!-- generated:end world-config -->

Sim runs on the device that holds the world tensors.
With `fluid_flow=True`, the face solver takes priority over block movement.

One agent step in `scenarios/world/step.py` senses, applies brains, and resolves actions.
The step then runs `physics_ticks` physics ticks.
Burial and body effects run last.
`WorldState` also holds `tick`, `step`, `last_reward_delta`, and the random key state.

### Body config defaults

`BodyConfig` in `sim_adapter/fields.py` reads its defaults from Sim.

<!-- generated:begin body-config -->

| Field | Default | Field | Default |
| :--- | :--- | :--- | :--- |
| `inventory_size` | 1 | `temp_comfort_lo` | 5.0 |
| `allow_place` | `True` | `temp_comfort_hi` | 45.0 |
| `initial_energy` | 100.0 | `temp_harm_rate` | 0.2 |
| `max_energy` | 150.0 | `fire_damage` | 8.0 |
| `max_health` | 100.0 | `crush_damage` | 15.0 |
| `initial_temp` | 20.0 | `starve_damage` | 4.0 |
| `life_cost` | 0.25 | `oxygen_use` | 0.03125 |
| `move_cost` | 0.35 | `oxygen_recovery` | 0.125 |
| `turn_cost` | 0.05 | `drown_damage` | 5.0 |
| `eat_cost` | 0.1 | `heal_rate` | 0.5 |
| `action_cost` | 0.5 | `health_m_weight` | 1.0 |
| `signal_cost` | 0.1 | `signal_channels` | 0 |
| `dig_strength` | 60.0 | `allow_signal` | `True` |
| `eat_max_hardness` | 15.0 | `allow_hear` | `True` |
| `push_strength` | 30.0 | `hearing_radius` | 12.0 |
| `signal_amp` | 2.0 | `parallel_actions` | `False` |
| `passive_move_sound` | 0.3 | `vision_rays` | `False` |
| `passive_dig_sound` | 0.6 | `vision_range` | 24 |

<!-- generated:end body-config -->

The scripted building agents expect a larger inventory.
`scenarios/scripted/build.py` documents `inventory_size` 4 for the dam builder and the step builder.
Tests also use `inventory_size` 3 for race checks.
The default config keeps one slot.
`Bodies` in `sim_adapter/fields.py` holds position, facing, energy, oxygen, and health arrays.
It also holds temperature, grounded, inventory, alive, and signal arrays.

### Step passes and rates

`sim_adapter/step.py` lists the nine passes in execution order.
`DEFAULT_PASS_RATES` gives the schedule for the default four ticks per agent step.
Sim chooses rates for other step lengths with `pass_rates_for_ticks`.
For example, at one tick per step, life and moisture run every second tick.
All other passes run on every tick.

<!-- generated:begin pass-table -->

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
| 9 | `moisture` | 8 |

<!-- generated:end pass-table -->

A pass with rate 1 runs on every tick and gets the block phase `tick % 8`.
A slower pass runs when the schedule clock is a multiple of its rate.
Its phase is `(schedule // rate) % 8`.
The schedule follows the world tick unless you supply `rate_tick` to `run_ticks` or `rate_start_tick` to `run_steps`.
The world tick still controls random draws.

The signed 32-bit schedule clock advances once per physics tick, from `2147483647` to `-2147483648` at wrap.
The rate period is the least common multiple of the pass rates.
The native engine runs the requested ticks on the CPU or GPU.
See [Sim material physics](https://github.com/SlyDucc/sim/blob/main/docs/reference/material-physics.md).

### Senses and actions

`sim_adapter/agents/senses.py` builds one observation per body.
Each body reads one forward shifted 9 by 9 by 9 patch.

<!-- generated:begin senses-constants -->

| Constant | Value | Meaning |
| :--- | :--- | :--- |
| `SPATIAL_CELLS` | 54 | Near cells (27) plus far cells (27) |
| `SPATIAL_CHANNELS` | 10 | Normalized property channels per cell |
| `SCALAR_INPUTS` | 16 | Scalar values per body with no vocal channels |
| `PATCH_SIZE` | 9 | Edge length of the sensed patch |
| `OPAQUE_THRESHOLD` | 0.25 | Transparency greater than this value reads as see through |

<!-- generated:end senses-constants -->

Vocal configs add scalars.
`scalar_inputs_for` returns 16 plus `signal_channels` plus 2.
Dead bodies read zero spatial, scalar, and aim values.

The brain adapter expects <!-- generated:begin action-count -->13<!-- generated:end action-count --> logits by default.
Each vocal channel past the first adds one logit.
Logits 0 to 6 cover turn, move, climb, aim, and signal.
Logits 7 to 12 choose none, eat, pick up, place, dig, or push.
`brains/io.py` sets `N_ACTIONS` to <!-- generated:begin action-count -->13<!-- generated:end action-count --> for the matter brain config.

## Sandbox presets and scenes

`PRESET_NAMES` in `viewer/sandbox/presets.py` gives the display order.
`available_presets()` lists only the presets that the installed Sim library supports.
`build_preset_scene` asks [Sim to generate the cells](matter-guide.md#world-generation) for the selected name and seed.
The viewer adds the body slots, clocks, and pass settings.

| Preset | Contents |
| :--- | :--- |
| `empty` | Soil floor and open air |
| `ecosystem` | Seeded ecosystem |
| `building` | Dam building task |
| `step_up` | Ledge building task |
| `water_cycle` | Hot pool and cold vapor bank |
| `fire_cycle` | Burning wood pile with short burn counters |
| `plant_cycle` | Seeds and plants beside water |
| `support_collapse` | Pillar, cantilever beam, and floating platform |
| `powder_flow` | Elevated sand pile over air |
| `comm` | Communication task |
| `wetland` | Shallow ponds and dense plants |
| `arid` | Sand dunes with food at one oasis |
| `forest` | Dense wood trunks with undergrowth and fruit |
| `highlands` | Steep rock terraces with food on high ground |
| `patchwork` | A mix of biomes in regions with a default side length of 16 cells |
| `groves` | Food patches among small rock outcrops |
| `valleys` | Food patches between rock ridges with passages around the ends |
| `washes` | Shallow pools with sandy banks and stands of plants between ridges |

`build_preset_scene` uses seed 42 and `max_agents` 8 by default.
A built scene starts at tick and step zero.
All nine passes start enabled at `DEFAULT_PASS_RATES`.
Physics ticks start at 4.
Bodies start dead and empty.

`Scene` in `viewer/sandbox/scene_io/scene.py` stores cells, bodies, seed, and counters.
It also stores pass toggles, pass rates, agent kinds, and the preset name.
Scene files use format version 2 (`SCENE_FORMAT_VERSION`).

Use `--sandbox --fluid-flow` to start the viewer with pressure and fluid transport.
The scene stores the solver choice.
For fluid flow, it also stores pressure, velocity, and pending displacement.

Without a flag, the viewer uses the saved solver. New worlds and version 1 scenes use block physics by default.
Use `--fluid-flow` to force face physics or `--no-fluid-flow` to force block physics.
These flags apply to each import. Resets and preset changes keep the active solver.

Conversion to face physics starts at rest with pressure from the material layout.
Conversion to block physics discards face motion.

### Sandbox starter agents

`AGENT_KINDS` in `viewer/sandbox/agent_kinds.py` lists nine kinds.
Scripted kinds return a fresh brain with default parameters.
The `genome` kind needs a loaded genome.
The saved configuration identifies the brain architecture.

| Kind | Source |
| :--- | :--- |
| `random` | `RandomAgent` in `scenarios/scripted/agents.py` |
| `reactive` | `ReactiveForager` in `scenarios/scripted/agents.py` |
| `wait_near_water` | `WaitNearWater` in `scenarios/scripted/agents.py` |
| `chain` | `ChainAgent` in `scenarios/scripted/agents.py` |
| `fixed` | `FixedForager` in `scenarios/scripted/agents.py` |
| `adaptive` | `AdaptiveForager` in `scenarios/scripted/agents.py` |
| `dam_builder` | `DamBuilder` in `scenarios/scripted/build.py` |
| `step_builder` | `StepBuilder` in `scenarios/scripted/build.py` |
| `genome` | `make_brain` in `brains/registry.py` with the saved configuration |

Pass names come from `PASS_NAMES` in `viewer/sandbox/scene_io/scene.py`.
The names are `move`, `support`, `react`, `heat`, `fire`, `charge`, `life`, `fields`, and `moisture`.
Interact names are `none`, `eat`, `pick_up`, `place`, `dig`, and `push`.
