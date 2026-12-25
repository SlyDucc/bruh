---
type: Reference
title: "Matter guide: cells, passes, properties, cycles, and agents"
description: "Describes cell fields, physics passes, catalog properties, material cycles, senses, and actions in the matter world, with file and function references."
status: active
tags:
  - matter
  - cells
  - physics
  - catalog
  - cycles
  - bodies
  - senses
  - actions
generated:
  by: human+agent
  at: "2026-12-11T00:00:00Z"
sources:
  - id: adr-0012
    title: "ADR 0012: the material world"
    resource: ../adr/0012-material-world.md
stale_after: "2027-06-11"
---

# Matter guide: cells, passes, properties, cycles, and agents

This guide covers agents in this repository and the [physics engine](https://github.com/SlyDucc/matter-physics).
References that start with `matter_physics/` point to the installed engine.
The [generated matter tables](matter-materials.md) list every catalog number.
This guide explains only what each field and property does, and where.
Code references use the form `file:function`.

## What a cell holds

One grid cell holds ten fields (`matter_physics/cells.py:Cells`):

- `material` holds one material id per cell.

- `temp` holds temperature in degrees Celsius.

- `charge` holds electric charge as an integer from -127 to 127.

- `burn` holds the burn ticks that remain for the cell.

- `age` holds age in ticks and stops at 255.

- `light` holds the light level at the cell position.

- `odor` holds odor strength on a half-resolution grid.

- `sound` holds sound strength on the same coarse grid.

- `dig_progress` counts the dig actions on a block that is not broken yet.

- `moisture` holds stored water from 0 to 255. The value 255 means that water fills the whole cell.

The first five fields and `moisture` travel with matter in the move pass. Light, odor, and sound fields belong to positions. The move pass leaves those three fields at their cells. Dig progress resets when the material of its cell changes. Default cell size measures 0.25 meters and default tick length 0.05 seconds.

Gravity pulls toward `y = 0` (`matter_physics/cells.py:Config`).
A new world starts with an air interior and a bedrock shell.

Temperature starts at the catalog `start_temp` of each material.
Every other field starts at zero (`matter_physics/cells.py:initial_cells`).

The catalog holds <!-- generated:begin catalog-count -->24<!-- generated:end catalog-count --> materials in four states. Gases: `air`, `fire`, `smoke`, `steam`, and `vapor`. Liquids: `water`, `oil`, and `mud`. Powders: `ash`, `sand`, `soil`, `clay`, `seed`, and `rot`. Solids: `bedrock`, `rock`, `brick`, `glass`, `plant`, `fruit`, `wood`, `metal`, `chargedmetal`, and `ice`. Pass code reads catalog tables and names no material.

Only world construction looks materials up by name.

## Fluid flow

Use `--sandbox --fluid-flow` in the viewer or set `WorldConfig.fluid_flow=True` before you call `init_world`.
For a grid without agents, call `matter_physics/fluids/flow.py:enable_flow` before you call `run_ticks`.
The default block solver stays available for comparison under [ADR 0020](../adr/0020-fluid-flow.md).

`matter_physics/fluids/flow.py:flow_pass` starts with pressure from the weight of each fluid column.
Each tick uses gravity, viscosity, wall drag, and 16 pressure corrections.
Pressure is in pascals at cell centers.
Each cell stores velocity in meters per second and displacement in cell widths on its three positive faces.

At a free surface, the solver accounts for half a cell of density difference on each side of a transfer.
This keeps a one-cell height difference from reversing the flow every tick.
A liquid can spill over a ledge and fall on a later tick.
An unstable vertical pair can exchange places with zero net volume flow.

Each cell chooses a neighbor after one cell width of travel.
A closed path moves one parcel per face.
A path that ends at a wall cannot move parcels.
Unlike gases can also exchange by diffusion on unused faces with a coefficient of `2e-5 m²/s`.

Use `--fluid-flow` with `experiments/gates/gate5_speed.py` or `experiments/gates/scripted_gates.py`.
For the block baseline, omit the flag and keep all other arguments the same.
Gate 5 reports peak device bytes when the backend supplies them.
The three movement times in `movement_s_base_pressure_full` use the initial batch after compilation.
They measure the base pass, the pass with pressure iterations, and the full pass with path selection, in seconds.

## Rust physics on the CPU

The Rust library in `matter/rust/` runs the same senses, actions, physics and body effects as JAX, for the CPU only ([ADR 0037](../adr/0037-rust-cpu-physics.md)).
The brains stay in JAX.
Install Rust with [rustup](https://rustup.rs), then build the library one time on each computer:

```bash
.venv/bin/python -m evolutionary_neural_networks.matter.native
```

Add `--rust-physics` to a stage command, or set `WorldConfig.rust_physics=True`. It does not work together with `cuda_passes`.
Build the library again after you change a file in `matter/rust/src/`.

The library gives the same cells as the JAX passes when JAX runs them one operation at a time.
A compiled JAX rollout rounds a few float values differently in the last bit, so long runs of the two engines can drift apart.
The library uses one thread for each CPU core and skips cells that a pass cannot change.
A thread looks for the next call for 2 ms before it sleeps. This makes one run faster, and two runs at the same time on one computer slower.

On a computer with a GPU, Stage 1 keeps the brains on the GPU and the world on the CPU.
Each step moves the senses to the GPU and the action logits back.
This is slower than JAX alone on the GPU, by 4 to 17 times in the measurements of ADR 0037. Leave out `--rust-physics` on such a computer.
The other stages run each rollout as one program, which cannot use two devices. Set `JAX_PLATFORMS=cpu` to use `--rust-physics` with them.

The JAX passes come from the `matter_physics` package. When you raise its version and a pass has a new rule, change the Rust pass of the same name too.
For a change to the senses, the actions or the body effects, change `matter/rust/src/agents/`.
The tests in `tests/python/matter/native/` compare the two.

## How one tick runs

`matter_physics/step.py:run_tick` runs the passes in `DEFAULT_PASSES` order.
The schedule tuple `DEFAULT_PASS_RATES` gives
<!-- generated:begin pass-rates -->`(1, 1, 2, 2, 2, 2, 8, 2, 8)`<!-- generated:end pass-rates -->.
A direct call to `run_tick` or `run_ticks` uses `rates=None` by default, so every pass runs on every tick.
`WorldConfig.use_pass_rates` defaults to `True`, so world steps use the schedule.
A pass with rate `r` runs when the tick number is a multiple of `r`.

A pass with rate 1 gets the block phase `tick % 8`. A pass with a higher rate gets the phase `(tick // rate) % 8`, so it visits every phase over its run ticks.

Block passes use the phase to choose the block offset. The optional fluid solver also reads faces across blocks.

The world step wraps physics ticks with agent steps (`world/step.py`).
Bodies sense first and act next.
Physics ticks then run on the acted cells.
Burial resolution and body effects run after physics.
No health pass exists in `DEFAULT_PASSES`.
Body harm lives in `bodies.py:apply_body_effects` instead.

Passes in step order:

1. Move, rate 1 (`matter_physics/physics/move/__init__.py:move_pass`).
   Cells swap inside 2 by 2 by 2 blocks under gravity and flow rules.
   Denser movable cells drop, powders and liquids slide diagonally down.
   By default, a liquid also moves sideways by spread chance toward a drop at most 8 cells away, and rests on level ground.
   Gases mix sideways by spread chance.
   With `WorldConfig.fluid_flow=True`, the move pass uses the [face solver](#fluid-flow) for liquids and gases.

2. Support, rate 1 (`matter_physics/physics/support.py:support_pass`).
   The pass runs on every move tick and recomputes support distance each tick.
   A break solid breaks when support distance exceeds `span`.
   A broken cell takes `break_into` and resets age and burn.
   A fall solid drops one cell per move tick and keeps its material.
   Stacked fall cells in one column drop together, so no gaps form.
   Material, temp, charge, burn, and age travel with the falling cell.
   A block on flowing sand follows the sand down with no lag.
   A fall pushes aside lighter gas or liquid under it as it drops.
   It stops on a solid, a powder, the floor, or a denser fluid under it.
   A landed block becomes supported on the next tick and stays put.

3. React, rate 2 (`matter_physics/chemistry/react.py:react_pass`).
   Paired neighbor cells test catalog contact reactions.
   Temperature, charge, and burn gates limit each reaction slot.
   A changed cell resets age and burn to zero.

4. Heat, rate 2 (`matter_physics/physics/heat.py:heat_pass`).
   Heat conducts between face neighbors by thermal diffusivity.
   The bottom row holds `geo_temp` and the top row holds `sky_temp`.
   Phase thresholds then change materials at high and low temperatures.

5. Fire, rate 2 (`matter_physics/chemistry/fire.py:fire_pass`).
   Burning cells heat neighbors and heat themselves.
   A cell with `burn_ticks` ignites by a flammability draw when it touches a burning neighbor or sits at 300 degrees or more.
   Burned-out cells turn into `burn_into` or fall back to air.

6. Charge, rate 2 (`matter_physics/physics/charge.py:charge_pass`).
   Charge diffuses only between conducting materials.
   Nonzero stored charge triggers `charged_into` and clears charge.

7. Life, rate 8 (`matter_physics/biology/life/step.py:life_pass`).
   Light recomputes from the top through each row transparency.
   Age rises by one on each run and `age_into` fires at `max_age`. The new cell does not burn.
   Emit rules write products into empty neighbor cells or self.

8. Fields, rate 2 (`matter_physics/signals/fields.py:fields_pass`).
   Odor and sound decay and diffuse on the coarse grid.
   Material odor rates add fresh odor after diffusion.
   Sound gets no physics source in this pass.

9. Moisture, rate 8 (`matter_physics/physics/moisture.py:moisture_pass`).
   Porous cells soak up water from a source beside them, and faster from a source above.
   Moisture spreads between porous neighbors and dries at faces that touch air.

## What each catalog property does

Catalog records define `name`, `color`, `state`, and `density` at minimum.
The compiler turns rates per second into per-tick chances.
`matter_physics/chemistry/tables.py:rate_to_chance` applies the formula `1 - exp(-rate * tick_s)`.
Missing `*_into` fields mean no change and missing thresholds mean infinity.
Default `heat_capacity` measures 1000 joules per kilogram per kelvin.
Default `start_temp` measures 20 degrees Celsius.

A pass that skips ticks does not scale the chance, so a pass with rate 2 acts at half the speed of a run on every tick.
Contact reactions are slower again, because `react` tries each pair of touching cells on only 1 or 2 of each 8 runs.

Movement properties:

- `state` chooses the move rules for a cell (`matter_physics/physics/move/__init__.py:move_pass`).

- `density` sets swap order, with gas density scaled by temperature.

- `viscosity` sets liquid sideways spread through `matter_physics/chemistry/tables.py:spread_chance`.

- `mass` limits pushes in `interact.py:_apply_interact`.

- `hardness` limits eating and digging in `interact.py:_apply_interact`.
- `dig_steps` sets the number of successful dig actions needed to break a cell.
- `dig_energy` sets the total energy cost. Each action costs `dig_energy / dig_steps`.

No physics pass reads `mass` or `hardness` on `main` today.
Bodies pass through liquid and gas cells only (`bodies.py:is_passable`).
The `empty` tag marks air in `matter_physics/chemistry/compile.py:compile_catalog`.
Emit writes and action clearing target empty-tagged materials.

Support properties:

- `span` sets the support distance a solid tolerates (`matter_physics/physics/support.py:support_pass`).

- `unsupported` is `fall` or `break` and picks the unsupported action.

- `break` needs a `break_into` product, and the schema rejects `break` without one.

- `wood`, `brick`, and `glass` set `unsupported` to `break`.

- `rock`, `metal`, `ice`, `plant`, `fruit`, `bedrock`, and `chargedmetal` take the default `fall`.

- Fall solids need no `break_into` product.

- `break_into` names the product after an unsupported break solid breaks.

- `brick` breaks into `clay`, `glass` into `sand`, and `wood` into `ash`.

- A fall drops through gas or liquid only when the cell under it is lighter.
  `rock` sinks through `water`.
  `ice` falls through `air` and floats on `water`.

- Powder cells and shell solids count as ground at distance zero.

Reaction properties:

- Contact reactions live in `chemistry/tables.py` tables with two slots per pair.

- `matter_physics/chemistry/react.py:react_pass` checks temp, charge, and burn gates per slot.

- `rate_per_s` becomes a per-tick chance in the compiler.

- Two-way reactions also fill the mirrored pair slot.

- `one_way` reactions fill only the listed ordered pair.

Heat properties:

- `conductivity` and `heat_capacity` feed `matter_physics/chemistry/compile.py:_diffusivity`.

- Diffusivity equals conductivity over density times heat capacity.

- `matter_physics/physics/heat.py:heat_pass` moves heat by diffusivity each tick.

- `temp_high` and `high_into` change a cell over the threshold.

- `temp_low` and `low_into` change a cell under the threshold.

- Thresholds act strictly, so cells at a threshold stay unchanged.

- A phase change resets age and burn to zero.

Fire properties:

- `flammability` gives the per-tick ignite chance (`matter_physics/chemistry/fire.py:fire_pass`).

- `burn_ticks` sets burn duration after ignition, from 0 to 255 fire pass runs.

- `burn_into` names the burned-out product.

- `burn_heat` gives degrees per second to each burning neighbor.

- A cell at 300 degrees or more can ignite without a burning neighbor
  (`matter_physics/chemistry/fire.py:AUTO_IGNITE_TEMP`).

- A burned-out cell with no `burn_into` falls back to air.

Charge properties:

- `conducts` lets charge diffuse into and out of a material.

- `charged_into` fires at any nonzero stored charge (`matter_physics/physics/charge.py:charge_pass`).

- `metal` conducts and turns into `chargedmetal` once charged.

- `chargedmetal` also conducts and holds no onward transform.

- `water` conducts charge and keeps no `charged_into` product.

Life and field properties:

- `max_age`, from 0 to 255 life pass runs, and `age_into` drive aging
  (`matter_physics/biology/life/aging.py:advance_age`).

- `transparency` multiplies light down each column (`matter_physics/biology/life/light.py:column_light`).

- Emit rules name `product`, `direction`, `need`, and temperature range.

- Direction `up`, `down`, or `any` writes only into empty cells.

- Direction `self` rewrites the source cell itself.

- `min_light` sets the light that an emit rule needs at the source cell.

- `need_below` names the material that an emit rule needs in the cell below.

- `need_moisture_below` sets the moisture that an emit rule needs in the cell below, from 0 to 1.
  `consume_moisture_below` takes that much moisture from the cell when the rule fires.

- `odor` adds odor at the material rate (`matter_physics/signals/fields.py:fields_pass`).

Water storage properties ([ADR 0029](../adr/0029-cell-moisture-and-plant-ecology.md)):

- `water_capacity` sets the most moisture a cell can hold, from 0 to 1. A value of 0 blocks seepage.

- `water_wicking` sets how fast moisture spreads to porous neighbors.

- `water_source` marks materials that wet the porous cells beside them, such as `water`.

- `evap_rate` sets how fast a cell dries at a face that touches air. Warm cells dry faster.

- Moisture lowers the ignite chance of a cell and darkens its color for agents by up to 35 percent.

Body properties:

- `edible` lets agents eat the material from the world or inventory. Toxic food can still cause harm.
- `submerges` marks materials that consume oxygen when they cover the body and its airway.
- `energy` pays out on eating and `toxicity` costs health (`interact.py:_apply_interact`).

- `damage` sets contact harm; the largest value at the body cell and its face neighbors applies (`bodies.py:apply_body_effects`).

- `carryable` gates pickup of a cell payload.

- `color`, `state`, and density feed the first sense channels.

## Material cycles

Water cycles through `heat_pass` phase changes and one reaction. `water` turns to `steam` over 100 degrees and to `ice` under 0 degrees. `ice` melts to `water` over 0 degrees. `steam` condenses to `water` under 100 degrees. `vapor` condenses to `water` under 23 degrees. A `water` and `air` reaction creates `vapor` at 25 degrees and over.

A `fire` and `water` reaction turns both cells into `steam`. Exact thresholds act strictly at the boundary values.

Fire cycles burn fuels into `ash` and `smoke`. `plant`, `fruit`, `seed`, and `wood` burn into `ash`. `oil` and `fire` burn into `smoke`. `ash` and `water` react into `mud` plus `water`. `clay` fires into `brick` at 500 degrees and over. `sand` fires into `glass` at 700 degrees and over.

Unsupported `brick` breaks back to `clay`. Unsupported `glass` breaks back to `sand`. Unsupported `wood` breaks back to `ash`. Unsupported fall solids such as `rock` and `ice` drop intact instead.

A `seed` can become a `plant` between 5 and 40 degrees. It needs light and `soil` below it with 10 percent moisture or more, and it takes some of that moisture. A `plant` with light and moist ground can grow a `fruit` in an empty cell across a random face between 10 and 35 degrees. A `fruit` with light can release a `seed` in the same way between 5 and 40 degrees.

`plant` and `fruit` age into `rot`. `rot` and a `seed` that does not sprout age into `air`.

Agents can eat `seed`, `plant`, `fruit` and `rot`. Eating `rot` also costs health. Burning interrupts the life cycle at any stage.

## How agents sense the world

`senses.py:sense_all` returns three arrays per body. Spatial features measure `(54, 10)` values. Scalars measure 16 values and aim features measure 10 values. Dead bodies read zero in every output array. One 9 by 9 by 9 patch surrounds each body for sensing. The patch center shifts two cells forward from the body cell.

Rotation turns world axes into forward, up, and right axes. The body cell sits at patch index `(2, 4, 4)` after rotation.

Near cells fill 27 rows at full patch detail. Far rows pool each 3 by 3 by 3 block into one row. Far pooling averages visible cells only. Ten channels describe each cell in order. Channels 1 to 3 hold catalog color scaled to 0 to 1. Channel 4 holds state scaled by one third.

Channel 5 holds log density scaled by 0.1. Channel 6 holds tanh-scaled temperature and channel 7 holds light. Channel 8 holds tanh odor and channel 9 holds tanh sound. Channel 10 marks live bodies except the sensing body itself.

Limited vision masks most channels (`senses.py:_sense_one`). A forward field-of-view mask hides cells behind the eye plane. Line of sight steps from the eye cell to each target cell. A cell counts as see-through only at transparency over 0.25.

The eye cell always counts as clear. Color, state, density, and light obey the visibility mask.

Temperature and presence also show at touch cells. Touch cells see the six face neighbors of the eye cell. Odor and sound channels stay unmasked at every patch cell. Out-of-grid patch cells read as zero values.

The scalar vector summarizes the body itself (`senses.py:_scalar_vector`). It holds energy and health fractions of their maxima. Body temperature, grounded flag, and facing one-hot follow. Inventory fill fraction, six values for the top filled inventory slot, and the oxygen fraction close the vector. Carried values read zero for an empty slot.

Aim features repeat the ten channels at the aim cell.

## How agents act

`actions.py:apply_actions` reads 13 logits per body. Logit 0 turns and logits 1 and 2 move. Logit 3 climbs or jumps and logits 4 and 5 aim. Logit 6 signals and logits 7 to 12 choose one interact action. Interact choices run none, eat, pick up, place, dig, and push. Argmax picks the choice and ties keep `none`.

Bodies resolve one at a time in a drawn order. An earlier body wins contested target cells. Every living body pays `life_cost` 0.25 per step by default. Costs come from `BodyConfig` in `bodies.py:BodyConfig`.

Turning and movement:

- Logit 0 over 0.33 turns facing one step clockwise.

- Logit 0 under -0.33 turns facing one counterclockwise step.

- Logit 0 at zero keeps the current facing at no cost.

- The larger of logits 1 and 2 picks the move axis.

- Move intent needs absolute logit over 0.33 on `main`.

- Sign picks forward or backward, left or right along that axis.

- Horizontal movement needs ground contact and a free target.

- Airborne bodies fall one cell into a free cell under them.

Climb, jump, aim, and signal:

- Logit 3 over 0.33 climbs onto a blocking cell from ground.

- Climb also needs free cells over start and target.

- Logit 3 over 0.33 jumps one cell up without horizontal intent.

- Logit 4 pitches aim up or down past 0.33.

- Logit 5 yaws aim right or left past 0.33.

- Strong pitch with small yaw aims straight up or down.

- Absolute logit 6 over 0.2 emits a signal sound.

- Signal sound adds absolute logit times `signal_amp` 2.0 at the body.

- Signal cost charges `signal_cost` 0.1 times absolute logit.

- Turning charges `turn_cost` 0.05 when facing changes.

Interact actions target the cell one aim step from the body.
The target must sit strictly inside the outer shell.
Inventory holds `inventory_size` slots (`bodies.py:BodyConfig`).
Default configs hold one slot and stage configs hold more.

Eat and pickup:

- Eat needs an `edible` target with hardness at most 15.

- Every eat choice charges `eat_cost` 0.1 energy, even when the target is not edible.

- Eating gains catalog `energy` and loses catalog `toxicity` health.

- An eaten target cell turns into the empty material.

- Aiming at empty space or outside eats the top carried item only if it is edible.

- Pickup needs `carryable` material and one free slot.

- Pickup stores material, temp, age, and burn in the first free slot.

- A picked target cell turns into the empty material.

Place, dig, and push:

- Place writes the top carried item into an empty target cell.

- Placed matter keeps carried temp, age, and burn values.

- Place needs `allow_place` true and a free target cell.

- Dig needs hardness at most `dig_strength` 60.

- Digging turns matter into `break_into` or the empty material.

- Each valid dig adds passive dig sound 0.6 and costs `dig_energy / dig_steps`.
  Work stays in the cell until the material changes. Only the final action breaks the block.
  See [ADR 0022](../adr/0022-survival-costs.md) for the costs.

- Pushing needs `mass` at most `push_strength` 30.

- Push moves the full target payload, moisture included, one aim step onward.

- Pickup drops the moisture of the block, so a placed block is dry.

- Push needs an empty and unoccupied destination cell.

- Pushing charges `action_cost` 0.5 on success.

Successful moves add passive move sound 0.3.
Move cost charges 0.35 only on an actual cell change.
Eat, pickup, and place charge no `action_cost` on `main`.

A falling solid can land on a body (`bodies.py:resolve_burial`).
A free passable cell over the body nudges the body up onto the solid with no damage.
A blocked cell over the body applies `crush_damage` to the body.

Contact, heat, cold, starvation and drowning harm bodies after physics.
Water at the body and one cell higher consumes 1/32 of the oxygen supply per agent step.
At zero oxygen, each submerged step costs five health. Other steps restore 1/8 of the supply.
Healing runs only with zero harm and high energy.

## Audited rules

These rules changed in the audit-fix batch and now hold on `main`.

Line of sight:

- Exact segment tables per target cell come from `los.py:_build_los_tables`.

- Interior voxels, edge gates, and vertex gates decide visibility.

React draws and pass phases:

- A reaction draws once per pair in direction A.

- Mirrored catalog slots cover the reverse direction of a two-way reaction.

- Rate-limited passes take phase `(tick // rate) % 8`.

Support distance:

- Support distance is the exact shortest path through solid cells, exact for spans up to three.

- Upward steps cost zero and side steps cost one.

- Hanging one cell under support also costs one.

Charge in actions:

- Eat, completed digs, pickup, and place clear the target charge.

- Push moves the charge of the target with its payload.

Block wrap guard:

- `matter_physics/cells.py:block_valid_axes` masks gate the move and react swaps.

- The final block row and column never wrap.

Learning knockout:

- `growing/config.py:learning_off` stops eta, decay, growth, and pruning.

- It also turns off retina, prediction, hormone terms, and STDP.

- Exploratory activation noise stays live.
