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
    resource: concepts/adr/0012-matter-world.md
stale_after: "2027-06-11"
---

# Matter guide: cells, passes, properties, cycles, and agents

This guide describes the material world code on `main` at commit `a6e1645`.
The [generated matter tables](matter-materials.md) list every catalog number.
This guide explains only what each field and property does, and where.
Code references use the form `file:function`.

## What a cell holds

One grid cell holds eight fields (`cells.py:Cells`):

- `material` holds one material id per cell.

- `temp` holds temperature in degrees Celsius.

- `charge` holds electric charge as an integer from -127 to 127.

- `burn` holds the burn ticks that remain for the cell.

- `age` holds age in ticks and stops at 255.

- `light` holds the light level at the cell position.

- `odor` holds odor strength on a half-resolution grid.

- `sound` holds sound strength on the same coarse grid.

The first five fields travel with matter in the move pass. Light, odor, and sound fields belong to positions. The move pass leaves those three fields at their cells. Default cell size measures 0.25 meters and default tick length 0.05 seconds.

Gravity pulls toward `y = 0` (`cells.py:Config`). A new world starts with an air interior and a bedrock shell.

Temperature starts at the catalog `start_temp` of each material. Every other field starts at zero (`cells.py:initial_cells`).

The catalog holds 24 materials in four states. Gases: `air`, `fire`, `smoke`, `steam`, and `vapor`. Liquids: `water`, `oil`, and `mud`. Powders: `ash`, `sand`, `soil`, `clay`, `seed`, and `rot`. Solids: `bedrock`, `rock`, `brick`, `glass`, `plant`, `fruit`, `wood`, `metal`, `chargedmetal`, and `ice`. Pass code reads catalog tables and names no material.

Only world construction looks materials up by name.

## How one tick runs

`step.py:run_tick` runs the passes in `DEFAULT_PASSES` order. The schedule tuple `DEFAULT_PASS_RATES` gives `(1, 1, 2, 2, 2, 2, 8, 2)`. Callers opt in to that schedule. The default `rates=None` runs every pass on every tick. A rate over 1 runs a pass only on ticks that divide by the rate. One shared block phase `tick % 8` reaches every pass in a tick.

Each pass reads the phase and splits the same block grid differently.

The world step wraps physics ticks with agent steps (`world.py`).
Bodies sense first and act next.
Physics ticks then run on the acted cells.
Burial resolution and body effects run after physics.
No health pass exists in `DEFAULT_PASSES`.
Body harm lives in `bodies.py:apply_body_effects` instead.

Passes in step order:

1. Move, rate 1 (`passes/move.py:move_pass`).
   Cells swap inside 2 by 2 by 2 blocks under gravity and flow rules.
   Denser movable cells drop, powders and liquids slide diagonally down.
   Liquids and gases also swap sideways by spread chance.

2. Support, rate 1 (`passes/support.py:support_pass`).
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

3. React, rate 2 (`passes/react.py:react_pass`).
   Paired neighbor cells test catalog contact reactions.
   Temperature, charge, and burn gates limit each reaction slot.
   A changed cell resets age and burn to zero.

4. Heat, rate 2 (`passes/heat.py:heat_pass`).
   Heat conducts between face neighbors by thermal diffusivity.
   The bottom row holds `geo_temp` and the top row holds `sky_temp`.
   Phase thresholds then change materials at high and low temperatures.

5. Fire, rate 2 (`passes/fire.py:fire_pass`).
   Burning cells heat neighbors and heat themselves.
   Hot or flame-side cells ignite by a flammability draw.
   Burned-out cells turn into `burn_into` or fall back to air.

6. Charge, rate 2 (`passes/charge.py:charge_pass`).
   Charge diffuses only between conducting materials.
   Nonzero stored charge triggers `charged_into` and clears charge.

7. Life, rate 8 (`passes/life.py:life_pass`).
   Light recomputes from the top through each row transparency.
   Age rises by one tick and `age_into` fires at `max_age`.
   Emit rules write products into empty neighbor cells or self.

8. Fields, rate 2 (`passes/fields.py:fields_pass`).
   Odor and sound decay and diffuse on the coarse grid.
   Material odor rates add fresh odor after diffusion.
   Sound gets no physics source in this pass.

## What each catalog property does

Catalog records define `name`, `color`, `state`, and `density` at minimum.
The compiler turns rates per second into per-tick chances.
`chemistry.py:rate_to_chance` applies the formula `1 - exp(-rate * tick_s)`.
Missing `*_into` fields mean no change and missing thresholds mean infinity.
Default `heat_capacity` measures 1000 joules per kilogram per kelvin.
Default `start_temp` measures 20 degrees Celsius.

Movement properties:

- `state` chooses the move rules for a cell (`passes/move.py:move_pass`).

- `density` sets swap order, with gas density scaled by temperature.

- `viscosity` sets liquid sideways spread through `chemistry.py:spread_chance`.

- `mass` limits pushes in `actions.py:_apply_interact`.

- `hardness` limits eating and digging in `actions.py:_apply_interact`.

No physics pass reads `mass` or `hardness` on `main` today.
Bodies pass through liquid and gas cells only (`bodies.py:is_passable`).
The `empty` tag marks air in `chemistry.py:compile_catalog`.
Emit writes and action clearing target empty-tagged materials.

Support properties:

- `span` sets the support distance a solid tolerates (`passes/support.py:support_pass`).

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

- Contact reactions live in `chemistry.py` tables with two slots per pair.

- `passes/react.py:react_pass` checks temp, charge, and burn gates per slot.

- `rate_per_s` becomes a per-tick chance in the compiler.

- Two-way reactions also fill the mirrored pair slot.

- `one_way` reactions fill only the listed ordered pair.

Heat properties:

- `conductivity` and `heat_capacity` feed `chemistry.py:_diffusivity`.

- Diffusivity equals conductivity over density times heat capacity.

- `passes/heat.py:heat_pass` moves heat by diffusivity each tick.

- `temp_high` and `high_into` change a cell over the threshold.

- `temp_low` and `low_into` change a cell under the threshold.

- Thresholds act strictly, so cells at a threshold stay unchanged.

- A phase change resets age and burn to zero.

Fire properties:

- `flammability` gives the per-tick ignite chance (`passes/fire.py:fire_pass`).

- `burn_ticks` sets burn duration after ignition.

- `burn_into` names the burned-out product.

- `burn_heat` gives degrees per second to each burning neighbor.

- Cells at 300 degrees or more can ignite without a burning neighbor.

- A burned-out cell with no `burn_into` falls back to air.

Charge properties:

- `conducts` lets charge diffuse into and out of a material.

- `charged_into` fires at any nonzero stored charge (`passes/charge.py:charge_pass`).

- `metal` conducts and turns into `chargedmetal` once charged.

- `chargedmetal` also conducts and holds no onward transform.

- `water` conducts charge and keeps no `charged_into` product.

Life and field properties:

- `max_age` and `age_into` drive aging (`passes/life.py:_age`).

- `transparency` multiplies light down each column (`passes/life.py:_light`).

- Emit rules name `product`, `direction`, `need`, and temperature range.

- Direction `up`, `down`, or `any` writes only into empty cells.

- Direction `self` rewrites the source cell itself.

- `odor` adds odor at the material rate (`passes/fields.py:fields_pass`).

Body properties:

- `energy` pays out on eating and `toxicity` costs health (`actions.py:_apply_interact`).

- `damage` caps contact harm at body and face neighbors (`bodies.py:apply_body_effects`).

- `carryable` gates pickup of a cell payload.

- `color`, `state`, and density feed the first sense channels.

## Material cycles

Water cycles through `heat_pass` phase changes and one reaction. `water` turns to `steam` over 100 degrees and to `ice` under 0 degrees. `ice` melts to `water` over 0 degrees. `steam` condenses to `water` under 100 degrees. `vapor` condenses to `water` under 23 degrees. A `water` and `air` reaction creates `vapor` at 25 degrees and over.

A `fire` and `water` reaction turns both cells into `steam`. Exact thresholds act strictly at the boundary values.

Fire cycles burn fuels into `ash` and `smoke`. `plant`, `fruit`, `seed`, and `wood` burn into `ash`. `oil` and `fire` burn into `smoke`. `ash` and `water` react into `mud` plus `water`. `clay` fires into `brick` at 500 degrees and over. `sand` fires into `glass` at 700 degrees and over.

Unsupported `brick` breaks back to `clay`. Unsupported `glass` breaks back to `sand`. Unsupported `wood` breaks back to `ash`. Unsupported fall solids such as `rock` and `ice` drop intact instead.

Life cycles run through emit rules and aging. `soil` emits `seed` upward near `water` between 10 and 35 degrees. `seed` emits `plant` into self near `water` between 5 and 40 degrees. `mud` emits `plant` upward between 10 and 35 degrees. `plant` emits `seed` to a random face neighbor in that range. `plant` ages into `fruit`, `fruit` ages into `rot`, and `rot` ages into `soil`.

Agents eat `seed`, `plant`, and `fruit` for catalog energy. Burning interrupts the life cycle at any stage.

## How agents sense the world

`senses.py:sense_all` returns three arrays per body. Spatial features measure `(54, 10)` values. Scalars measure 16 values and aim features measure 10 values. Dead bodies read zero in every output array. One 9 by 9 by 9 patch surrounds each body for sensing. The patch center shifts two cells forward from the body cell.

Rotation turns world axes into forward, up, and right axes. The body cell sits at patch index `(2, 4, 4)` after rotation.

Near cells fill 27 rows at full patch detail. Far rows pool each 3 by 3 by 3 block into one row. Far pooling averages visible cells only. Ten channels describe each cell in order. Channels 1 to 3 hold catalog color scaled to 0 to 1. Channel 4 holds state scaled by one third.

Channel 5 holds log density scaled by 0.1. Channel 6 holds tanh-scaled temperature and channel 7 holds light. Channel 8 holds tanh odor and channel 9 holds tanh sound. Channel 10 marks live bodies except the sensing body itself.

Limited vision masks most channels (`senses.py:_sense_one`). A forward field-of-view mask hides cells behind the eye plane. Line of sight steps from the eye cell to each target cell. A cell counts as see-through only at transparency over 0.25.

The eye cell always counts as clear. Color, state, density, and light obey the visibility mask.

Temperature and presence also show at touch cells. Touch cells see the six face neighbors of the eye cell. Odor and sound channels stay unmasked at every patch cell. Out-of-grid patch cells read as zero values.

The scalar vector summarizes the body itself (`senses.py:_scalar_vector`). It holds energy and health fractions of their maxima. Body temperature, grounded flag, and facing one-hot follow. Inventory fill fraction and one bias value close the vector. Six values describe the top filled inventory slot. Carried values read zero for an empty slot.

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

- Signal sound adds logit times `signal_amp` 2.0 at the body.

- Signal cost charges `signal_cost` 0.1 times absolute logit.

Interact actions target the cell one aim step from the body.
The target must sit strictly inside the outer shell.
Inventory holds `inventory_size` slots (`bodies.py:BodyConfig`).
Default configs hold one slot and stage configs hold more.

Eat and pickup:

- Eat reads a nonempty target with hardness at most 15.

- Eating gains catalog `energy` and loses catalog `toxicity` health.

- An eaten target cell turns into the empty material.

- Aiming at empty space or outside eats the top carried item.

- Pickup needs `carryable` material and one free slot.

- Pickup stores material, temp, age, and burn in the first free slot.

- A picked target cell turns into the empty material.

Place, dig, and push:

- Place writes the top carried item into an empty target cell.

- Placed matter keeps carried temp, age, and burn values.

- Place needs `allow_place` true and a free target cell.

- Dig needs hardness at most `dig_strength` 60.

- Digging turns matter into `break_into` or the empty material.

- Digging adds passive dig sound 0.6 and charges 0.5.

- Pushing needs `mass` at most `push_strength` 30.

- Push moves the full target payload one aim step onward.

- Push needs an empty and unoccupied destination cell.

- Pushing charges `action_cost` 0.5 on success.

Successful moves add passive move sound 0.3.
Move cost charges 0.35 only on an actual cell change.
Eat, pickup, and place charge no `action_cost` on `main`.

A falling solid can land on a body (`bodies.py:resolve_burial`).
A free passable cell over the body nudges the body up onto the solid with no damage.
A blocked cell over the body applies `crush_damage` to the body.
Contact, heat, cold, and starvation harm bodies after physics.
Healing runs only with zero harm and high energy.

## Planned audit fixes

This guide describes `main` at commit `a6e1645` throughout.
The audit-fix batch changes six behaviors.
The current code and the planned change differ as follows.

Line of sight tables:

- Now one rounded intermediate cell blocks each sight line.

- The table holds `(729, 5)` entries from `_build_los_idx`.

- The audit-fix batch builds exact segment tables per target cell.

- Interior, edge, and vertex gates then decide visibility.

React draws and pass phases:

- Now direction A and direction B each draw random numbers.

- Direction B fires only through mirrored slots.

- Every pass shares phase `tick % 8` on `main`.

- The audit-fix batch draws once per reacting pair.

- Mirrored catalog slots cover the reverse direction.

- Rate-limited passes take phase `(sched // rate) % 8`.

Support distance:

- Now two relaxation rounds cover spans up to three.

- Sideways steps relax through solids only.

- The audit-fix batch relaxes exact cost-1 steps in three rounds.

- Upward steps cost zero and side steps cost one.

- Hanging one cell under support also costs one.

Charge in actions:

- Now eat, dig, pickup, and place leave target charge in place.

- Now push copies charge onward and leaves source charge.

- The audit-fix batch clears target charge for those actions.

- The audit-fix batch moves charge with a pushed payload.

Block wrap guard:

- Now block rolls pair cells across the far grid edge.

- Move and react swaps can wrap at the last block row.

- The audit-fix batch gates swaps by `block_valid_axes` masks.

- The final block row and column then never wrap.

Learning knockout:

- Now `learning_off` stops eta, decay, growth, and pruning.

- Retina and prediction paths also turn off on `main`.

- The audit-fix batch adds hormone terms and STDP to the knockout.

- Exploratory activation noise stays live under the audit-fix batch.
