---
type: Explanation
title: "Material world physics"
description: "Explains voxel cell fields, Margolus block passes, catalog compilation, and heat, fire, life, and support rules in the material world."
status: active
tags:
  - matter
  - physics
  - cells
generated:
  by: human+agent
  at: "2026-12-12T00:00:00Z"
stale_after: "2027-06-12"
---

# Material world physics

[Sim](https://github.com/SlyDucc/sim) runs the world in C++ and CUDA.
The `sim` package in this repository passes JAX arrays to the native environment.
Sim resets the world and applies physical commands. Each call writes only the current frame.
The [sensor code](../../bindings/sim/observe.h) in this repository reads that frame for the brains.

This page explains how its grid of cells produces falling sand, fire, growth, and standing structures.
Materials carry numbers, passes exchange cells, and no pass names a material.

For each field and property, read the [matter guide](../reference/matter-guide.md).

For each catalog number, read the [generated matter tables](../reference/matter-materials.md).

## What one cell holds

One cell holds ten fields (`sim/cells.py:Cells`).

| Field | Shape | Holds |
| :--- | :--- | :--- |
| `material` | full grid | One material id, `uint8` |
| `temp` | full grid | Temperature in degrees Celsius, `bfloat16` |
| `charge` | full grid | Charge from -127 to 127, `int8` |
| `burn` | full grid | Burn ticks left, `uint8` |
| `age` | full grid | Age in ticks, stops at 255 |
| `light` | full grid | Light level at the cell |
| `odor` | half grid | Odor strength at half resolution |
| `sound` | half grid | Sound strength at half resolution |
| `dig_progress` | full grid | Dig actions on an unbroken block, `uint8` |
| `moisture` | full grid | Stored water from 0 to 255, `uint8` |

Full fields have shape `(X, Y, Z)`.
The coarse fields `odor` and `sound` have shape `(X//2, Y//2, Z//2)`.
Six fields travel with matter in swaps.
The move pass carries `material`, `temp`, `charge`, `burn`, `age`, and `moisture`.
Light, odor, and sound stay at their positions.
Those three fields describe space, not matter.

Grid sizes must stay even and at least 4 (`sim/cells.py:Config`).
One cell measures 0.25 meters by default.
One tick lasts 0.05 seconds by default.

Gravity pulls toward `y = 0`.
A new world starts with an air interior and a bedrock shell.
Temperature starts at the catalog `start_temp` of each material.

Every other field starts at zero.

## How the catalog compiles

Materials live in TOML files under `sim/catalog/`.
The shipped catalog holds 24 materials.
Ten materials are solids, six are powders, three are liquids, and five are gases.
`compile_catalog` in `sim/chemistry/compile.py` turns the files into `Chemistry` arrays.
Each array indexes materials by id.

Pass code reads the arrays and names no material.

Only world construction finds materials by name.

The compiler turns rates per second into chances per tick.
`rate_to_chance` applies the formula `1 - exp(-rate * tick_s)`.
Reaction tables have shape `(N, N, 2)`.
Each ordered pair holds at most two reaction slots.
Emit tables have shape `(N, 3)`.
Each material holds at most three emit rules.

A missing product means no change.
A missing threshold means infinity.
The `empty` tag marks air in compiled data.
Emit writes and action clearing target empty-tagged cells.

Heat uses two more catalog values.
Diffusivity equals conductivity over density times heat capacity.
Default heat capacity measures 1000 joules per kilogram per kelvin.
Default `start_temp` measures 20 degrees Celsius.

## Margolus blocks and collision-free updates

Passes update cells inside 2 by 2 by 2 blocks.
This pattern has the name Margolus neighborhood in [ADR 0012](../adr/0012-material-world.md).
Eight corner registers hold one block field each.

Each register has shape `(BX, BY, BZ)`.
Strided slices build the registers from the full grid.
No index gathers read scattered cells into blocks.

One shared phase splits blocks for a tick.
`run_tick` in `sim/step.py` sets `phase = tick % 8`.
The low bit offsets blocks along `x`.
The next bit offsets blocks along `y`.
The high bit offsets blocks along `z`.

Eight phases cover every offset over eight ticks.

Each pass receives the same phase in one tick.
Rate-scaled passes receive a scaled phase instead.
A pass with rate `r` receives `(sched // r) % 8`.
Scaled phases still visit every offset over run ticks.

Each cell pairs with at most one partner per tick.
Two cells never move into one target cell.
No pass needs a collision check after an update.
Move swaps cells only.
Movement keeps each material count exact.
Only reactions, phase changes, fire, and life change materials.

Each change writes a catalog product.

Blocks stop at the grid edge.
`block_valid_axes` masks pairs across the wrap edge.
Move and react swaps stay inside the grid.
The bedrock shell covers the edge in shipped worlds.

## Pass order and rates

`DEFAULT_PASSES` in `sim/step.py` fixes one order.
The schedule tuple `DEFAULT_PASS_RATES` gives `(1, 1, 2, 2, 2, 2, 8, 2, 8)`.
Callers opt in to the schedule with `rates=DEFAULT_PASS_RATES`.
The default `rates=None` runs every pass on every tick.
A rate over 1 runs a pass only on ticks that divide by the rate.

Each run makes the change for one tick, so a pass with rate 8 acts 8 times slower than a run on every tick.
[ADR 0032](../adr/0032-pass-rates-do-not-scale-chances.md) gives the reason and tells how to tune the catalog.

`WorldConfig` in `matter/world/state.py` passes the schedule by default.

| Order | Pass | Rate | Role |
| :--- | :--- | :--- | :--- |
| 1 | `move` | 1 | Gravity and flow by swaps in blocks |
| 2 | `support` | 1 | Unsupported solids break or fall |
| 3 | `react` | 2 | Contact reactions in blocks |
| 4 | `heat` | 2 | Conduction and phase changes |
| 5 | `fire` | 2 | Heating, ignition, and burn-down |
| 6 | `charge` | 2 | Charge diffusion in conductors |
| 7 | `life` | 8 | Light, age, and emit rules |
| 8 | `fields` | 2 | Odor and sound spread and decay |
| 9 | `moisture` | 8 | Soaking, seepage, and drying in porous cells |

Support runs every tick.
A fall solid drops one cell per move tick.
Frequent support checks keep falls free of lag.
Life runs least often.
Growth and aging change slowly next to falling sand.

The move pass sorts swaps in a fixed order.
Denser cells sink first. Then liquids slide diagonally and spread sideways, and warm gas rises.
Powders slide diagonally after that, and gases mix sideways last.
Moving air thus does not hold back water.
A liquid moves sideways only toward a drop at most 8 cells away.
Without a drop in reach it rests.
[ADR 0036](../adr/0036-liquids-stop-on-level-ground.md) gives the reason.
A seeded bit mirrors inner `x` and `z` axes per block.
Mirroring deletes a fixed direction bias inside each axis.
Gas density scales with temperature.
Hot gas rises and cold gas sinks.

Payload fields permute once at the end of move.
One deferred permutation carries temp, charge, burn, and age with matter.

The react pass pairs cells along one axis per tick.
The axis comes from `phase % 3`.
All contact directions occur over ticks.
Each pair tries one direction with one random draw.
The compiler fills mirrored slots for two-way reactions.
One-way reactions fire only in the listed direction.

Both cells must pass temp, charge, and burn gates.

## Heat and fire

The heat pass conducts heat between six face neighbors.
Pair conductivity uses a harmonic mean.
A symmetric cap limits each pair share.
The cap keeps at least 25 percent of a cell heat after six neighbors.
Diffusion conserves total heat away from boundary rows.
Storage rounds each temperature up or down at random.
The mean stays exact, so a hot block in air cools although each tick moves less than one stored step.
The bottom row `y = 0` holds geothermal temperature.

The top row `y = Y - 1` holds sky temperature.
Defaults measure 30 and 20 degrees Celsius.
Phase thresholds then change materials.
High checks run before low checks.
Cells exactly at a threshold stay unchanged.

The fire pass runs in three steps.
Burning cells heat each neighbor first.
A burning cell also heats itself.
Self-heating stops at 1000 degrees.
`burn_heat` measures degrees per second.
Fire stores 400 degrees per second.

At a 0.05 second tick, one fire cell adds 20 degrees per tick.
Non-burning cells ignite by a flammability draw.
Cells at 300 degrees or more ignite without a burning neighbor.
Cells burning at tick start lose one burn tick.
A burned-out cell turns into `burn_into`.

A cell with no `burn_into` falls back to air.

## Life and growth

The life pass runs light, age, and emit rules.
Light enters at the top interior row.
Each row multiplies light from the row at higher `y`.
The multiplier reads catalog transparency.
A clear air column keeps light 1.0.

A solid layer gives 0.0 under it.

Age rises by one tick per life run.
A cell at `max_age` turns into `age_into` and stops burning.
Emit rules read a snapshot of post-age materials.
A rule needs a temperature range and a chance draw.
A rule can also need one material in 26 neighbors.
It can need light, a material below, and moisture in that material.
Writes never feed the need check in the same call.

Up, down, and any writes target empty cells only.
Self writes rewrite the source cell.
The first write to a cell wins.

Cycles close through catalog data alone.
Water turns to steam over 100 degrees.
Water turns to ice under 0 degrees.
Fire and water react into steam.
Fuels burn into ash or smoke.

A plant grows only from a seed.
The seed needs light and soil below it with 10 percent moisture or more.
Bare soil and mud cannot start plant life.

A plant on moist ground grows fruit beside it and ages into rot.
Fruit releases seeds and ages into rot.
Rot ages into air.
A seed that does not sprout also ages into air.
Burning interrupts each life stage.

## Support and structure

A solid holds through a chain to bearing ground.
Powder cells and shell solids count as ground.
Ground cells sit at support distance zero.
Upward steps cost zero.
Side steps, down steps, and hanging steps cost one.
Cost-one steps pass through solids only.

Relaxation stays exact for spans up to three.
A solid beyond its `span` follows `unsupported`.
A `break` solid turns into `break_into`.
A `fall` solid drops one cell intact.
Stacked fall cells in one column drop together.
A fall displaces lighter gas or liquid under it.

A landed block stays supported from the next tick.

Examples fix the idea.
Unsupported brick breaks into clay.
Unsupported glass breaks into sand.
Unsupported wood breaks into ash.
Rock falls intact and sinks through water.
Ice falls through air and floats on water.

## Why physics stays in pure JAX

Each pass stays a pure function on fixed shapes.
No Python control flow reads a traced tick value.
One tick compiles under `jax.jit` for any grid size.
Block updates use corner registers and static slices.
Move holds no traced rolls and no scatter writes.

Static tick counts run as a scan with `unroll=1`.

Traced tick counts run as a `fori_loop`.
Compile size stays flat in the tick count.
`jax.vmap` batches worlds or genomes over one graph.
One seed gives one world bit for bit.
Evolution needs batched rollouts on one graph.

Pure JAX passes give evolution that batching for free.

A fused kernel can replace a pass later.
The pass interface and catalog format stay unchanged.

## Related decisions

- [ADR 0012: material world](../adr/0012-material-world.md)
- [Matter guide](../reference/matter-guide.md)
