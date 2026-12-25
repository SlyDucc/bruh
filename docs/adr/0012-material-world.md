---
type: ADR
title: "0012: a material world with physics and chemistry"
description: "Replaces hand-coded arena features with a 3D material world with gravity, where materials, movement rules, contact reactions, and heat give rise to interactions that agents can discover and cooperate on."
status: accepted
tags:
  - architecture
  - environment
  - open-endedness
  - world
generated:
  by: human+agent
  at: "2026-12-10T17:30:00Z"
sources:
  - id: sandboxels-properties
    title: "Sandboxels modding: element properties"
    resource: https://sandboxels.wiki.gg/wiki/Modding/Element_properties/List
  - id: sandboxels-behaviors
    title: "Sandboxels modding: basic behaviors"
    resource: https://sandboxels.wiki.gg/wiki/Modding/Basic_behaviors
  - id: sandboxels-reactions
    title: "Sandboxels modding: reactions"
    resource: https://sandboxels.wiki.gg/wiki/Modding/Reactions
  - id: sandboxels-repo
    title: "Sandboxels source repository"
    resource: https://github.com/R74nCom/sandboxels
  - id: falling-turnip-futhark
    title: "A port of Falling Turnip to Futhark (block cellular automaton for falling sand)"
    resource: https://futhark-lang.org/blog/2016-12-04-diving-beet.html
  - id: noita-gdc
    title: "Exploring the tech and design of Noita (GDC 2019)"
    resource: https://gdcvault.com/play/1025695/Exploring-the-Tech-and-Design
  - id: noita-chunks
    title: "Noita: a game based on falling sand simulation (chunks and dirty rectangles)"
    resource: https://80.lv/articles/noita-a-game-based-on-falling-sand-simulation/
  - id: cax
    title: "CAX: Cellular Automata Accelerated in JAX"
    resource: https://arxiv.org/abs/2410.02651
  - id: craftax
    title: "Craftax: A Lightning-Fast Benchmark for Open-Ended Reinforcement Learning"
    resource: https://arxiv.org/abs/2402.16801
  - id: pallas
    title: "JAX Pallas design"
    resource: https://docs.jax.dev/en/latest/pallas/design.html
stale_after: "2027-06-10"
---

# ADR 0012: a material world with physics and chemistry

- **Status:** Accepted. Amended by [ADR 0032](0032-pass-rates-do-not-scale-chances.md) and [ADR 0036](0036-liquids-stop-on-level-ground.md)
- **Date:** 2026-12-10
- **Changes:** Extends [ADR 0011](0011-intelligence-roadmap.md) (step 3, environment richness, and step 4, open-endedness). The current arenas stay until the new world passes the gates in this ADR.

## Context

[ADR 0011](0011-intelligence-roadmap.md) shows that a 140-line stateless heuristic (`ForagerBrain`) sets the upper bound on almost every arena.
Each arena feature (water, cue poison, carry, predator bots) is a separate hand-coded rule in `world/setup.py`.
The features do not act on each other, so an agent can learn each rule but has nothing more to discover.
The arenas also depend on monkey patches of `vendor/jaxlife` and on mutable config dictionaries.

The project rules, set on 2026-12-10, are these:

1. Design the environment complexity first, before more agent training.
2. Make the world complete enough that agents discover niche interactions on their own. Use the Sandboxels model as the reference.
3. Use a 3D world with gravity. The project first considered a side view 3 cells deep, then chose full 3D for social tasks that need cooperation.
4. Keep the code modular, with good code style and architecture.

### How Sandboxels gets complex behavior from data

Sandboxels has more than 500 elements and thousands of reactions, but almost no element has its own code.
The complexity comes from 3 layers of data and some shared fields:

- **Properties for each element:** state (solid, liquid, or gas), density, viscosity, flammability, burn time and burn product, hardness and break product, conductivity, and default temperature.
- **Phase thresholds:** a high and a low temperature, each with a product element. Ice changes to water, and water changes to steam.
- **A movement rule for each element:** a 3 by 3 grid that tells the pixel which neighbor cells to move into. Movable pixels exchange places by density, so materials sink, float, and settle.
- **Contact reactions for each pair:** when element A touches element B, each changes to a product or disappears. A reaction has a chance for each tick and an optional temperature range.
- **Shared fields for each pixel:** temperature, electric charge, and a burning flag.

Interactions chain through these shared fields.
Fire heats nearby cells, heat melts ice, the water puts out the fire, and the steam goes up and condenses.
No rule says "use ice to stop a fire"; the result comes from the data.
This ADR takes the same model and makes it a pure JAX simulation.

## Decision

### 1. World shape

- The grid has shape `(X, Y, Z)`: `X` cells wide, `Y` cells tall, and `Z` cells deep. `X` and `Z` give the ground plane. Gravity acts along `Y`, toward row 0.
- Sizes: `32 x 16 x 32` (16,384 cells) is the default for evolution. `48 x 24 x 48` (55,296 cells) is for open-world runs and the viewer. Gate 5 sets the final sizes.
- Each cell holds exactly 1 material. Air is a material. A pile, a pond, or a layer of soil is a set of cells.
- A cell touches its 26 neighbors. A cell at an edge has fewer neighbors.
- All 3 axes have the same physics, except that gravity acts along `Y`. No axis and no layer has a special role.
- The world runs `k` physics ticks for each agent step. Default: `k = 4`.
- **Boundaries:** the 4 side faces are solid walls. The top face is sky: it has a fixed ambient temperature and gives light. A day and night cycle and a season cycle change the sky temperature and the light. The bottom face is bedrock with a geothermal heat source. Without heat in at the bottom and heat out at the top, heat goes to one equal temperature and the water cycle stops.
- **Terrain:** world generation makes hills, caves, overhangs, ponds, and trees from the seed. The ground plane gives agents room to meet, to surround prey, and to share work. The height gives deep water, piles, caves, and structures.

### 2. Materials are data, not code

- Each material is 1 record in a catalog file under `matter/catalog/`, grouped by theme (`land.toml`, `liquids.toml`, `life.toml`, `fire.toml`).
- A loader checks each record against a schema and compiles the catalog into a `Chemistry` object: a set of JAX arrays indexed by material id.
- Physics code reads only these property arrays. Physics code never names a material. Code such as `if material == WATER` is not permitted outside tests.
- To add a material or a reaction, you edit a catalog file. You do not edit physics code.
- **Physical units:** the catalog gives each rate and length in physical units (per second, per meter). The compiler changes them to ticks and cells for the configured cell size. For now, the world uses 1 cell size. A later ADR can make cells smaller without a change to the catalog.

Each material record has these fields:

| Group | Fields |
| :--- | :--- |
| Identity | `name`, `color` (RGB), `tags` |
| Matter | `state` (`solid`, `powder`, `liquid`, `gas`), `density`, `mass`, `viscosity`, `hardness`, `span` (how far a solid can reach without support), `break_into` |
| Heat | `start_temp`, `conductivity`, `temp_high`, `high_into`, `temp_low`, `low_into` |
| Fire | `flammability`, `burn_ticks`, `burn_into`, `burn_heat` |
| Charge | `conducts`, `charged_into` |
| Life | `emit` (a list of rules: product, direction, chance, needed neighbor, temperature range), `max_age`, `age_into` |
| Smell | `odor` (the amount of scent that the material gives to the odor field) |
| Body effects | `energy` (food value), `toxicity`, `damage` (contact harm), `carryable` |

Contact reactions are a separate list in each catalog file.
Each reaction names 2 materials, the 2 products, a chance for each tick, and optional limits: a temperature range, `charged`, `burning`, and `one_way`.
The loader compiles the reactions into an `(N, N, K_react)` table, where `N` is the number of materials.

- **Static caps:** each material has at most `E_max = 3` `emit` rules. Each ordered pair has at most `K_react = 2` reactions, for example 1 normal reaction and 1 burning or charged reaction. The first reaction whose limits match is the one that occurs.
- The loader stops with an error when a catalog goes over a cap. It never overwrites a reaction without a message.

The first catalog has 30 to 50 materials in 5 groups:

- **Ground:** rock, soil, sand, clay, and mud.
- **Water:** water, ice, steam, and salt water.
- **Life:** seed, grass, plant, wood, leaf, fruit, root, fungus, and rot.
- **Fire:** fire, smoke, ash, ember, lava, and stone.
- **Other:** salt, oil, metal, and charged metal.

The materials and reactions must stay physically consistent, so that one lesson about a material carries over to other materials with the same properties.

### 3. The physics step is a list of passes

A pass is a pure function with 1 signature:

```python
Pass = Callable[[Cells, Chemistry, jax.Array, int], Cells]  # (cells, chemistry, key, phase) -> cells
```

The phase is the one shared block phase for the tick (`tick % 8`). The step passes it as a traced int32 scalar, so no Python control flow depends on the tick and the step compiles under `jax.jit`.

`matter/step.py` runs the passes in a fixed order from the config.
A later ADR can replace a pass with a solver of higher fidelity. The pass interface, the agents, and the catalog format do not change for this.
Each pass is in its own module under `matter/passes/`, and you can turn off any pass for a test or an ablation.

| Order | Module | What the pass does |
| :--- | :--- | :--- |
| 1 | `move.py` | Gravity and flow. Powders fall and slide, liquids fall and spread, gases go up. Cells exchange places only with a lighter cell. Sideways means along `X` and along `Z`, with the same rules. Liquids move sideways by a chance from `viscosity`, so a liquid becomes flat and does not stay in a pile. |
| 2 | `support.py` | Structure. A solid cell holds only when a chain of solid cells connects it to the ground within its `span`. An unsupported cell changes to its `break_into` product, and then it falls. |
| 3 | `react.py` | Contact reactions from the `(N, N, K_react)` table. |
| 4 | `heat.py` | Heat moves between cells by conductivity. Phase changes at `temp_high` and `temp_low`. |
| 5 | `fire.py` | Burning cells heat neighbors, start fires in flammable neighbors by chance, and change to `burn_into` after `burn_ticks`. |
| 6 | `charge.py` | Charge moves through cells that conduct. |
| 7 | `life.py` | `emit` rules (growth, seeds, spread), age, and light from the top of each column. |
| 8 | `fields.py` | The odor and sound fields spread to neighbor cells and decay. Materials add odor. Bodies add sound when they move, hit, or use the `signal` action. |

Rules for every pass:

- **No collisions:** a pass pairs each cell with at most 1 partner in a tick. The pairs come from `2 x 2 x 2` blocks (a 3D Margolus pattern), with an offset that changes each tick through 8 phases. Thus 2 cells never move into the same cell.
- **Conservation:** movement only exchanges cells, so movement cannot make or delete matter. Only reactions, phase changes, fire, and life change a material, and only to the products in the catalog.
- **Seeded randomness:** each pass gets its own key, split from the step key. The same key gives the same world, bit for bit.
- **Static shapes:** the step compiles with a fixed grid size and a fixed `N`. No Python control flow depends on traced values.

### 4. Performance design

The research for this ADR gives these methods. Each method has a test that compares it with a plain reference version.

1. **Block updates without gathers.** The `2 x 2 x 2` blocks come from a reshape of the grid, not from index gathers. A block rule reads and writes only its own 8 cells, so all blocks update at the same time. Falling Turnip uses this method for falling sand in 2D, and its Futhark port shows that it is fully parallel. The move pass holds 8 corner arrays. Each corner array has shape `(BX, BY, BZ)`. Strided slicing with `0::2` and `1::2` builds the corners. Neighbor reads use static shifts by 1. No traced roll shifts a value. Swaps use plain `jnp.where`. No 6D scatter writes a value. One deferred `uint8` corner permutation runs at the end. It applies once to `temp`, `charge`, `burn`, and `age`.
2. **Random mirror for each block.** A seeded bit for each block mirrors the rule along `X` and `Z`, so that piles and flows have no direction bias.
3. **Gaps in falling matter.** Block rules move matter 1 cell for each tick, so a falling column can open gaps. `move` runs more often than the other passes (point 4). Gate 5 checks that this is enough.
4. **Different rates for each pass.** `move` runs on each tick. `react`, `heat`, `fire`, and `fields` run on every second tick. `life` and `support` run on every eighth tick, and their chances scale up to match. The rates are config values.
5. **Small data types.** Memory bandwidth, not arithmetic, limits the speed of the simulation. `material` is `uint8` (`N <= 256`). `burn` and `age` are `uint8` counters. `temp`, `odor`, and `sound` are `bfloat16`. `charge` is `int8`.
6. **Coarse fields.** `odor` and `sound` use a grid at half resolution on each axis, which has 8 times fewer cells. Diffusion uses shifted slices and sums, not a general convolution.
7. **Batches of worlds.** `vmap` runs many worlds on 1 GPU, and `lax.scan` runs the ticks in 1 compiled call. With this method, Craftax runs 169 to 257 times faster than its Python original. CAX reports up to 2,000 times for cellular automata. The compiled call takes the state buffers as donated arguments, so XLA does not copy them. The scan uses `unroll=1`. It never uses `unroll=True`, because a full unroll makes the compile time grow with the tick count. Static chemistry facts stay precomputed in `chemistry.py`. The `mirror_ok` table is one such fact. A pass reads the table. It does not recompute the fact in the compiled body.
8. **Sleeping chunks, only if a profile shows a need.** Noita divides its world into `64 x 64` chunks and updates only the changed area of each chunk. Under `vmap`, a JAX branch computes both sides, so a skip does not save time. The JAX form is a fixed number of active chunks: rank chunks by recent change, update the top `K` chunks, and leave the others. Add this only when a profile shows that most chunks do not change.
9. **Fused kernels, only if a profile shows a need.** A Pallas kernel can keep a tile in fast on-chip memory and run several passes on it. The pure JAX version stays as the reference, and a test checks that the kernel output is equal, bit for bit.
10. **Agent vision without a full copy.** Each agent reads its patch with 1 `dynamic_slice`. The patch pools far cells into larger cells (section 6), so the patch stays small.
11. **A speed script.** `experiments/` gets a script that measures cell updates each second and agent steps each second for each size. Each slice that changes a pass runs it and records the result in the pull request.

### 5. State

- `Cells` is a `flax.struct.dataclass` with 1 array for each field: `material` (`uint8`), `temp` (`bfloat16`), `charge` (`int8`), `burn` (`uint8`, ticks left), `age` (`uint8`), and `light` (`bfloat16`). The coarse fields `odor` and `sound` (`bfloat16`) have half the resolution on each axis.
- `Bodies` holds the agents, with a fixed maximum count: position, facing, energy, health, an inventory of `C` cells (default `C = 1`, larger for building), and an alive mask.
- `WorldState` holds `Cells`, `Bodies`, the tick count, and the key.
- The config is a frozen dataclass. No module keeps mutable state, and no module patches another module.

### 6. Agents interact through general actions and senses

- An agent body fills 1 cell. Gravity acts on bodies too. A body without support falls.
- **Actions:** turn, move on the ground plane, jump, and climb. An agent can also act on 1 target cell: dig, pick up, place, eat, or push.
- **Body effects come only from material properties:** eating gives `energy` and costs `toxicity`. Contact with a cell costs `damage`, and a hot or cold cell costs health. Nothing in the code has the label "food" or "poison".
- **Damage and learning:** health loss goes into the learning signal `M(t)` in the same way as energy change.
- **Senses:** a local 3D patch around the body, in the direction that the body faces. Each cell gives property channels (color, density, temperature, state, light, odor, sound, and body presence), not material ids. An agent can then use what it learned on a material that it did not see before.
- **Compact input:** a raw 3D patch with all channels gives thousands of inputs. A large input stopped plastic cue learning in [ADR 0003](0003-growing-hebbian-agents-and-environment.md). Thus:
  - The patch shows cells near the body in full detail. The patch pools farther cells into larger cells, so detail falls with distance.
  - A shared encoder with the same weights for each cell (a general form of `GROW_RETINA`) reads the patch. The encoder does not hand-wire a pathway; evolution sets its weights.
- **Limited vision (occlusion and field of view):** agents do not see behind themselves or through opaque matter.
  - **Field of view:** visual channels (`color`, `state`, `density`, and `light`) are visible only in the forward half-space including the body row (`forward >= 0` in the facing frame). Cells behind the body read zero in visual channels.
  - **Line-of-sight occlusion:** a forward cell is visible only when every intermediate cell on its straight line from the body cell is see-through. Each intermediate cell needs catalog `transparency > 0.25`. Transparent matter (`air`, `glass`, `water`, `vapor`, `steam`, `ice`, `fire`, `smoke`) lets sight pass; opaque matter (`rock`, `brick`, `wood`, `soil`, `clay`, `plant`, `fruit`) blocks sight behind it. The line-of-sight indices form a fixed static table over the `9 x 9 x 9` patch. Each step runs one table gather. No ray marching runs.
  - **Non-visual senses stay unmasked:** `odor` and `sound` stay active across the full patch. `temperature` and body `presence` stay active at the body cell and its 6 face neighbors, as well as at visible forward cells. The aim cell directly ahead is always visible.
  - **Far pooling and input size:** far `3 x 3 x 3` blocks take the mean over visible cells only (zero when none are visible). Hidden cells read zero in visual channels, keeping the `(54, 10)` spatial and `16`-scalar input shapes unchanged so saved genomes still load.
  - **Light scaling deferred:** visual channels stay unscaled by `light` for now. `initial_cells` starts `light` at zero on step 0. The current column-shadow light pass also gives zero light under overhangs and roofs. Light-gated sight waits for horizontal light scatter.
- **Body senses:** `energy`, `health`, body temperature, `grounded`, facing, and the properties of the carried cells.
- **Actions** are continuous logits: `turn`, `move_forward`, `move_side`, `jump_climb`, `aim_pitch`, `aim_yaw`, `interact`, and `signal`.
- **Brain interface:** `brains/` changes. Today `brains/growing.py` imports `logits_to_actions` from JaxLife and reads `obs.grid` and `obs.self` directly. A new world-agnostic `Obs` and `Action` adapter in `brains/io.py` replaces these. The current world and the new world each give an adapter, so both worlds can use the same brains.
- The new world does not use `vendor/jaxlife`.

### 7. Building

Agents must eventually build structures. Building uses the same physics as the rest of the world, with no special rules for structures:

- **To build is to place cells.** The `place` action puts a carried cell at the aim target. A placed cell then follows its physics: sand falls, a wall of stone stays, and a long wooden beam without support breaks.
- **Materials come from the world.** Agents dig, carry, and change materials through reactions. For example, clay and fire give brick, sand and heat give glass, and a cut tree gives wood. The catalog must contain these chains.
- **Structures do work only through physics.** A dam holds water, and a roof stops rain and keeps heat in. A wall blocks other bodies, and a channel takes water to a field. No code knows what a "house" or a "dam" is.
- **Structures last longer than their builders.** A run option keeps the world between lives and generations, so later agents can use, change, or take down what earlier agents built.
- **Room to grow:** the inventory size `C` and the action set can increase later without a change to the physics or the brain interface.

### 8. Cooperation

Cooperation comes from physics, not from rules for teams:

- **Heavy matter.** A push moves a cell only when the sum of the push forces on it is at least its `mass`. A boulder, a log, or a large carcass needs 2 or more agents. This is 1 general rule for all bodies and all cells.
- **Animals.** The catalog can define animals: bodies with fixed scripted behavior (wander, graze, flee). A large animal runs from 1 agent, but a group can surround it on open ground. Animals are world content, not agent brains.
- **Shared work.** A dam or a roof before the rain is too much work for 1 agent in the time.
- **Roles.** One agent digs while another carries. One agent stays on watch, and uses the odor and sound fields to warn others.

### 9. Code layout and dependency order

The new package is `src/evolutionary_neural_networks/matter/`.
Each layer imports only the layers that come before it in this table:

| Layer | Modules | Imports |
| :--- | :--- | :--- |
| 1 | `catalog/*.toml`, `schema.py`, `chemistry.py` (loader and compiler) | No project modules |
| 2 | `cells.py` (state, grid patterns, neighbor helpers) | Layer 1 |
| 3 | `passes/*.py` | Layers 1 and 2 |
| 4 | `step.py` (pass order, physics tick) | Layers 1 to 3 |
| 5 | `bodies.py`, `actions.py`, `senses.py` | Layers 1 to 4 |
| 6 | `world.py` (agent step, population, brain calls through `brains/io.py`) | Layers 1 to 5, and `brains/` |
| 7 | `render.py`, `health.py` (checks without agents), `scripted.py` (reference agents) | Layers 1 to 6 |

- A test parses the imports of each module with `ast` and fails when a module imports a later layer. This test adds no dependency.
- Passes do not import other passes. Shared helpers go in `cells.py`.

### 10. Code style rules for this package

These rules add to [ADR 0002](0002-source-layout-and-code-style.md) and [ADR 0009](0009-group-code-by-use.md):

- Pure functions for all simulation code. A function returns new state and changes no input.
- Type hints on every public function, and a docstring on every module and public function.
- Keep a module under 400 lines and a function under 60 lines. Split a module when it gets larger.
- Names: a material property has the same name in the catalog, the schema, and the `Chemistry` arrays.
- Each pass has unit tests on small grids (for example `4 x 4 x 4`), with a fixed key. Tests check the exact output.
- The package has these shared tests:
  - Each material count stays the same under `move`.
  - The same key gives the same world, bit for bit.
  - The import-layer test.
  - A schema test for every catalog file.
- `ruff format --check . && ruff check .` and `pytest` (with `JAX_PLATFORMS=cpu`) pass before each merge.

### 11. Gates before any agent training

The world must pass these checks without agents, on 32 seeds of 10,000 ticks each:

1. **Conservation:** `move` keeps each material count exact. Reactions change counts only by catalog products.
2. **Activity:** the fraction of cells that change in each 100 ticks stays inside a band that the sweep sets. The world must not freeze, and it must not become noise.
3. **Recovery:** after the test deletes all edible material, edible material grows back to at least 50% of its start amount.
4. **Cycles:** water, fire, and plant life each complete at least 1 cycle (for example rain, growth, fire, ash, and new growth).
5. **Speed:** an absolute bar from the GPU budget. At `32 x 16 x 32` and `k = 4`, 600 generations of a population of 256, with 4 seeds and 400 steps each, take at most 20 minutes on 1 RTX 5080. Measure this on the local GPU after slice 2 and again after slice 4, then confirm it once on a rented box. A CPU compile bar also holds. On an `8x8x8` grid, `jit(run_ticks)` compiles in under 10 seconds on CPU. This holds for the `fori_loop` path with a traced tick count. It also holds for the `scan(unroll=1)` path with a static tick count. The compile time does not grow with the tick count. The full `matter` test suite runs in under 30 seconds on CPU.

Then the world must pass these checks with scripted agents from `matter/scripted.py`:

1. **Reachable:** this gate has 2 parts, so that deep interactions stay rare and are not noise:
   1. A random-action agent starts at least 80% of the 1-step reactions within 32 lives.
   2. A random-action agent completes each multi-step niche chain in less than 10% of lives. A scripted agent for that chain completes it in at least 70% of lives.
2. **Depth:** a scripted agent that uses a chain of at least 2 interactions gets at least 1.5 times the food of each baseline. An example chain: dig to water, then plant a seed next to the water. The baselines:
   - A reactive forager.
   - `wait-near-water`: an agent that stays near natural water and soil and eats what grows. This baseline finds worlds where natural regrowth is so fast that waiting wins.
3. **In-life adaptation:** the test makes a shift that the agent cannot know at birth, for example a held-out material or a season change. After the shift, a scripted learner gets at least 1.5 times the food of a scripted agent with fixed rules.
4. **Building pays:** the test world has rain, cold, or floods. A scripted builder makes a roof or a dam. It must get at least 1.5 times the food or life length of the same agent without `place`.
5. **Cooperation pays:** the test uses heavy matter, large animals, and shared building. 2 scripted agents that work together get at least 1.5 times the food of the best solo scripted agent.
6. **Communication pays:** the test uses the same tasks. A scripted group that can use `signal` gets at least 1.5 times the food of the same group with `signal` off. This is the oracle-against-mute test of [ADR 0011](0011-intelligence-roadmap.md).

Note: Gate A2 uses a 300-step truncation. That window cuts off the slowest successful chains. Gate B uses a separate 400-step run and shows chain food well past baseline. Read A2 completion as a truncated-window measure, not a verdict on the agent.

A sweep script in `experiments/` tunes the catalog numbers for gates 2 to 4. The sweep runs on the local GPU for short runs only, under the GPU budget rules.

### 12. Build order

Each slice is 1 pull request, with tests:

1. Schema, catalog loader, and `Chemistry` compiler, with a small first catalog.
2. `Cells`, grid patterns, boundaries, and `move`, with conservation tests and the first speed measurement (gate 5).
3. `render.py` and a viewer page in `web/`, so you can watch the world.
4. `react`, `heat`, and `fire`, and the second speed measurement.
5. `charge`, `life`, and `fields`.
6. `health.py` and the sweep script (gates 1 to 5).
7. `brains/io.py`, then `bodies`, `actions`, `senses`, and `world`.
8. `scripted.py` and the reachable, depth, and in-life adaptation gates.
9. Building: `support.py`, the inventory size `C`, the run option that keeps the world, and the building gate.
10. Cooperation: `mass` and summed push forces, animals, and the cooperation and communication gates.

The intelligence-profile arenas of [ADR 0011](0011-intelligence-roadmap.md) move to the new world only after slice 8 passes.

## Alternatives considered

- **More hand-coded arena features in `world/setup.py`:** each feature needs its own code, and features do not act on each other. This is the cause of the low task ceiling. Rejected.
- **Top-down map with 3 height levels:** this keeps the current agents and gives a ground plane. But it limits vertical physics to 3 cells, with no deep water, tall piles, caves, or structures. Rejected for a less complete world.
- **Side view, 3 cells deep:** full vertical physics, but agents live on a strip of ground about 3 cells wide. There is no room to surround prey, to spread out, or to share work. Rejected for social tasks.
- **A reaction table generated from the seed:** each world gets new rules, and agents must learn the rules in each life. But random rules are not physically consistent, so lessons do not carry over between materials. Deferred: a later ADR can add small seeded changes to a fixed catalog for transfer tests.
- **Materials as Python classes with their own update code:** this is the opposite of the Sandboxels model. Each material then needs code and tests, and materials cannot share rules. Rejected.
- **Continuum solvers (finite elements, lattice Boltzmann, or the material point method):** these give real stress and fluid flow. But they cost too much compute for the GPU budget now. Rejected for now.
- **Build on `vendor/jaxlife`:** its world has no material grid, and the current arenas need monkey patches to change it. Rejected.

## Consequences

### Positive

- Agents can find interactions that nobody wrote as a rule, because interactions come from shared properties and fields.
- You add materials and reactions as data. A catalog change needs no change to the physics code.
- Each pass has tests on its own and you can turn it off for an ablation.
- The world does not need `vendor/jaxlife` or monkey patches.
- Agents sense properties, so skills can transfer to new materials.

### Negative and risks

- Agents need new body actions, and the current arenas and reference agents do not carry over. The intelligence profile of ADR 0011 must move to the new world.
- Rich physics can hide the learning signal. An agent can fail because the world is too hard to read. The scripted gates test for this before training.
- A 3D grid costs more than a 2D grid, and 3D vision is a large input. The performance design, gate 5, and pooled vision limit these costs.
- Catalog tuning is manual work, and a bad number can make the world freeze or burn. The sweep and gates 2 to 4 find these problems.
- The pull requests for arenas of the current world (`#16`, `#18`, `#23`, and `#24`) become superseded if the project moves to the new world now. The project decides which to finish.
- Some search work does not depend on the world, so it carries over to `matter/`. This work is pull requests `#20` (lexicase selection) and `#21` (behavior archive), and the merged seed racing (`#19` and `#22`).
