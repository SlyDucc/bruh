---
type: Reference
title: "Matter guide for PyTorch policies"
description: "Defines the frame, tensor shapes, observations, commands, and schedule for Python clients of Sim."
status: active
tags:
  - matter
  - cells
  - physics
  - catalog
  - bodies
  - senses
  - actions
generated:
  by: human+agent
  at: "2026-12-29T20:44:21Z"
sources:
  - id: adr-0012
    title: "ADR 0012: the material world"
    resource: ../adr/0012-material-world.md
stale_after: "2027-06-29"
---

# Matter guide for PyTorch policies

The [environment API](../../src/evolutionary_neural_networks/sim_adapter/environment.py) exposes the current
Sim state as PyTorch tensors.
The [install check](../../scripts/check_sim_install.py) uses these calls with two agents and no learned parameters.

## Frame and calls

| Call | Result |
| :--- | :--- |
| `reset(config, chem, key)` | A frame with a fresh world and bodies |
| `observe(frame, chem, body)` | Sensor readings for each agent |
| `step(frame, actions, chem, config)` | The next frame after commands, physics, and body effects |

A frame holds `cells`, `bodies`, `key`, `tick`, and `step`.
The random key has two 32-bit words.
The tick counts physics updates. The step counts agent decisions.
An optional `spawn_pos` tensor gives each agent an initial position.
The optional `cells` argument to `reset` supplies a starting grid.

The following shapes describe one world with `A` agents.
For a batch, prefix the shapes with the world count.
The worlds share the material catalog and the configuration.

| Field | Shape per world | Meaning |
| :--- | :--- | :--- |
| `cells.material` | `(X, Y, Z)` | Material id per cell |
| `bodies.pos` | `(A, 3)` | Body positions in x, y, z order |
| `bodies.alive` | `(A,)` | Live body mask |
| `bodies.energy` | `(A,)` | Current energy reserve |
| `key` | `(2,)` | Random key for the world |
| `tick`, `step` | Scalars | Physics and agent clocks |

See the [grid and cell fields](config-and-presets.md#matter-grid-and-cells) and the
[native agent interface](https://github.com/SlyDucc/sim/blob/main/docs/reference/agent-interface.md)
for storage and command details.

## Two agents on the CPU

This example sends an idle command to both agents for one step.
Gravity and other physical effects still apply.

```python
import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.scenarios.world import WorldConfig
from evolutionary_neural_networks.sim_adapter import environment
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog

chem = compile_catalog()
config = WorldConfig(Config(8, 8, 8), max_agents=2)
frame = environment.reset(config, chem, randomness.key(42))
readings = environment.observe(frame, chem, config.body)
actions = environment.Actions(
    motion=torch.zeros(2, 6),
    interaction=torch.zeros(2, dtype=torch.uint8),
    signal=torch.zeros(2, 1),
)
frame = environment.step(frame, actions, chem, config)
print(readings.spatial.shape, frame.step.item(), frame.tick.item())
```

The output is `torch.Size([2, 54, 10]) 1 4`.

## World generation

[`generate_world`](../../src/evolutionary_neural_networks/sim_adapter/generation.py) builds a grid on the CPU with Sim.
With no preset or material grid, Sim generates an `ecosystem` world.
The `blank` preset gives an air interior and a bedrock shell.
Call `world_presets()` in the same module for the full list.
The [sandbox](config-and-presets.md#sandbox-presets-and-scenes) offers a subset of that list.
Only the environment presets in `environment_names()` accept extra food through `extra_food_density`.

The `groves`, `valleys`, and `washes` presets put food patches near separate shallow pools.
On a 32 × 16 × 32 grid without extra food, each starts with 32 plant cells, 8 seeds, and 5 fruit.
Plant and fruit ages vary across and within patches, so the food supply changes at different times.
Use each as a full environment. The `patchwork` preset draws regions from the smaller list in `biome_names()`.

- Small rock outcrops interrupt sight in `groves`.
- Longer ridges in `valleys` leave passages around the ends.
- With the same seed, `washes` keeps the ridges and pools of `valleys` but changes the ground.
  Plants on sand can bear fruit. Seeds need damp soil to sprout.

All three presets use the [material catalog](#material-catalog) for growth and decay.
Eating a fruit prevents it from becoming a seed. A plant stops producing fruit when an agent eats it.

The result holds `cells` on the same device as the catalog, an array of spawn positions, and a `metadata` dictionary.
The `spawn` array has shape `(N, 3)` and contains NumPy `int32` coordinates.
Presets without fixed spawn positions return an empty array.
The default terrain can block the floor row that `reset` uses when you omit `spawn_pos`.
Use Sim to choose safe positions on the finished terrain.

This example uses the [random start method](../how-to/run-matter-evolution-stages.md#compare-habitats).
It starts two agents in `groves` with the grid size and tick count of the joint trainer.

```python
from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.scenarios.world import WorldConfig
from evolutionary_neural_networks.sim_adapter import environment
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.sim_adapter.generation import generate_world, safe_spawn_spots, sample_spawns

chem = compile_catalog()
config = WorldConfig(Config(32, 16, 32), max_agents=2, physics_ticks=1)
world = generate_world(config.grid, chem, seed=42, preset="groves")
sites = safe_spawn_spots(world.cells, chem)
spawn = sample_spawns(sites, config.max_agents, seed=42)
frame = environment.reset(config, chem, randomness.key(42), spawn_pos=spawn, cells=world.cells)
```

`sample_spawns` sorts distinct sites by `x`, then `z`, then height `y`.
It samples uniformly without replacement and returns the positions in random slot order.
The seed reproduces that order for the same set of sites.
With one safe site per column, a change in height alone keeps the same starting columns.

For spread starts, use `choose_spawns(sites, config.max_agents)` from the same module.
Add `cluster=True, seed=42` to that call for nearby starts.

For a custom grid, pass a complete integer tensor or NumPy array of catalog IDs in `(X, Y, Z)` order.
Keep bedrock on all six outer faces.
With `material`, the adapter uses `blank` by default and rejects any other preset.
Sim sets each cell to its material's starting temperature.

This example copies the material grid of the `empty` sandbox preset and adds fruit beside one agent.

```python
import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.scenarios.world import WorldConfig
from evolutionary_neural_networks.sim_adapter import environment
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.sim_adapter.generation import generate_world

chem = compile_catalog()
grid = Config(8, 8, 8)
starter = generate_world(grid, chem, preset="empty")
material = starter.cells.material.clone()
material[4, 3, 5] = chem.names.index("fruit")
world = generate_world(grid, chem, preset="blank", material=material)
config = WorldConfig(grid, max_agents=1)
spawn = torch.tensor([[4, 3, 4]], dtype=torch.int32)
frame = environment.reset(config, chem, randomness.key(42), spawn_pos=spawn, cells=world.cells)
print(frame.bodies.pos.tolist())
```

The output is `[[4, 3, 4]]`. The fruit occupies the next cell along the z-axis.

## Material catalog

`sim_adapter/chemistry.py:compile_catalog`
reads <!-- generated:begin catalog-count -->24<!-- generated:end catalog-count --> materials from Sim.
`chem.names` lists material names in id order.
For example, `chem.names.index("soil")` gives the soil id.
Each cell stores its id as a byte. Tensor indexing uses integer indices, as in `chem.color[cells.material.long()]`.
The [material tables](matter-materials.md) list the default properties, reactions, and transformations.

In the default ecosystem, plants produce fruit. Each uneaten fruit becomes one seed in the same cell at age 80.
Fruit releases no seeds before then. If an agent eats the fruit, it leaves no seed.
Age counts life passes. See the [pass schedule](config-and-presets.md#step-passes-and-rates) for the timing.

A seed can sprout on damp soil with enough light and a suitable temperature.
It can sprout during the same life pass that turns fruit into a seed. Old plants become rot.

## Sensor readings

`sim_adapter/agents/senses.py:sense_all` returns three tensors.
These shapes apply to the default [body configuration](config-and-presets.md#body-config-defaults).

| Reading | Shape per world | Meaning |
| :--- | :--- | :--- |
| `spatial` | `(A, 54, 10)` | 27 near cells and 27 far readings |
| `scalar` | `(A, 16)` | Body state, facing, inventory, and oxygen |
| `aim_features` | `(A, 10)` | Channels one cell ahead before the action |

Dead agents read zero in each tensor.
Vocal channels add scalar inputs. `scalar_inputs_for` gives the width for a body configuration.
The [agent loop](../explanation/agent-loop-and-learning.md) describes the channel order and visibility rules.

## Commands

The policy supplies `Actions(motion, interaction, signal)`.
Let `K` be the number of vocal channels. The default is zero.

| Tensor | Shape per world | Type | Meaning |
| :--- | :--- | :--- | :--- |
| `motion` | `(A, 6)` | `float32` | Turn, forward, strafe, jump, pitch, and yaw |
| `interaction` | `(A,)` | `uint8` | None, eat, pick up, place, dig, or push in order from 0 to 5 |
| `signal` | `(A, max(1, K))` | `float32` | Sound level by default or one value per vocal channel |

The brain adapter reads 13 scores by default.
Scores 0 to 5 give motion, score 6 gives sound, and scores 7 to 12 choose an interaction.
The highest interaction score wins. A tie goes to the first maximum.
Extra vocal channels follow score 12.

## Ticks and passes

`sim_adapter/step.py:run_ticks` runs physics without agents.
The default `rates=None` runs all requested passes on each tick.
Agent worlds use `WorldConfig.use_pass_rates=True` by default.
At four physics ticks per step, the [pass table](config-and-presets.md#step-passes-and-rates) gives the order for
<!-- generated:begin pass-rates -->`(1, 1, 2, 2, 2, 2, 8, 2, 8)`<!-- generated:end pass-rates -->.
A pass with rate `r` runs when the schedule clock is a multiple of `r`.

Block movement is the default.
`WorldConfig.fluid_flow=True` adds pressure and fluid transport.
For grids without agents, `sim_adapter/flow.py:enable_flow` adds the fluid fields.
See [Sim material physics](https://github.com/SlyDucc/sim/blob/main/docs/reference/material-physics.md)
for the storage layout and movement rules.

## Learning and rollouts

`scenarios/world/step.py:step_world` combines the environment with the brain and learning signals.
Each world keeps its own brain memory and previous reward per agent.
`scenarios/world/rollout.py:run_steps` returns the final world state and metrics.
A per-agent metric for a batch of `W` worlds and `T` steps has shape `(W, T, A)`.
A per-world metric has shape `(W, T)`.
