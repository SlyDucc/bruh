---
type: ADR
title: "0029: cell moisture and closed-loop plant ecology"
description: "Adds a generic uint8 moisture field, a conservative moisture pass, and closed-loop plant rules so soil holds water for plants without runaway rot."
status: accepted
tags:
  - architecture
  - matter
generated:
  by: human+agent
  at: "2026-12-19T05:40:00Z"
stale_after: "2027-06-19"
sources:
  - id: design-issue
    title: "Design issue 308: ADR 0029 generic cell moisture and closed-loop self-sustaining plant ecology"
    resource: https://github.com/SlyDucc/bruh/issues/308
  - id: pr-297
    title: "Pull request 297: require soil below germinating seeds and stabilize ecosystem terrain"
    resource: https://github.com/SlyDucc/bruh/pull/297
---

# ADR 0029: Cell moisture and closed-loop plant ecology

- **Status:** Accepted
- **Date:** 2026-12-19
- **Changes:** Amends the cell state, pass schedule, and life catalog rules of [ADR 0012](0012-material-world.md).
- **Discussion:** [Issue 308](https://github.com/SlyDucc/bruh/issues/308)

## Context

Discuss this decision in [issue 308](https://github.com/SlyDucc/bruh/issues/308).

Two coupled defects appear in long material-world simulations without agents.

First, `seed` germination in `src/evolutionary_neural_networks/matter/catalog/life.toml` needs direct 26-neighbor `water` contact and `need_below = "soil"` ([pull request 297](https://github.com/SlyDucc/bruh/pull/297)).
Porous ground such as `soil`, `clay`, and `sand` cannot absorb or hold water.
Seeds away from pond rims cannot germinate on upland soil, even after rain or next to wet banks.

Second, long simulations without agents fill the world with `rot` and `soil`.
Each `plant` (`max_age = 85`) emits roughly three `seed` cells into empty `air` before it ages through `plant -> fruit -> rot -> soil`.
Because `rot` becomes permanent `soil` and `seed` has `max_age = 0`, every plant generation converts empty `air` into solid terrain.
Meanwhile, `life_pass` computes `Cells.light` on every call, yet emit rules never gate sprouting or seeding on light.

On a `32 x 16 x 32` grid across 64 worlds (RTX 5070 Ti), `Cells` uses `9.50` bytes per cell and the eight default passes take `0.626` ms per tick when amortized by `DEFAULT_PASS_RATES`.
A 6-neighbor diffusion pass (`heat_pass`) takes `0.151` ms per call.
At rate 8, that equals `0.019` ms per tick (about 3% of physics time and under 2% of Stage 1 step time).

## Decision

Add one generic moisture field, one conservative moisture pass, and closed-loop catalog plant rules.
Every pass reads compiled `Chemistry` tables only and never names a material ([ADR 0012](0012-material-world.md), [ADR 0016](0016-package-import-layers.md)).

### 1. Generic `Cells.moisture` field

Add `moisture: jax.Array` (`uint8`, `0..255` representing `0.0..1.0`) to `Cells` (`+1` byte per cell).
`move_pass` transports `moisture` with moving cells, and cell replacements clear or clamp `moisture` to the new material capacity.

### 2. Catalog hydrology properties and `moisture_pass`

Add generic material properties in the catalog schema:

| Property | Default | Role |
| :--- | ---: | :--- |
| `water_capacity` | `0.0` | Maximum moisture stored in the cell (`soil`, `clay`, `sand`, `wood`, `rot` > 0; `rock`, `brick`, `glass`, `metal` = 0). |
| `water_wicking` | `0.0` | Capillary diffusion conductance between porous neighbors. |
| `water_source` | `false` | Marks liquid water sources that wet adjacent porous cells up to capacity. |
| `evap_rate` | `0.0` | Drying rate next to empty gas cells, scaled by cell temperature. |

Add `moisture_pass` in Layer 3 (`matter/passes/moisture.py`), scheduled at rate `8` (matching `life_pass`).
It runs three conservative operations in `float32` before rounding back to `uint8`:

1. Wet porous cells adjacent to `water_source` cells up to `water_capacity`.
2. Diffuse moisture across 6-neighbor porous pairs with a harmonic-mean conductance and stability cap (matching `heat_pass`).
3. Evaporate moisture from porous cells adjacent to empty gas cells in proportion to `evap_rate` and temperature.

### 3. Closed-loop self-sustaining plant rules

Extend `EmitRule` and `life_pass` with generic environmental gates:

- `min_light` (`float`, default `0.0`): need `Cells.light >= min_light` so opaque plants (`transparency = 0.0`) shade lower cells and stop vertical stacking.
- `need_moisture_below` (`float`, default `0.0`): need `moisture >= need_moisture_below` in the `-y` cell underneath so seeds sprout on damp ground instead of open water.
- `consume_moisture_below` (`float`, default `0.0`): subtract moisture from the `-y` cell when the emit fires so dense growth depletes local soil moisture and caps density naturally.

Update `life.toml` to close the matter cycle:

- Set `rot` `age_into = "air"` (instead of `"soil"`) so decay returns plant volume to air instead of inflating terrain.
- Give `seed` a finite `max_age` with `age_into = "air"` so dormant stray seeds clear themselves over time.
- Gate `seed` germination and `plant` seeding on `min_light` and `need_moisture_below`, with small `consume_moisture_below` draws.

### 4. Cross-material generalizations and zero-channel sensing

- `fire_pass` reduces ignition chance or dries moisture from porous flammables (`wood`, `plant`) before ignition.
- `senses.py` and `rays.py` darken sensed RGB slightly with `moisture` (`rgb * (1 - 0.35 * moisture)`).
  Agents observe damp ground and wet wood directly without adding an 11th brain spatial channel or breaking saved checkpoints.

## Alternatives considered

- **Discrete `wet_soil` catalog material (`0` bytes per cell, `~0` ms per tick):** Zero compute overhead, but binary moisture cannot represent gradients or finite capacity.
  Consuming water (`soil + water -> wet_soil + air`) drains soil-lined ponds because `react_pass` is axis-agnostic.
  Non-consuming wicking with evaporation creates infinite water.
  Binary soil-to-soil wicking sits on a knife-edge percolation threshold, and denser `wet_soil` sinks through dry `soil` in `move_pass`.
- **`bfloat16` moisture field at rate `2`:** Doubles memory (`+2` bytes per cell) and quadruples pass cost (`+0.076` ms per tick).
  Slow soil hydrology needs neither floating-point range nor 10 Hz updates.
- **Keep `rot -> soil` with an artificial cap on plant count:** Violates physical locality and still allows slow terrain inflation whenever agents or fires turn over vegetation.

## Consequences

### Positive

- Porous materials (`soil`, `sand`, `clay`, `wood`, `rot`) share one generic water model, while impermeable solids (`rock`, `brick`, `glass`, `metal`) block seepage automatically.
- Plant ecosystems self-regulate without agents through sunlight shading, soil-moisture carrying capacity, and closed carbon decay (`rot -> air`), eliminating runaway `rot` and `soil` buildup.
- Saved brains remain shape-compatible because `BrainObs` stays at 10 spatial channels while seeing darker wet materials through RGB.

### Negative and risks

- `Cells` grows by `+1` byte per cell (`+10.5%`, `+1.0` MiB across 64 `32 x 16 x 32` worlds) and `move_pass` transports one extra `uint8` grid.
  `actions.py` keeps `7` scatter bytes per cell per body because `life_pass` clamps underlying moisture to material capacity.
  Implementation pull requests must report the exact `tests/python/performance/` delta for owner review ([issue 278](https://github.com/SlyDucc/bruh/issues/278)).
- Poorly balanced `max_age`, `min_light`, and `consume_moisture_below` values can cause small-grid plant extinction without agents.
  Implementation must include a multi-thousand-tick zero-agent stability test asserting persistent bounded vegetation, low transient `rot`, and zero net `soil` drift.
- Existing tests that check `rot` aging into `soil` (`test_life_fields.py`) need updates when maintainers accept this ADR.
