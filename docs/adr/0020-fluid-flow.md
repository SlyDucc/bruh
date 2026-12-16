---
type: ADR
title: "0020: pressure and motion in liquids and gases"
description: "Use pressure differences, gravity, and persistent motion to move fluids and let them settle."
status: accepted
tags:
  - architecture
  - matter
  - physics
generated:
  by: human+agent
  at: "2026-12-14T22:04:00Z"
stale_after: "2027-06-14"
---

# ADR 0020: Pressure and motion in liquids and gases

- **Status:** Accepted
- **Implementation:** The face solver is complete behind `--fluid-flow` (config `fluid_flow`) for training, evaluation, gates, and the sandbox. It is off by default. Block movement stays the default solver because the face solver took 4.57 times as long per generation in Gate 5 ([performance model](../explanation/performance-model.md#fluid-solver-comparison)).
- **Date:** 2026-12-14
- **Changes:** Revises fluid movement and block ownership in [ADR 0012, sections 3 and 4](0012-material-world.md).

## Context

A puddle can wander across a level floor after all visible disturbances end.
In `matter/passes/move.py`, a liquid can exchange places with a lighter neighbor to either side.
The [catalog](../reference/matter-materials.md) gives water a spread chance of about 0.63 per tick.
An eligible exchange needs no pressure difference.
The next tick has no record of the previous flow direction.

A lower spread chance would slow the same motion.
Agents need a predictable response when they dig a channel, close a gate, or heat a room.
The same material properties must explain those results in every scenario.

## Decision

Use one grid model for every material with state `liquid` or `gas`.
Read density, viscosity, and thermal properties from the catalog.
Keep powder slides and solid support separate.
Scenarios set starting conditions. They cannot prescribe a flow path or a final water level.

### Compute flow across faces

1. Store pressure per fluid cell and signed velocity on each shared face. Store each face once.
2. Start new worlds at rest. Derive the initial pressure from the material layout, gravity, and open surfaces.
3. Predict face velocity from the previous velocity, gravity, and the pressure difference across the face.
4. Apply viscosity to smooth velocity differences. Apply drag at walls and damp residual motion.
5. Correct pressure to balance incoming and outgoing volume in filled regions. Use a fixed number of local iterations per tick.
6. Carry unresolved pressure differences into the next tick. Block flow through solid faces and the world shell.
7. Accumulate signed displacement in cell widths. Transfer a whole cell when displacement reaches one cell width.

Use the same spacing and tick length for pressure and gravity.
For a vertical liquid column at rest, pressure increases by `density × gravity × cell_size_m` per cell down.
This gradient must cancel gravity.
Pressure has one reference per connected region. Open surfaces use the adjacent gas pressure.
A closed region needs no external source or drain.

Limit displacement to one cell per tick.
Cancel opposing motion before a transfer.
Clear residual displacement at rest and when a face closes.
Define tolerances in physical units and test them at two cell sizes.
A random draw can resolve equal valid transfers. It cannot start a current.

### Distinguish liquids and gases

| Property | Liquids | Gases |
| :--- | :--- | :--- |
| Gravity | Flow downhill and level connected free surfaces | Use temperature-dependent density for buoyancy |
| Pressure | Transmit a load through a full channel, including around bends | Balance bulk flow through connected gas cells |
| Interfaces | Denser liquid can displace lighter liquid downward | Different gases can mix by diffusion even without bulk flow |
| Rest | Stop transfers when forces balance and velocity decays | Stop bulk motion at equilibrium. Keep concentration-driven mixing separate. |

Use a low-speed approximation for gases.
Each cell still holds one material.
The model excludes compression waves and fractional mixtures.
A gas exchange for mixing must conserve both materials and add no bulk momentum.
Keep evaporation, condensation, combustion, and other material changes in their existing passes.

### Preserve matter during transport

Use a snapshot to plan transfers.
Accept disjoint face exchanges for local moves.
Carry material, temperature, charge, burn, and age together.
Keep light, odor, and sound at their grid positions.
Resolve competing transfers in a reproducible order and check for directional bias.

A filled pipe needs special care.
Pair swaps inside a uniform liquid leave both surfaces unchanged.
For the reference implementation, allow a simultaneous shift along a connected path of eligible faces.
Each parcel moves one face.

Each cell has at most one incoming and one outgoing parcel.
Complete the cycle through displaced fluid, including the gas over open reservoirs.
Reject an incomplete cycle and keep the pressure difference for the next tick.
Never transfer a parcel through a wall or across empty space to close a path.

This extends the block-local swap rule in ADR 0012.
Test a narrow U-shaped pipe before optimizing the path search.
A solution that only compares neighboring column heights fails this case.

### Integrate with simulation state

Keep array shapes fixed under `jax.jit`, `vmap`, and `lax.scan`.
Include velocity, pressure, and pending displacement in snapshots, undo, and scene files.
Version the scene format. Load older scenes at rest and rebuild pressure.
On edits or phase changes, clear invalid face state and update affected pressure regions.

Keep the full-grid solver as the reference for [ADR 0019](0019-physics-work-scheduling.md).
A stationary surface alone cannot prove that a region can sleep.
An edit at one end of a pipe can change flow at the other end.

### Acceptance tests

Run movement tests with reactions and phase changes off.
Check material counts and payloads after every tick.
Repeat each case with the same seed and compare the full state.

| Setup | Required result |
| :--- | :--- |
| Flat pool and isolated drop on a level floor | After settling, no liquid cell moves for 256 ticks across all eight block phases |
| Equal volumes on a slope | Lower viscosity gives faster drainage under the same force |
| Two open reservoirs linked by a filled U-shaped pipe | The lower side rises. Final surface heights differ by at most one cell |
| Closed gate, then a breach | No leakage before the breach. Flow starts toward the lower side and decays as levels equalize |
| Oil under water | The lighter liquid floats on the denser one |
| Cool gas over warm gas | The warm gas rises. Uniform gas at rest develops no bulk current |
| Sealed gas pockets and a solid divider | Neither mixing nor pressure transport crosses the divider |
| Save and reload during flow | The next ticks match an uninterrupted run |

Repeat the tests with renamed catalog materials.
Compare warm generation time and peak memory with the current move pass under the same Gate 5 workload.
Report the cost of pressure iterations and path selection separately.
Keep the current solver available for comparison until the behavior and cost checks pass review.

## Alternatives considered

- **Tune water alone.** This leaves other liquids with the same drift and gives new materials inconsistent behavior.
- **Use only surface height.** This cannot transmit pressure through a submerged bend or model gas currents.
- **Allow fractional cell contents.** This needs new rules for reactions, agent inventory, sensing, and scene storage.

## Consequences

### Positive

Agents can learn how terrain, barriers, and temperature affect flow.
A settled pool can remain still while heat and chemical reactions continue.

### Negative and risks

Pressure iterations and path selection increase memory traffic.
Long paths can cross many blocks and limit parallel execution.
Whole-cell transport limits fine streams and can delay slow flow.
The new dynamics can change scores for existing genomes.
Repeat the irrigation and foraging evaluations before comparing runs.
