---
type: ADR
title: "0030: group the physics passes by subject"
description: "Replaces the matter/passes folder with physics, chemistry, biology, and signals folders, so that the layout names what the code simulates."
status: accepted
tags:
  - architecture
  - layout
  - matter
generated:
  by: human+agent
  at: "2026-12-21T23:30:00Z"
stale_after: "2027-06-21"
sources:
  - id: design-issue
    title: "Design issue 327: ADR 0030: group the physics passes by subject"
    resource: https://github.com/SlyDucc/bruh/issues/327
---

# ADR 0030: Group the physics passes by subject

- **Status:** Accepted
- **Implementation:** Not built. The passes are still in `matter/passes/`.
- **Date:** 2026-12-21
- **Changes:** Amends the module paths in sections 3 and 9 of [ADR 0012](0012-material-world.md), and organization rule 1 of [ADR 0009](0009-group-code-by-use.md) for these folders.
- **Discussion:** [Issue 327](https://github.com/SlyDucc/bruh/issues/327)

## Context

[ADR 0012](0012-material-world.md) puts each pass in its own module under `matter/passes/`.
A pass is a function that updates the full grid one time in a tick.
The folder name tells how the engine runs the code. It does not tell what the code simulates.
A new reader must open the files to learn that the folder holds gravity, heat, fire, plant growth, and odor.

Two facts limit a new layout:

- `matter/chemistry/` already holds the compiled material tables. 140 Python files import from it.
- `tests/python/matter/test_import_layers.py` gives each top-level name in `matter/` one import layer, and stops imports between passes.

## Decision

Replace `matter/passes/` with one folder for each subject, directly under `matter/`.

| Folder | Passes | Subject |
| :--- | :--- | :--- |
| `physics/` | `move`, `support`, `heat`, `charge`, `moisture` | Gravity, structure, heat, electric charge, and water in porous cells |
| `chemistry/` | `react`, `fire` | Contact reactions and burning, next to the compiled tables |
| `biology/` | `life` | Growth, age, and light for plants |
| `signals/` | `fields` | Odor and sound that agents sense |

The fluid code goes in `matter/fluids/`, beside these folders.

1. **A pass goes in the folder of its main job.** `heat` also melts and boils cells, and stays in `physics/`.
   `life` also computes light, and stays in `biology/`.
2. **A subject folder can hold one pass.** This is an exception to rule 1 of ADR 0009, which asks for three modules.
3. **The import layers stay.** Each pass stays in layer 3. In `chemistry/`, `tables` and `compile` stay in layer 1, and `react` and `fire` are in layer 3.
   The `chemistry/__init__.py` file does not import the two passes.
4. **Passes do not import other passes.** The rule now covers all subject folders. The layer test checks it.
5. **The word pass stays.** The function names, `DEFAULT_PASSES`, the order, the rates, and the random keys do not change.
6. **Old import paths continue to work.** One module, `matter/passes.py`, points `matter.passes.<name>` to the new modules.
   Code in this repository uses the new paths.
7. **Tests mirror the new folders,** as rule 5 of ADR 0009 asks.

## Alternatives considered

- **Keep `matter/passes/`:** This has no cost, but the name continues to hide the subjects.
- **Put the subject folders in `matter/passes/`:** This prevents the overlap with `matter/chemistry/`. It keeps the unclear name at the top, and adds a folder level.
- **Move the compiled tables out of `matter/chemistry/`:** Each folder then has one import layer. The change touches 140 files that import the tables, and gives no new behavior.
- **Give a subject its own folder only when it has three modules:** This follows ADR 0009, but most passes then stay in `matter/passes/`.

## Consequences

### Positive

- The folder names tell what the world simulates.
- Results stay the same bit for bit, because only file locations and imports change.

### Negative and risks

- `biology/` and `signals/` start with one pass each.
- `matter/chemistry/` holds modules from two import layers, so the layer test needs an entry for each pass there.
- `matter/signals/` and `matter/agents/signals.py` have similar names. The first spreads sound through the grid, and the second holds the sounds that agents make.
- Accepted ADRs keep the old paths in their text. The scope map gives the new paths.
- Open branches that change a moved file must merge `main`. Git follows the renames.
