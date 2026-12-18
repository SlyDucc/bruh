---
type: ADR
title: "0022: survival costs in the material world"
description: "Proposes longer foraging episodes with fewer agents, a limited oxygen supply and excavation work per material."
status: accepted
tags:
  - architecture
  - matter
generated:
  by: human+agent
  at: "2026-12-15T00:00:00Z"
stale_after: "2027-06-15"
---

# ADR 0022: Survival costs in the material world

- **Status:** Accepted. Amended by [ADR 0028](0028-turn-and-eat-costs.md)
- **Implementation:** Complete (pull request 221). Stage 1 uses 4 agents per world and 4,000 steps per episode. Bodies use oxygen and excavation work.
- **Review (2026-12-16):** The maintainer accepts the costs. Low survival in Stage 1 is a training problem, not a cost problem. Fix it in training and selection ([ADR 0026](0026-selection-under-noisy-fitness.md)) and keep these costs.
- **Date:** 2026-12-15
- **Changes:** [ADR 0012](0012-material-world.md) and the Stage 1 settings in [ADR 0013](0013-matter-evolution-curriculum.md).

## Context

An idle agent starts with 100 energy and spends 0.25 per step.
That supply lasts the original 400 steps of Stage 1.

Eight agents share a small area. Water puts no limit on time under the surface.
A single dig costs 0.5 energy for each material that a body can break.
An agent can also clear soft ground with the eat action.
These conditions give agents little reason to plan a route or return to food.

## Decision

Use the same survival costs in training and playback.
For new Stage 1 runs, keep 64 agents and the 32 by 16 by 32 grid.
Use four agents per world and 4,000 steps per episode.
Keep explicit settings, short smoke tests and the recorded dimensions of earlier runs.
For missing Stage 1 settings in old replays, use eight agents per world and 400 steps.

### Excavation

Each valid dig adds one unit of work to the target cell and costs an equal share of the total energy.
The usual life and movement costs still apply.

| Material | Energy per block | Dig actions |
| :--- | ---: | ---: |
| Sand | 1 | 1 |
| Mud | 2 | 1 |
| Soil | 4 | 2 |
| Clay | 8 | 3 |
| Wood | 15 | 5 |
| Brick | 25 | 8 |

Hardness still prevents an ordinary agent from breaking rock.
Other materials keep the single action and 0.5 energy cost if the agent can dig them.

Work stays at the site across pauses and changes of worker.
A change of material clears it. The final action creates the normal break product and counts as a completed dig.
Agents can eat only materials that the catalog marks as food, whether in a cell or in inventory.
This includes food that causes harm, so the Stage 2 change in toxicity still matters.

### Oxygen

The body cell and the next higher cell must both contain water for the body to use oxygen.
Each submerged step consumes 1/32 of a full supply. Each other step restores 1/8 up to full.
At zero oxygen the agent loses five health per submerged step.

Use the last body scalar for the oxygen fraction. At full supply it keeps the old value of one.
This preserves the input shape of saved brains.

## Alternatives considered

- Longer playback alone leaves the training objective unchanged.
- A higher fixed price for digging gives the same delay for sand and brick.
- Damage on first contact with water makes shallow crossings dangerous.

## Consequences

The default Stage 1 run has twice as many world groups and ten times as many steps.
Measure runtime and survival on several seeds before comparing new scores with historical results.
Check survival after step 400 and compare food intake with learning disabled.
Review the costs if early deaths prevent learning or agents can routinely ignore terrain.
Old scenes start with full oxygen and zero excavation work when these fields are absent.
A replay uses the current physics, so its trajectory can differ from the original run.
