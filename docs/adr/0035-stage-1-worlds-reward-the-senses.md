---
type: ADR
title: "0035: use Stage 1 worlds that reward the senses"
description: "Makes the sinkhole world the Stage 1 default, because an agent without senses eats as much as one with senses in the ecosystem world."
status: proposed
tags:
  - architecture
  - curriculum
  - evolution
generated:
  by: human+agent
  at: "2026-12-25T06:00:00Z"
stale_after: "2027-06-25"
sources:
  - id: design-issue
    title: "Design issue 396: ADR 0035: use Stage 1 worlds that reward the senses"
    resource: https://github.com/SlyDucc/bruh/issues/396
---

# ADR 0035: Use Stage 1 worlds that reward the senses

- **Status:** Proposed
- **Date:** 2026-12-25
- **Changes:** Amends the Stage 1 world in section 2 of [ADR 0013](0013-matter-evolution-curriculum.md), the default type of [ADR 0024](0024-environment-types-and-extended-worlds.md), and the blind control of [ADR 0034](0034-compare-with-agents-that-lack-the-skill.md).
- **Discussion:** [Issue 396](https://github.com/SlyDucc/bruh/issues/396)

## Context

Discuss this decision in [issue 396](https://github.com/SlyDucc/bruh/issues/396).

Stage 1 teaches an agent to find food with its senses.
Selection can only prefer the senses in a world where they bring more food.

The table gives the mean food per agent on 16 held-out worlds, with the Stage 1 settings and one copy of each world.
The number after ± is the standard error over the worlds.

| Scripted agent | `ecosystem` | `sinkholes` |
| :--- | ---: | ---: |
| `RandomAgent` | 13.1 ± 3.6 | 16.4 ± 3.9 |
| `BlindForager`, jumps and bites at the floor | 50.5 ± 9.4 | 28.2 ± 5.7 |
| `BlindForager(patrol=True)`, long lines with timed turns | 40.8 ± 10.0 | 66.2 ± 10.5 |
| `CarefulForager`, sees food and gaps | 48.2 ± 9.3 | 231.8 ± 9.9 |

In `ecosystem`, the senses bring no more food.
Four agents share 900 columns of ground, and each agent can walk about 150 steps on its first energy.
An agent that bites at each step thus meets most food by chance.

## Decision

Add the environment type `sinkholes` and make it the Stage 1 default.

- The ground is level soil, and food stands on 3% of the columns.
- Rock holes cover about 6% of the ground. Each hole is 2 by 2 cells wide and 3 cells deep.
- Some holes touch the outer walls. Without them, an agent that circles the outer columns on a timer eats without looking.
- A body climbs one cell and cannot dig rock. An agent that walks into a hole starves there.
- The survival costs of [ADR 0022](0022-survival-costs.md) and [ADR 0028](0028-turn-and-eat-costs.md) do not change.

The blind control of the Stage 1 pass bar is the better of the two `BlindForager` walks, because neither walk is the best in both worlds.

Run `experiments/gates/foraging_gate.py` before you change the Stage 1 world.
It fails when `CarefulForager` eats less than 1.5 times the better blind walk, or less than 3 times `RandomAgent`.

Other stages keep their worlds. Saved Stage 1 runs that did not record a world type replay in `ecosystem`.

## Alternatives considered

- **Sparse food without holes:** A blind walk still found most of the food on level ground.
- **Rocks and wood between the food:** They block the agents with senses as much as the blind agents.
- **A higher cost for `eat`:** It changes the body in each stage, not only the Stage 1 world.
- **A larger grid:** It gives each agent more ground to search, but each step costs more time.

## Consequences

### Positive

- An agent that looks at the floor and at food eats about 3.5 times as much as the best blind agent that the gate runs.
- The skill grows in steps. Turning away from a gap pays before the agent can steer to food.

### Negative and risks

- Stage 1 scores do not compare with earlier runs. Pass `--environment ecosystem` for the earlier world.
- No evolution run has used this world yet. The scripted agents show that the senses pay, not that evolution finds them.
- The level ground has no hills, open ponds or fire. Use an environment mix to train on those too.
- Stage 1 runs one more baseline before training.
