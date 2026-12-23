---
type: ADR
title: "0034: compare Stages 1 and 3 with agents that lack the skill"
description: "Adds an agent with no senses to the Stage 1 pass bar, and the same genome without digging to the Stage 3 pass bar."
status: accepted
tags:
  - architecture
  - curriculum
  - evolution
generated:
  by: human+agent
  at: "2026-12-23T06:00:00Z"
stale_after: "2027-06-23"
sources:
  - id: design-issue
    title: "Design issue 384: ADR 0034: compare Stages 1 and 3 with agents that lack the skill"
    resource: https://github.com/SlyDucc/bruh/issues/384
---

# ADR 0034: Compare Stages 1 and 3 with agents that lack the skill

- **Status:** Accepted
- **Implementation:** Complete. See `judge_pass` in `scenarios/evaluation/foraging_summary.py` and `scenarios/evaluation/stage3.py`.
- **Date:** 2026-12-23
- **Changes:** Amends the Stage 1 and Stage 3 pass bars in section 2 of [ADR 0013](0013-matter-evolution-curriculum.md). The other conditions stay the same.
- **Discussion:** [Issue 384](https://github.com/SlyDucc/bruh/issues/384)

## Context

Discuss this decision in [issue 384](https://github.com/SlyDucc/bruh/issues/384).

A pass bar must show that an agent has the skill of its stage.
The food parts of two bars in [ADR 0013](0013-matter-evolution-curriculum.md) do not.

Stage 1 teaches an agent to find food with its senses. Its bar is 3 times the food of a random agent.
`BlindForager` uses no sense. It walks forward, turns at random, and bites at each step.

The table gives the food on the 4 Stage 1 evaluation worlds, with 16 copies of each world.

| Agent | Mean food | Times random | Lowest and highest copy |
| :--- | ---: | ---: | ---: |
| `RandomAgent` | 16.1 | 1.0 | 4.8 to 30.6 |
| `ReactiveForager` | 41.1 | 2.6 | 22.6 to 62.7 |
| `BlindForager` | 66.7 | 4.1 | 30.7 to 113.8 |

Stage 3 teaches an agent to dig a berm and grow food on wet soil.
Its food bar is 1.3 times the reactive agent, which is 39.0 in the 8 evaluation worlds.
`ChainAgent` passes that food bar with a body that cannot dig, because it eats the seed.

| Agent | Food in 8 evaluation worlds | Food in 32 worlds |
| :--- | ---: | ---: |
| `ReactiveForager` | 30.0 | 33.8 |
| `ChainAgent` | 122.5 | 70.6 |
| `ChainAgent` that cannot dig | 50.0 | 41.3 |

## Decision

Add one control to each bar, on the same evaluation worlds:

- **Stage 1:** the evolved agent must also eat more than `BlindForager`. Both use the same number of copies of each world, because one copy is too noisy.
- **Stage 3:** the evolved agent must also eat more than the same genome with a body that cannot dig.

The Stage 3 control sets `dig_strength` below the hardness of every material. The senses and actions of the agent stay the same.
This control runs only when the agent meets every other condition. Otherwise it cannot change the result, and the run records `null`.

With `--eval-mode shared`, the evolved agent shares one world with the whole population, but `BlindForager` runs in worlds of the normal group size.

## Alternatives considered

- **Raise the food factors:** A fixed factor depends on the world settings, and it does not name the missing skill.
- **Keep the bars:** The learning-off control and the chain flag stop some of these agents. But the food score alone then says nothing about the skill.
- **Compare Stage 3 with the scripted agent that cannot dig:** It is one fixed number. The same genome shows what digging adds for the agent that the bar judges.

## Consequences

### Positive

- A Stage 1 pass shows more than contact with food by chance.
- A Stage 3 pass shows that digging brings food to the agent.

### Negative and risks

- Earlier pass results do not compare directly with new ones. In Stage 3, the saved best checkpoint can also change, because a checkpoint that passes ranks first. Fitness does not change.
- Stage 1 runs one more baseline before training. Stage 3 runs one more rollout at each evaluation that meets the other conditions. The GPU time is not measured.
- The random baseline still uses one copy of each world, so the limit of 3 times random stays noisy.
- The controls need more food, not a set margin. A small lead on a few worlds can be chance, so compare holdout worlds before you claim a skill.
