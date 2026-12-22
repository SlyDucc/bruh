---
type: ADR
title: "0026: selection under noisy fitness"
description: "Proposes rank scores, a fitness memory for elites, random placement and a separate holdout for the stage runner."
status: accepted
tags:
  - architecture
  - scenarios
  - evolution
generated:
  by: human+agent
  at: "2026-12-16T17:00:00Z"
stale_after: "2027-06-16"
sources:
  - id: design-issue
    title: "Design issue 253: ADR 0026: selection under noisy fitness"
    resource: https://github.com/SlyDucc/bruh/issues/253
---

# ADR 0026: Selection under noisy fitness

- **Status:** Accepted
- **Implementation:** Partial. Stage 1 has all four rules behind `--selection memory` (pull requests 256 and 257). `generation` stays the default. Pull request 283 changed the elite value in rules 2 and 4 from the mean score to the mean minus 0.15 divided by the square root of the score count (`--lcb-weight`). It also gives survival credit only to genomes that eat. By default, the holdout runs one time, on the winning checkpoint, and `--with-knockout` adds the learning-off score. Not done: the paired Stage 1 runs in both modes (step 3) and the other stages (step 4).
- **Date:** 2026-12-16
- **Changes:** Adds selection rules to the shared runner of [ADR 0017](0017-shared-stage-runner.md) and to Stage 1 of [ADR 0013](0013-matter-evolution-curriculum.md).
  Uses the Stage 1 settings of [ADR 0022](0022-survival-costs.md).
- **Discussion:** [Issue 253](https://github.com/SlyDucc/bruh/issues/253)

## Context

The design discussion is in [issue 253](https://github.com/SlyDucc/bruh/issues/253).

Stage 1 stopped improving.
[Pull request 247](https://github.com/SlyDucc/bruh/pull/247) restarts seed 6001 from its generation 40 champion and records generations 43 through 169.
Its history gives these numbers.

| Measure | Value |
| :--- | ---: |
| Evaluation food, mean of 25 checks | 314 |
| Evaluation food, standard deviation | 57 |
| Evaluation food, change for each generation | −0.46 ± 0.31 |
| Highest check, at generation 90 | 441.6 |
| Correlation of the best training fitness with its evaluation food | 0.10 |
| Lives that end before step 400 | 75% |
| Agent steps that the run spends on dead agents | 90% |

The highest of 25 normal draws with that mean and deviation is about 426.
The record of 441.6 is thus consistent with no improvement.

The mean hidden neuron count moved from 1.0 to 2.8, to 0.05, and then to 4.2 while food stayed level.
The population drifts between lineages that are not better than each other.

The limit is the search, not the world.
The [shared holdout](../reports/2026-12-16-stage1-six-hours.md) used the same world settings.
The earlier seed 2001 champion collected 647.5 food there, and seed 6001 collected 352.5.
The four holdout worlds of that champion scored 60, 490, 970, and 1,070.
One layout can thus change a score by a factor of 17.

Four parts of the code make the fitness of a genome mostly chance.

- **One sample decides.** `train_step` scores each genome on four worlds, and the worlds change each generation.
  `evolve_population` keeps the eight genomes with the highest score of that generation.
  An elite gets a new score in the next generation and keeps nothing from the old one.
  One unlucky generation deletes a good genome.
- **Raw food follows the world.** The best training fitness moved between 525 and 2,115 across generations.
  A score from one generation has no meaning in the next generation.
- **Placement follows the population index.** `grouped` puts consecutive genomes in one world.
  `spread_spawns` gives agent slot `k` the same cell in each world.
  The eight elites always fill the first two groups and compete with each other for food.
- **The champion is the maximum of repeated checks.** `run_stage_loop` evaluates the genome with the highest training fitness on four fixed worlds.
  It saves each strictly higher result.
  The same four worlds choose the champion and give its reported score, so the score is too high.

## Decision

Selection in the stage runner uses a fitness estimate that improves with each evaluation of a genome.
The runner reports a champion score from worlds that selection never sees.
The four rules that follow are one opt-in selection mode.
The default mode, its results, and its tests stay bit-exact.

### Rules

1. **Score by rank in each world seed.**
   For each seed, the runner ranks the genomes by food plus the survival term.
   Tied genomes share the mean of their ranks.
   The score of a genome is the mean of its ranks across the seeds, scaled to the range 0 to 1.
   A rich world then counts as much as a poor world, and scores from different generations are comparable.
2. **Elites keep a fitness memory.**
   Each genome carries the sum and the count of its generation scores.
   An unchanged elite adds each new score to its memory. A child starts with an empty memory.
   Selection keeps the genomes with the highest mean score.
   A child with one lucky score can become an elite, but it stays an elite only while its mean stays high.
3. **Placement is random.**
   A key for each generation permutes the population before the runner forms the world groups.
   A key for each seed permutes the spawn slots in each world.
   No genome keeps a spawn cell or a set of neighbors.
   The permutation is a function of the run seed and the generation, so a run stays reproducible.
4. **The champion comes from the memory, and the holdout stays separate.**
   The candidate for a checkpoint is the elite with the highest mean score among elites with three or more scores.
   If no elite has three scores, the candidate is the elite with the highest mean score.
   Validation worlds choose the saved checkpoint, as the evaluation worlds do today.
   A second set of worlds, the holdout, gives the reported score of each checkpoint.
   No selection step reads the holdout score.

### Run records

The history row for each generation adds the mean score count of the elites and the age of the oldest elite.
A checkpoint row adds the holdout food with learning on and with learning off.
The run manifest records the selection mode, so the viewer and the reports can tell the modes apart.

### Order of work

Each step is one pull request.

1. Add the rank score, the fitness memory, and random placement to `scenarios/evolve.py`, `scenarios/stage_runner.py`, and `scenarios/foraging_eval.py` behind one flag.
   Test the rank score on ties, the memory across three generations, and the placement permutation for a fixed key.
   Test that the default mode gives the same population as before for the same key.
2. Add the candidate rule and the holdout worlds to the checkpoint path, with the new history fields.
3. Run Stage 1 with both modes on the same seeds.
   Accept the new mode as the Stage 1 default only if the holdout food rises across generations where the default mode stays level.
   Compare the correlation of the selection score with the holdout food in both modes.
4. Move the other stages to the new mode one at a time, each with its own comparison.

This record does not decide these related changes. Each needs its own measurement after step 3.

- More lives for each genome in the same step budget.
  A dead agent that starts a new life changes the episode rules of ADR 0022.
- A mutation that changes only some of the values of a child.
- Tournament selection with `crossover_growing`, which Stage 1 does not call today.
- A check of the food count in `step_world`.
  The count comes before the energy limit, so food eaten at full energy can add fitness and no energy.
  No test confirms this yet.

## Alternatives considered

- **More worlds for each genome.** Twice the seeds cost twice the time and lower the noise by a factor of 1.4.
  The fitness memory gets the same samples from generations that the run already pays for.
- **Evaluate the elites again each generation on extra worlds.**
  [Such and others](https://arxiv.org/abs/1712.06567) score the ten best genomes on 30 more episodes to find the true elite.
  The method works, but each extra episode here is a full world of 4,000 steps.
- **Standard scores in place of ranks.** A standard score keeps the size of a lead, but one large outlier still decides a seed.
  [Salimans and others](https://arxiv.org/abs/1703.03864) use ranks for the same reason.
- **Fixed training worlds.** Scores become comparable across generations, but the population fits those worlds.
  The four fixed evaluation worlds already show this risk.
- **A larger population with the same elite share.** The noise for each genome stays the same, and the cost grows with the population.
- **Novelty or quality diversity search.** These methods answer a deceptive fitness landscape.
  The evidence here points to noise first. Diversity methods also need a fitness estimate that they can trust.
- **Larger worlds first.** [ADR 0025](0025-shared-large-worlds.md) gives agents more to learn after foraging.
  Agents in the measured run starve before they use the default world, so a larger world does not lift this limit.

## Consequences

### Positive

- A good genome survives an unlucky generation, and a lucky genome loses its place after more scores.
- The reported champion score is an estimate that selection did not bias.
- Scores are comparable across generations, so a history curve shows progress and not the richness of the worlds.
- The change is small and stays in the scenario layer. The physics and the brains do not change.

### Negative and risks

- A rank score ignores the size of a lead. A genome that finds five times the food gains the same as one that finds a little more.
- Ranks depend on the other genomes. The mean score of an old elite mixes generations with different competitors.
- An old elite with a high mean score can hold its place for many generations and slow the turnover of the population.
  The age of the oldest elite in the history shows this.
- The holdout adds one more evaluation for each checkpoint.
- Results from the two modes are not comparable by training fitness. Only the food on the same holdout worlds compares them.
- No paired run has compared the new mode with the default mode. The numbers in the context come from one seed, and step 3 can show that this decision is wrong.
