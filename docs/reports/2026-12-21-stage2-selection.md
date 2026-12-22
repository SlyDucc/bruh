---
type: Reference
title: "Stage 2 selection, mutation, and training time"
description: "Compares P2I through P2K on food colors and records the first 42 generations of a full-world run."
status: active
tags: [evolution, learning, stage2, performance]
generated:
  by: human+agent
  at: "2026-12-22T04:11:00Z"
stale_after: "2027-06-22"
---

# Stage 2 selection, mutation, and training time

Scoring 16 finalists a second time raised mean color accuracy from 56.49% to 59.04% at equal evaluation cost.
The mean covers three seeds, one with almost no gain.
Fresh samples for the eight elites scored 1.35 points below the baseline.

Changing the eat connections and their learning rule together averaged higher than separate edits or random targets.
With three seeds, the 95% intervals for both comparisons include zero.

The full-world run used finalist selection and the standard mutation strategy.
It stopped after generation 41, too early to tell whether the color result transfers to foraging.

## How did the selection methods compare?

The [P2H task](2026-12-21-p2h.md) asks a stationary agent to accept or decline food after one reward or penalty.
A palette contains two colors and eight combinations of cue, feedback, and query.
Always eating gives 50% accuracy. Learning stayed on throughout.

Each search started from P2F, the evolved genome with 38 connections to the eat output that P2H also started from.
Each used 64 candidates, eight elites, and 100 updates.
Within a seed, strategies shared the starting population, training palettes, and standard mutation keys.
P2I spent 768 candidate–palette evaluations per round in each strategy.

Standard mutation adds Gaussian noise to the continuous parameters and keeps the structural edits.
P2H used a standard deviation of 0.035.
The Stage 2 runner defaults to 0.05. The values for P2I through P2K and seed 24 are not recorded here.

| P2I strategy | First sample | Fresh sample | Eligible for selection |
| --- | ---: | ---: | --- |
| Baseline | 64 × 12 | None | All 64 |
| Finalists | 64 × 8 | Top 16 × 16 | Top 16 from the first sample |
| Elites | 64 × 8 | Top 8 × 32 | All 64 |

Each fresh palette had the same weight as an original palette.
In the elite strategy, a runner-up could displace an elite on the strength of eight palettes.

## What changed on fresh palettes?

The seed columns show ordinary palette accuracy. The last three columns give means across seeds.
Tied palettes have equal red minus green values. Uniform palettes use independent RGB draws.
Each study tested 512 palettes per distribution. Compare rows within each study because test palettes differ.

| Study and strategy | Seed 41 | Seed 42 | Seed 43 | Ordinary | Tied | Uniform |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| P2I baseline | 57.30% | 55.57% | 56.62% | 56.49% | 54.86% | 54.07% |
| P2I finalists | 60.33% | 60.13% | 56.67% | 59.04% | 57.98% | 55.43% |
| P2I elites | 54.27% | 55.64% | 55.49% | 55.14% | 55.09% | 53.47% |
| P2J finalists | 61.40% | 60.30% | 57.76% | 59.82% | 57.86% | 55.85% |
| P2J separate edits | 59.35% | 60.45% | 56.10% | 58.63% | 56.55% | 55.13% |
| P2J paired edits | 65.84% | 63.11% | 60.69% | 63.22% | 61.87% | 58.71% |
| P2K finalists | 61.33% | 60.33% | 57.67% | 59.77% | 57.52% | 55.73% |
| P2K paired edits | 65.99% | 63.38% | 60.11% | 63.16% | 60.95% | 58.54% |
| P2K random targets | 55.42% | 55.91% | 59.28% | 56.87% | 55.62% | 54.79% |

The next table gives paired differences on ordinary palettes, in percentage points.
The intervals use a t distribution over three seeds. They describe the spread between seeds, not between palettes.

| Comparison | Seed 41 | Seed 42 | Seed 43 | Mean | 95% interval |
| --- | ---: | ---: | ---: | ---: | --- |
| P2I finalists minus baseline | +3.03 | +4.56 | +0.05 | +2.55 | −3.2 to +8.2 |
| P2J paired minus separate edits | +6.49 | +2.66 | +4.59 | +4.58 | −0.2 to +9.3 |
| P2K paired edits minus random targets | +10.57 | +7.47 | +0.83 | +6.29 | −6.1 to +18.7 |

All nine differences are positive, but every interval includes zero. Three seeds cannot show how often the gains repeat.
No checkpoint got all eight decisions right on any test palette.

P2J and P2K kept finalist selection. Both reused the P2I finalist checkpoints as controls.

P2J replaced all inputs to the eat output with four visual features of the item in front of the agent.
It drew new weights and reset the learning rule for that output.
Each generation applied both edits to the same 14 offspring or one edit each to two separate groups of 14.

Separate edits therefore changed 28 offspring per generation, and paired edits changed 14.
The difference between them can reflect that count as well as the pairing.

P2K tested the P2J paired checkpoints again on new palettes. It did not repeat the paired search.
Only the group with random targets was new.
Each paired edit chose an active neuron and one of 15 consecutive groups of four inputs.
Only **7 of 4,200** edits chose the P2J combination, with 2, 3, and 2 hits across the seeds.
This comparison changes both the choice of target and how often evolution tries that target.
It cannot show which of the two caused the difference.

## What happened in the full world?

P2C is an earlier Stage 2 lifetime run with seed 22. The experiment record gives its command.
Seed 24 started from the best P2C checkpoint at generation 430.
It ran 42 of 1,000 planned generations. Seeds 25 and 26 never started.

The runner scored 64 candidates on four world seeds, then the top 16 on eight fresh seeds.
It pooled the scores to choose eight parents. The second sample changed 3.24 of eight places per generation on average.

The lifetime task used 4,000 steps, eight color periods, and two opposite reward rules.
A separate 1,200-step foraging task measured survival. Each world had four agents.

Fitness equals the memory score plus 0.25 times the fraction of foraging steps alive.
The memory score measures food choices after the first taste under both rules.
Coverage measures how often agents made follow-up choices under both rules.

Every ten generations the leader faced the same eight validation seeds, 20000 through 20007.
The runner used these scores to choose checkpoints. No independent final test followed.

The Stage 2 lifetime evaluation always starts at seed 20000, and P2C also used eight validation seeds.
The same eight worlds therefore probably chose the generation 0 checkpoint, which can raise its score.
The highest mean fitness, 0.428 at generation 10, is the best of five checks and does not show a gain.

| Generation | Memory | Coverage | Fraction alive | Mean fitness |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.301 | 0.926 | 0.405 | 0.402 |
| 10 | 0.341 | 0.934 | 0.350 | 0.428 |
| 20 | 0.313 | 0.949 | 0.390 | 0.410 |
| 30 | 0.291 | 0.805 | 0.338 | 0.375 |
| 40 | 0.307 | 0.902 | 0.403 | 0.408 |

## How long did training take?

The table gives mean seconds per generation from the `generation_s` field for generations 2 through 41.
It excludes startup and separates the four generations that also ran validation.

In the PR 323 runner, the field also leaves out the history write and the step that breeds the next generation.
The seed 24 script is not in the repository, so its exact timing boundary is unknown.

| Run | Ordinary (36) | With validation (4) |
| --- | ---: | ---: |
| P2C, seed 22 | 11.57 | 15.34 |
| Finalists, seed 24 | 17.84 | 21.53 |

The second sample raised the training workload from 256 to 384 candidate–world seed pairs per generation.
Ordinary generations took about 54% longer in the second run.
The runs also differed in seed, starting genome, and source state. The timings cannot isolate the cost of selection.
Two seconds per generation remains a target. Neither run measured a speedup to that target.

## Experiment record

P2I through P2K and seed 24 used the brain and world code from the [PR 323 source][source].
That commit has no code for finalist selection, paired edits, or random targets. Untracked study scripts added them.
These commands need the original experiment scripts, checkpoints, and result files.
A clean checkout lacks those artifacts. Set `PYTHONPATH` to the `src` directory from that revision.

```bash
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
.venv/bin/python -u experiments/results/p2i/study.py
.venv/bin/python -u experiments/results/p2j/study.py
.venv/bin/python -u experiments/results/p2k/study.py
.venv/bin/python -u experiments/results/stage2-finalists/stage2.py --seed 24
```

Each study saved strategy and seed histories in CSV files and checkpoints in NPZ files beside its script.
Every ten generations, including zero, the leader faced 64 validation palettes starting at 1100000.
The checkpoint with the highest validation fitness entered the test.
Training palette seeds started at `1000000 + 10000 × (seed − 41) + 40 × generation`.
Test batches advanced by 32 from 1200000 for P2I, 1300000 for P2J, and 1400000 for P2K.
The tables use `test-{novel,tied,uniform}.npz` and P2K uses `edits-{41,42,43}.npy` for the target counts.

The timing rows use `history.jsonl` in `runs/p2c-lifetime-500g-s22/` and `runs/stage2-finalists-1000g-s24/`.
The latter directory holds the generation 10 checkpoint in `best_genome.npz`.
The eating cost, vision, physics tick, and capacity growth settings of seed 24 are not recorded here.
The P2C `summary.json` records the following command at commit `144c357` with local changes.

```bash
.venv/bin/python -u experiments/evolve/stage2.py --curriculum lifetime \
  --init-genome experiments/results/p2b-capacity/p2b-g20-h96.npz \
  --out-dir runs/p2c-lifetime-500g-s22 --seed 22 --gens 500 --pop 64 --agents-per-world 4 \
  --seeds 4 --eval-seeds 8 --eval-every 10 --physics-ticks 1 --vision-rays --vision-range 24 \
  --eat-cost 1.5 --steps 4000 --color-periods 8 --forage-steps 1200 --forage-weight 0.25 \
  --auto-grow --scale-connections --sparse-synapses
```

[source]: https://github.com/SlyDucc/bruh/tree/b42533cef70b1a7a2a965e90797f5bf256975376
