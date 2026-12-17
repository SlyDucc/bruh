---
type: Reference
title: "Stage 1 results after restarting seed 6001"
description: "Tracks food, survival and brain size over 127 generations after a restart from one champion."
status: active
tags: [evolution, foraging, survival]
generated:
  by: human+agent
  at: "2026-12-16T16:24:00Z"
sources:
  - id: run
    title: "Seed 6001 settings and ranking"
    resource: https://github.com/SlyDucc/bruh/blob/aaebe895828195e8bbaa5b15289045745421bada/experiments/results/stage1-6001-continuation/run.json
stale_after: "2027-06-16"
---

# Stage 1 results after restarting seed 6001

Generation 90 collected **11.2% more food** than the founding champion on the same four evaluation worlds.
None of the next 15 evaluations beat that score.
The population ended with more hidden neurons, less food and shorter lives than it had at the start.

The run stopped early after 4 hours, 33 minutes and 21 seconds of a ten-hour budget.
The [history](https://github.com/SlyDucc/bruh/blob/aaebe895828195e8bbaa5b15289045745421bada/experiments/results/stage1-6001-continuation/history.jsonl) covers generations 43 through 169.
The last evaluation at generation 165 scored 247.19.
The run had no independent holdout, so the gain on new worlds remains unknown.

## Champion scores

The [ranking](https://github.com/SlyDucc/bruh/blob/aaebe895828195e8bbaa5b15289045745421bada/experiments/results/stage1-6001-continuation/run.json) includes the founder from the
[six-hour experiment](2026-12-16-stage1-six-hours.md).
Every fifth generation, the runner tested the agent with the highest training fitness.
It ranked distinct genomes by mean food with learning on.
The control used the same genome with [learning off](../adr/0013-matter-evolution-curriculum.md).

| Generation | Food | Food with learning off | Hidden neurons | Synapses |
| ---: | ---: | ---: | ---: | ---: |
| 90 | 441.64 | 23.75 | 3 | 18 |
| 85 | 424.14 | 14.38 | 2 | 16 |
| 40 (founder) | 397.27 | 47.73 | 1 | 14 |

Generation 90 collected 18.6 times as much food with learning on as with learning off.

The [baselines](https://github.com/SlyDucc/bruh/blob/aaebe895828195e8bbaa5b15289045745421bada/experiments/results/stage1-6001-continuation/baselines.json) matched the earlier run.
The random agent scored 12.50 and the reactive agent scored 122.50.
Repeated selection on four worlds limits conclusions about other layouts.

## Population trends

Each row averages 20 generations on rotating training worlds.
The middle window ends at the record evaluation.
The hidden neuron count excludes the retina and output neurons.

| Generations | Food | Lifetime in steps | Hidden neurons | Synapses |
| :--- | ---: | ---: | ---: | ---: |
| 43–62 | 235.63 | 443.31 | 1.13 | 14.77 |
| 71–90 | 242.68 | 414.33 | 2.11 | 16.92 |
| 150–169 | 196.36 | 359.76 | 3.08 | 15.21 |

Only 49 of 32,512 training lives reached 4,000 steps.
No agent used more than six of the 64 hidden slots.
These averages cannot establish whether brain growth caused the decline.
Training layouts and the population both changed over time.

## Restart and checks

The earlier run saved its generation 40 champion and ended after generation 42.
The full population was unavailable.
The runner kept eight copies of that champion and mutated 56 offspring for generation 43.
It continued the training world sequence and kept the [survival costs](../adr/0022-survival-costs.md).
The run record gives the revision and training options. The archive excludes genome files.

Run this command from the repository root to check the scores, population means and survival counts.

The command reads the archived results. Restore them first with `git archive aaebe89 experiments/results | tar -x`.

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
from statistics import mean

root = Path("experiments/results/stage1-6001-continuation")
rows = list(map(json.loads, (root / "history.jsonl").read_text().splitlines()))
assert [r["gen"] for r in rows] == list(range(43, 170))
scores = [r for r in rows if "eval_food_plastic" in r]
assert [r["gen"] for r in scores] == list(range(45, 170, 5))
best = max(scores, key=lambda r: r["eval_food_plastic"])
print(best["gen"], best["eval_food_plastic"], scores[-1]["eval_food_plastic"])
keys = ("food_mean", "lifetime_mean", "hidden_mean", "synapses_mean")
for start in (43, 71, 150):
    window = [r for r in rows if start <= r["gen"] < start + 20]
    print(start, [round(mean(r[k] for r in window), 2) for k in keys])
print(sum(r["lives"] * r["survival_4000"] for r in rows), sum(r["lives"] for r in rows))
PY
```
