---
type: Reference
title: "Stage 1 foraging over a six-hour budget"
description: "Compares three new foragers with an earlier champion on four shared worlds."
status: active
tags: [evolution, foraging, survival]
generated:
  by: human+agent
  at: "2026-12-16T12:19:00Z"
sources:
  - id: campaign
    title: "Stage 1 campaign data"
    resource: https://github.com/SlyDucc/bruh/blob/aaebe895828195e8bbaa5b15289045745421bada/experiments/results/stage1-six-hours-142d983/campaign.json
stale_after: "2027-06-16"
---

# Stage 1 foraging over a six-hour budget

The earlier champion, seed 2001, collected the most food and lived longest on average.
Seed 7001 led the new champions in both measures.
Seed 6001 gained the most food from learning among the new champions.

## Shared holdout

The [holdout](https://github.com/SlyDucc/bruh/blob/aaebe895828195e8bbaa5b15289045745421bada/experiments/results/stage1-six-hours-142d983/holdout.json) used worlds 31000 through 31003.
Each world held four copies of one agent for up to 4,000 steps.
Each entry used the same four random keys from a split of key 31000.
Food and lifetime are means per agent. The last two columns count lives that reached each step.
The [learning control](../adr/0013-matter-evolution-curriculum.md) disables learning in the same genome.

| Agent | Food | Food with learning off | Mean steps | 1,000 | 4,000 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Earlier 2001 | 647.50 | 127.50 | 916.6 | 5/16 | 1/16 |
| 7001 | 451.25 | 335.00 | 647.4 | 5/16 | 0/16 |
| 6001 | 352.50 | 55.00 | 594.2 | 3/16 | 0/16 |
| 5001 | 186.25 | 121.25 | 408.4 | 2/16 | 0/16 |
| Reactive | 45.00 | — | 417.9 | 0/16 | 0/16 |
| Random | 32.50 | — | 209.4 | 0/16 | 0/16 |

Seed 6001 collected more food with learning on in all four worlds.
Seed 7001 beat 2001 in two worlds but scored only 65 against 1,070 in the fourth.
These estimates cover only four layouts. Agents in each world share resources.

Only one of the 48 new champion lives reached 2,000 steps.
Energy reached zero or less at death in 45 lives. Other damage can occur on the same step.

## Selection and brain size

The [campaign](https://github.com/SlyDucc/bruh/blob/aaebe895828195e8bbaa5b15289045745421bada/experiments/results/stage1-six-hours-142d983/campaign.json) recorded 135 generations.
Seeds 5001 and 6001 reached their time limits. Both retained their best genomes.
Only seed 7001 wrote a final summary. The shared holdout finished for all entrants.

Every fifth generation, the runner tested the agent with the highest training fitness on four fixed evaluation worlds.
It kept the highest evaluation food score. Generation numbers start at zero.
The [counts](https://github.com/SlyDucc/bruh/blob/aaebe895828195e8bbaa5b15289045745421bada/experiments/results/stage1-six-hours-142d983/brain_sizes.json) come from the saved champions.
The hidden count excludes the retina and all 13 outputs.

| Seed | Generations | Best generation | Evaluation food | Hidden neurons | Synapses |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 5001 | 47 | 30 | 215.08 | 3 | 25 |
| 6001 | 43 | 40 | 397.27 | 1 | 14 |
| 7001 | 45 | 25 | 309.06 | 2 | 17 |

## Late training

Each pair compares the preceding ten generations with the final ten.
These population means use rotating training worlds.

| Seed | Food | Lifetime in steps | Hidden neurons | Synapses |
| :--- | :--- | :--- | :--- | :--- |
| 5001 | 126.60 → 139.24 | 324.55 → 329.46 | 2.98 → 3.53 | 24.77 → 25.71 |
| 6001 | 179.20 → 186.73 | 432.17 → 416.94 | 1.03 → 0.83 | 17.41 → 14.09 |
| 7001 | 262.38 → 227.23 | 504.88 → 463.84 | 2.35 → 3.74 | 17.68 → 19.58 |

Seed 6001 improved from 276.17 to 397.27 in its last two evaluations.
Its population collected slightly more food but lived fewer steps on average.
One jump gives little evidence of sustained improvement.

Seed 7001 grew more hidden neurons while mean food fell.
No genome exceeded six of the 64 hidden slots.

## Run settings and data checks

The run used revision `142d983008b9e70788c2071fa04167964080d419` after [ADR 0022](../adr/0022-survival-costs.md).
A temporary runner added time limits and recorded survival, movement and energy use.
The archive contains results only. The standard Stage 1 command lacks that instrumentation.

The [summary](https://github.com/SlyDucc/bruh/blob/aaebe895828195e8bbaa5b15289045745421bada/experiments/results/stage1-six-hours-142d983/seed-7001/summary.json) records the common options.
The runner used these arguments for each seed, with output paths relative to the campaign directory.

```text
--seed SEED --fluid-flow --out-dir seed-SEED --gens 100000 --pop 64 --agents-per-world 4
--steps 4000 --grid 32 16 32 --seeds 4 --eval-seeds 4 --eval-every 5 --physics-ticks 4
--elites 8 --mut-std 0.05 --survival-weight 0.05
```

The [archive](https://github.com/SlyDucc/bruh/tree/aaebe895828195e8bbaa5b15289045745421bada/experiments/results/stage1-six-hours-142d983/) contains histories and baselines.
It includes brain sizes for all four champions and omits genome files.
It omits machine details and uses relative output paths.
Run this command from the repository root to check the late means, selection scores and holdout comparisons.

The command reads the archived results. Restore them first with `git archive aaebe89 experiments/results | tar -x`.

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
from statistics import mean

root = Path("experiments/results/stage1-six-hours-142d983")
holdout = json.loads((root / "holdout.json").read_text())
for path in sorted(root.glob("seed-*/history.jsonl")):
    rows = list(map(json.loads, path.read_text().splitlines()))
    best = max(rows, key=lambda row: row.get("eval_food_plastic", -1))
    print(path.parent.name, len(rows), best["gen"], best["eval_food_plastic"])
    for key in ("food_mean", "lifetime_mean", "hidden_mean", "synapses_mean"):
        print(key, [round(mean(r[key] for r in part), 2) for part in (rows[-20:-10], rows[-10:])])
for name, row in holdout.items():
    print(name, mean(row["by_world"]), row["lifetime_mean"], row["survival_1000"] * row["lives"])
PY
```
