---
type: Reference
title: "Stage 1 foraging over 300 generations with memory selection"
description: "Tracks foraging, survival, elite age, and shared-world scores across 300 Stage 1 generations with lower confidence bound memory selection."
status: active
tags: [evolution, foraging, selection, survival]
generated:
  by: human+agent
  at: "2026-12-17T16:40:00Z"
sources:
  - id: issue-253
    title: "Issue 253: 300-generation Stage 1 results comment"
    resource: https://github.com/SlyDucc/bruh/issues/253#issuecomment-7812994476
  - id: pr-283
    title: "Pull request 283: stabilize memory selection with LCB"
    resource: https://github.com/SlyDucc/bruh/pull/283
stale_after: "2027-06-17"
---

# Stage 1 foraging over 300 generations with memory selection

A 300-generation Stage 1 run on seed 5001 raised training food by 4.5 times from the first 60 generations to the last 60.
Shared-world population food rose by 3.25 times over the same span.
Unseen holdout population food reached 23.20.

Lower confidence bound selection kept elites across generations and gave 96.7% of checkpoints at least three scores.
Single-candidate validation on four shared worlds remained noisy, so the saved generation 135 champion scored 0.00 on holdout worlds.

This run tests [pull request 283](https://github.com/SlyDucc/bruh/pull/283) on clean `main` at revision `246d5e62be07853a90ec7bbd5668e2761cbc9f07`.
It checks the elite-turnover risk in [issue 253](https://github.com/SlyDucc/bruh/issues/253) for [ADR 0026](../adr/0026-selection-under-noisy-fitness.md).
The run keeps the [ADR 0022](../adr/0022-survival-costs.md) survival costs and omits `learning_off` controls by default.

## Comparison with earlier seed 5001 runs

All three runs use seed 5001, `--fluid-flow`, `--selection memory`, and `--eval-mode shared` on a `64 x 16 x 64` evaluation grid.
The first run precedes pull request 283 and uses raw elite means with ungated survival ranks.
The second run is the 60-generation verification run in pull request 283.
The third run extends the same settings to 300 generations on merged `main`.

| Measure | Pre-fix 60 gens (`93eebcc`) | Pull request 283 (`11d7615`) | Main 300 gens (`246d5e6`) |
| :--- | ---: | ---: | ---: |
| Generations | 60 | 60 | 300 |
| Wall time in seconds | 2,451.9 | 2,431.4 | 12,409.2 |
| Mean training food (all gens) | 36.50 | 72.14 | 192.96 |
| Mean training food (last 60 gens) | 36.50 | 72.14 | 326.62 |
| Peak training `food_mean` | 123.52 (gen 13) | 179.69 (gen 58) | 628.28 (gen 298) |
| Peak training `food_best` | 1,085.0 (gen 3) | 1,255.0 (gen 58) | 2,540.0 (gen 266) |
| Mean `elite_age_max` (max) | 2.93 (6) | 6.17 (17) | 7.89 (25) |
| Mean `elite_scores_mean` | 1.49 | 2.34 | 2.80 |
| Evals (`gen >= 5`) with 3+ candidate scores | 10/12 (83.3%) | 10/12 (83.3%) | 58/60 (96.7%) |
| Selected checkpoint (`best_gen`) | 50 | 59 | 135 |
| Candidate validation food | 40.00 | 10.00 | 145.00 |
| Validation population mean / best | 5.00 / 50.00 | 8.91 / 90.00 | 26.09 / 255.00 |
| Candidate holdout food (rank) | 22.50 (0.738) | 7.50 (0.496) | 0.00 (0.411) |
| Holdout population mean / best | 6.33 / 35.00 | 11.76 / 70.00 | 23.20 / 177.50 |

Generations 0 through 59 of the 300-generation run match the 60-generation pull request 283 run.
Both record mean training food 72.14, peak `food_best` 1,255.0, mean `alive_frac` 0.090, and mean `elite_age_max` 6.17.

All three runs share the same scripted baselines on the four `64 x 16 x 64` evaluation worlds.
`RandomAgent` scores 8.75, and `ReactiveForager` scores 63.75.

## Population progression across 300 generations

Each row averages 60 generations on rotating `32 x 16 x 32` training worlds and the matching fifth-generation `64 x 16 x 64` shared validations.
The hidden count excludes the retina and all 13 outputs.
Every generation records `hidden_near_cap_frac = 0.00`, and every evaluation records `dead_outputs = 0`.

| Generations | Train `food_mean` | Train `food_best` max | Train `alive_frac` | Hidden mean (max) | Synapses mean | `elite_age_max` mean | Eval candidate mean / max | Eval `pop_mean` / `pop_best` max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–59 | 72.14 | 1,255.0 | 0.090 | 0.13 (2) | 17.06 | 6.17 | 0.83 / 10.0 | 6.80 / 155.0 |
| 60–119 | 102.39 | 1,155.0 | 0.097 | 0.45 (3) | 16.60 | 11.35 | 7.92 / 55.0 | 11.69 / 360.0 |
| 120–179 | 232.89 | 1,810.0 | 0.115 | 1.94 (4) | 18.67 | 7.58 | 40.00 / 145.0 | 17.86 / 315.0 |
| 180–239 | 230.73 | 1,875.0 | 0.111 | 2.17 (5) | 17.88 | 6.07 | 9.58 / 35.0 | 17.95 / 445.0 |
| 240–299 | 326.62 | 2,540.0 | 0.144 | 3.03 (6) | 17.82 | 8.27 | 23.85 / 130.0 | 22.14 / 585.0 |

Across all 300 generations, generation index correlates strongly with training `food_mean` (`r = 0.808`).
Across the 61 validation checkpoints, generation index correlates strongly with `eval_pop_food_mean` (`r = 0.818`).
Training `food_mean` also tracks `eval_pop_food_mean` closely (`r = 0.785`).
Shared-world `eval_pop_food_mean` peaks at 34.53 on generation 280 (`eval_pop_food_best = 585.0`) and averages 24.92 across generations 280 through 299.

Brain size grows smoothly without approaching the 64-neuron cap.
No genome exceeds 6 active hidden neurons or 25 active synapses in any generation.
The saved generation 135 champion holds 1 active hidden neuron and 17 active synapses.

## Elite stability and checkpoint selection

The review comment in [issue 253](https://github.com/SlyDucc/bruh/issues/253) warns that raw-mean memory selection evicts elites in 2.6 to 2.7 generations.
With `--lcb-weight 0.15`, `elite_age_max` averages 7.89 generations across the run and reaches 25.

Every evaluation from generation 60 through 299 (49 of 49) picks a candidate with at least three training scores.
Mean `candidate_score_count` reaches 5.79 across all 61 checkpoints and 9.00 across the final 20 generations.

Single-candidate validation under `--eval-mode shared` remains noisy despite that population progress.
Each validation world places all 64 agents into one `64 x 16 x 64` ecosystem world, so the candidate occupies one slot on four worlds.
Only 28 of 61 evaluations record candidate `eval_food_plastic` greater than 1.0.
Across the 61 checkpoints, `candidate_score_mean` correlates weakly with candidate `eval_food_plastic` (`r = 0.138`) and `eval_competitive_rank` (`r = 0.201`).

| Generation | Candidate eval food | Competitive rank | Validation `pop_mean` | Validation `pop_best` | Candidate score count |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 135 | 145.00 | 0.569 | 26.09 | 255.00 | 3 |
| 255 | 130.00 | 0.702 | 17.34 | 130.00 | 3 |
| 140 | 80.00 | 0.569 | 19.53 | 315.00 | 5 |
| 145 | 75.00 | 0.679 | 16.80 | 195.00 | 11 |
| 165 | 70.00 | 0.696 | 15.94 | 140.00 | 3 |

Generation 135 wins checkpoint selection with `eval_food_plastic = 145.00` (16.57 times random and 2.27 times reactive).
Its validation competitive rank is 0.569.

On the eight unseen holdout worlds (seeds 31000 through 31007), that generation 135 candidate scores 0.00 (`holdout_competitive_rank = 0.411`).
Its surrounding population averages 23.20 food (`holdout_pop_food_best = 177.50`, 2.65 times random) on those same holdout worlds.
Because checkpoint selection reads only one candidate on four shared worlds, a lucky spawn can beat stronger later populations.

## Limits and next checks

1. **No paired `generation` baseline yet:** Accepting [ADR 0026](../adr/0026-selection-under-noisy-fitness.md) as the Stage 1 default still needs a matched 300-generation `--selection generation` run on seed 5001.
2. **No `learning_off` knockout measurement:** This run skips `--with-knockout` per default, so `stage1_pass` stays `null` and the causal contribution of plasticity remains unmeasured here ([ADR 0013](../adr/0013-matter-evolution-curriculum.md)).
3. **Single-cluster shared validation:** Shared `ecosystem` worlds concentrate food in one biome cluster for 64 agents. Evaluating shared populations on `--environment patchwork` ([ADR 0025](../adr/0025-shared-large-worlds.md)) or selecting checkpoints by population or rank metrics can reduce single-slot variance.

## Run settings and verification

The run executed on revision `246d5e62be07853a90ec7bbd5668e2761cbc9f07` with this command from the repository root:

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.20 timeout -k 30s 8h .venv/bin/python -u experiments/evolve/stage1.py \
  --fluid-flow --selection memory --eval-mode shared --eval-grid 64 16 64 \
  --seed 5001 --seeds 4 --eval-seeds 4 --holdout-seeds 8 \
  --gens 300 --eval-every 5 --steps 4000 --pop 64 --agents-per-world 4 --elites 8 \
  --out-dir runs/stage1-s5001-shared-lcb-300g-246d5e6
```

Phase timings from `summary.json` and `history.jsonl`:

- Baselines: `105.19 s` total (`92.88 s` compile, `baseline_steps_frac = 0.20`).
- Training: `37.8 s` mean per steady generation (rising from `30.2 s` in gens 1–59 to `48.4 s` in gens 240–299 as `train_steps_frac` rises from `0.281` to `0.463`).
- End holdout (8 seeds): `109.11 s` total (`81.23 s` compile, `holdout_steps_frac = 0.40`).

Git ignores `runs/`, so the raw JSONL and genome files stay local.
Run this snippet against a matching local output directory to recompute the window means, correlations, and elite counts:

```bash
.venv/bin/python - <<'PY'
import json, math, statistics
from pathlib import Path

root = Path("runs/stage1-s5001-shared-lcb-300g-246d5e6")
rows = [json.loads(line) for line in (root / "history.jsonl").read_text().splitlines()]
ev = [r for r in rows if "eval_food_plastic" in r]
assert len(rows) == 300 and len(ev) == 61

def corr(xs, ys):
    mx, my = statistics.mean(xs), statistics.mean(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(
        sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)
    )

print("corrs:", round(corr([r["gen"] for r in rows], [r["food_mean"] for r in rows]), 3),
      round(corr([r["gen"] for r in ev], [r["eval_pop_food_mean"] for r in ev]), 3),
      round(corr([r["food_mean"] for r in ev], [r["eval_pop_food_mean"] for r in ev]), 3),
      round(corr([r["candidate_score_mean"] for r in ev], [r["eval_food_plastic"] for r in ev]), 3))
for lo in range(0, 300, 60):
    seg = [r for r in rows if lo <= r["gen"] < lo + 60]
    ev_seg = [r for r in ev if lo <= r["gen"] < lo + 60]
    print(f"{lo:3d}-{lo+59:3d}", round(statistics.mean(r["food_mean"] for r in seg), 2),
          round(statistics.mean(r["eval_pop_food_mean"] for r in ev_seg), 2),
          round(statistics.mean(r["elite_age_max"] for r in seg), 2))
PY
```
