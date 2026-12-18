---
type: Reference
title: "Stage 1 foraging over 1,000 generations with eight agents and generation selection"
description: "Tracks foraging, survival, brain growth, holdout scores, and action rates over 1,000 Stage 1 generations with eight agents per world, one physics tick, and generation selection."
status: active
tags: [evolution, foraging, selection, survival]
generated:
  by: human+agent
  at: "2026-12-18T04:12:00Z"
sources:
  - id: adr-0013
    title: "ADR 0013: evolution curriculum in the material world"
    resource: ../adr/0013-matter-evolution-curriculum.md
  - id: adr-0022
    title: "ADR 0022: survival costs"
    resource: ../adr/0022-survival-costs.md
  - id: adr-0026
    title: "ADR 0026: selection under noisy fitness"
    resource: ../adr/0026-selection-under-noisy-fitness.md
stale_after: "2027-06-17"
---

# Stage 1 foraging over 1,000 generations with eight agents and generation selection

A 1,000-generation Stage 1 run with eight agents per world, one physics tick per step, and `--selection generation` finished in 49.8 minutes (`2,989.1 s`).
Training food peaked in generations 200 through 399 (`100.31`) and declined to `78.80` in generations 800 through 999.
Across all 1,000 generations, training `food_mean` showed almost no upward trend (`r = 0.069`), while `alive_frac` declined (`r = -0.342`) and brain size grew monotonically (`hidden_mean` `r = 0.942`, `synapses_mean` `r = 0.945`).

Post-run holdout checks on eight unseen worlds (`31000` through `31007`) show why replay looks like random wandering and early starvation.
The saved generation 158 champion (`best_genome.npz`) scored `113.13` mean food on holdout, ahead of `RandomAgent` (`6.88`) and `ReactiveForager` (`98.44`).
Its median stayed at `40.0`, and its average lifetime reached only `345.9` of `4,000` steps.
Action logs show that evolved agents move forward `93.8%` to `97.8%` of steps, turn `71.6%` to `81.3%` of steps, and output `eat` on `89.1%` to `93.3%` of steps.
By generation 999, holdout mean food fell to `77.50` for the final champion and `80.47` across the full population.

This run executes on clean revision `2738bab6958f76b7694530d026f432b62c852fad` (the `faster-block-passes` branch) with the [ADR 0022](../adr/0022-survival-costs.md) survival costs.
It disables inline validation, holdout, and `learning_off` controls during training, then evaluates saved checkpoints afterward with plasticity on.

## Run settings

| Setting | Value |
| :--- | :--- |
| Revision | `2738bab6958f76b7694530d026f432b62c852fad` (`dirty: false`) |
| Population / elites | `64` / `8` |
| Agents per world / groups | `8` / `8` |
| World grid / environment / spawn | `32 x 16 x 32` / `ecosystem` / `spread` |
| Steps / physics ticks / fluid flow | `4,000` / `1` / off (`--fluid-flow` omitted) |
| Train seeds / run seed | `4` / `0` |
| Selection / mutation std / survival weight | `generation` / `0.05` / `0.05` |
| Generations / wall time | `1,000` / `2,989.1 s` (steady mean `2.95 s` per generation) |
| Inline validation / knockout | Disabled during training (`stage1_pass: null`) |

The run saves `best_genome.npz` by peak single-generation training fitness, `final_genome.npz` at generation 999, and `population.npz` every 25 generations.

## Training progression across 1,000 generations

Each row averages 200 generations on four rotating `32 x 16 x 32` training worlds.
The hidden count excludes the retina and all 13 outputs.
Every generation records `hidden_near_cap_frac = 0.00`.

| Generations | Train `food_mean` | Train `food_best` max | Train `alive_frac` | Hidden mean (max) | Synapses mean (max) | Mean `train_s` | Mean `train_steps_frac` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–199 | 72.29 | 1,555.0 | 0.080 | 4.00 (9) | 25.84 (40) | 3.35 s | 0.309 |
| 200–399 | 100.31 | 985.0 | 0.081 | 6.61 (10) | 40.09 (47) | 3.08 s | 0.302 |
| 400–599 | 95.69 | 1,170.0 | 0.079 | 11.50 (17) | 47.00 (59) | 2.95 s | 0.288 |
| 600–799 | 94.91 | 1,080.0 | 0.079 | 13.89 (23) | 56.00 (71) | 2.96 s | 0.288 |
| 800–999 | 78.80 | 1,015.0 | 0.072 | 19.13 (24) | 62.00 (76) | 2.50 s | 0.240 |

Across all 1,000 generations, training `food_mean` averages `88.40` and peaks at `178.52` on generation 235.
Single-agent training `food_best` peaks at `1,555.0` on generation 158 (`best_train_fitness = 1,639.64`).
Generation index correlates strongly with brain size (`hidden_mean` `r = 0.942`, `synapses_mean` `r = 0.945`), weakly with `food_mean` (`r = 0.069`), and negatively with `alive_frac` (`r = -0.342`).
The saved generation 158 champion holds 6 active hidden neurons and 28 active synapses.
The generation 999 champion holds 20 active hidden neurons and 66 active synapses.

## Holdout scores and baselines

Post-run evaluation tests the saved checkpoints and both [ADR 0013](../adr/0013-matter-evolution-curriculum.md) scripted baselines on eight [ADR 0026](../adr/0026-selection-under-noisy-fitness.md) holdout worlds (`31000` through `31007`).
Every holdout world runs eight agents, one physics tick, no fluid flow, and 4,000 steps.
Each clone entry tiles one genome across all eight slots per world (64 agent lives total).
The `pop_gen999` entry groups all 64 final genomes into eight worlds of eight agents per seed (512 agent lives total).

| Policy | Mean food | Median food | Max food | Lives with `< 1` food | Mean `alive_frac` | Mean lifetime (steps) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `RandomAgent` | 6.88 | 0.0 | 100.0 | 81.2% | 0.043 | 172.8 |
| `ReactiveForager` | 98.44 | 60.0 | 640.0 | 35.9% | 0.147 | 587.6 |
| `best_gen158` (clone x8) | 113.13 | 40.0 | 860.0 | 37.5% | 0.086 | 345.9 |
| `final_gen999` (clone x8) | 77.50 | 10.0 | 1,040.0 | 50.0% | 0.068 | 270.6 |
| `pop_gen999` (8 groups x8) | 80.47 | 20.0 | 1,240.0 | 46.7% | 0.069 | 276.5 |

`best_gen158` beats `RandomAgent` by `16.4` times and beats `ReactiveForager` by `1.15` times on holdout mean food, but trails `ReactiveForager` on median food (`40.0` vs `60.0`) and mean lifetime (`345.9` vs `587.6` steps).
Between generation 158 and generation 999, holdout mean food drops by `31.5%`, median food drops from `40.0` to `10.0`, and zero-food lives rise from `37.5%` to `50.0%`.

## Why agents appear to wander and starve

Action logs over the first 400 steps of all eight holdout worlds contrast the evolved strategy with `ReactiveForager`.
Move rate counts steps where body position changes; forward and turn rates count steps where the magnitude of logit 1 or logit 0 exceeds `0.33`.

| Policy | Alive agent-steps | Moved | Forward logit | Turn logit | `eat` | `none` | `dig` | `push` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `best_gen158` | 17,356 | 80.4% | 93.8% | 71.6% | 93.3% | 1.6% | 1.7% | 1.9% |
| `final_gen999` | 15,094 | 89.7% | 97.8% | 81.3% | 89.1% | 7.0% | 1.3% | 1.2% |
| `ReactiveForager` | 23,614 | 9.6% | 8.1% | 3.5% | 85.4% | 14.6% | 0.0% | 0.0% |

Three mechanisms explain the behavior seen in viewer replay:

1. **Blind sweep and eat spam.** Evolved genomes move on `80.4%` to `89.7%` of steps while selecting `eat` on `89.1%` to `93.3%` of steps.
   They rely on high-speed coverage to hit edible cells (`seed`, `plant`, `fruit`) instead of conserving energy until they see food.
   `ReactiveForager` moves on only `9.6%` of steps, avoids paying `move_cost = 0.35` on empty ground, and lives `1.7` to `2.2` times as long.
2. **Short starvation window with eight competing agents.** With `initial_energy = 100`, `life_cost = 0.25`, `move_cost = 0.35`, and `starve_damage = 4.0`, an agent that moves without finding food depletes energy near step 167 and dies near step 192.
   Each `32 x 16 x 32` ecosystem starts with roughly 32 `plant`, 8 `seed`, and 5 `fruit` cells for eight agents.
   Spawn luck therefore dominates each life.
   On generation 158 world 0 (`seed 632`), `best_gen158` averages `7.5` food and six of eight agents starve between steps 190 and 203.
   On world 1 (`seed 633`), the same genome averages `127.5` food.
3. **Noisy selection and brain bloat.** Under `--selection generation`, elites come from one noisy four-seed draw with no fitness memory or uncertainty penalty ([ADR 0026](../adr/0026-selection-under-noisy-fitness.md)).
   Lucky spawns near fruit patches overwrite steadier policies, while structural mutations keep adding unused hidden neurons and synapses through generation 999.

## Implications for next runs

- **Switch from `generation` to `memory` selection.** Pair this setup with `--selection memory` and LCB ([ADR 0026](../adr/0026-selection-under-noisy-fitness.md)) to test whether elite retention stops post-generation-300 drift and brain bloat.
- **Test food layout and action costs.** Check `--environment patchwork` ([ADR 0025](../adr/0025-shared-large-worlds.md)) or energy costs on missed `eat` actions so visual steering beats blind sweeping.
- **Keep plasticity claims scoped.** Because this run omits `learning_off` controls (`stage1_pass: null`), it does not test whether in-life plasticity drives the `best_gen158` score.

## Verification

Git ignores `runs/`, so the raw JSONL and genome archives stay local.
Run this snippet from the repository root against a local output directory matching `runs/stage1-8agents-1tick-1000g-s0-2738bab-train-only-2` to recompute the 200-generation table and correlations:

```bash
.venv/bin/python - <<'PY'
import json, math, statistics
from pathlib import Path

root = Path("runs/stage1-8agents-1tick-1000g-s0-2738bab-train-only-2")
rows = [json.loads(line) for line in (root / "history.jsonl").read_text().splitlines()]
assert len(rows) == 1000

def corr(xs, ys):
    mx, my = statistics.mean(xs), statistics.mean(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(
        sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)
    )

print("corrs:", round(corr([r["gen"] for r in rows], [r["food_mean"] for r in rows]), 3),
      round(corr([r["gen"] for r in rows], [r["alive_frac"] for r in rows]), 3),
      round(corr([r["gen"] for r in rows], [r["hidden_mean"] for r in rows]), 3),
      round(corr([r["gen"] for r in rows], [r["synapses_mean"] for r in rows]), 3))
for lo in range(0, 1000, 200):
    seg = rows[lo:lo + 200]
    print(f"{lo:3d}-{lo + 199:3d}", round(statistics.mean(r["food_mean"] for r in seg), 2),
          round(max(r["food_best"] for r in seg), 1),
          round(statistics.mean(r["alive_frac"] for r in seg), 3),
          round(statistics.mean(r["hidden_mean"] for r in seg), 2),
          round(statistics.mean(r["synapses_mean"] for r in seg), 2))
PY
```
