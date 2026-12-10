---
type: How-To
title: "How to run an evolution"
description: "Shows how to run evolution without the viewer, read the learning curve, and continue a run."
status: active
tags:
  - training
  - evolution
  - benchmark
generated:
  by: human+agent
  at: "2026-11-30T00:00:00Z"
stale_after: "2027-05-30"
---

# How to run an evolution

The agents learn by evolution. Agents that find food live longer and have more children, and each child gets a mutated copy of the genome of its parent. The trainer runs this process without the viewer. It saves the population at fixed steps and scores each saved population on the food-v1 benchmark.

## Prerequisites

- Set up the venv and JaxLife as the `README.md` file shows. Apply all four patches in `patches/`.
- Stop other programs that use much GPU memory, or set `XLA_PYTHON_CLIENT_MEM_FRACTION` to share the GPU.

## Start a run

1. Run the trainer:

   ```bash
   .venv/bin/python -m evolutionary_neural_networks.train --steps 100000 --num-agents 64 --map-size 64 --log-dir runs/evo-1
   ```

2. Read the progress lines. Each line shows the step, the steps for each second, the number of agents of each brain type, and the time that remains.
3. To stop the run, push Ctrl+C. The trainer saves a snapshot of the last step and stops.

With 64 agents on a 64 by 64 map, the trainer runs about 800 steps for each second on the GPU. The score of one snapshot takes about 4 seconds. Each snapshot is about 34 MB, so a long run with many snapshots needs much disk space.

The world options are the same as the viewer options (`--world`, `--brains`, `--food-*`, `--seed`, `--num-agents`, `--map-size`).

| Option | Default | Meaning |
| :--- | ---: | :--- |
| `--steps` | 100,000 | World steps to run |
| `--chunk` | 256 | World steps in one compiled call and one metrics row |
| `--snapshot-every` | 10,000 | Save and score the population at each multiple of this step |
| `--bench-seeds` | 8 | food-v1 seeds for each snapshot. Use 0 to turn off the scores. |
| `--bench-agents` | 8 | Agents of each brain type that the benchmark scores |

## Read the results

The run directory holds these files:

| File | Contents |
| :--- | :--- |
| `config.json` | The world config, the brain types, and their shares |
| `metrics.jsonl` | One row for each chunk. The columns are the same as the viewer log. |
| `snapshots/stepNNNNNNNN.pkl` | The whole population at that step |
| `bench.jsonl` | One row for each snapshot: `food_<brain>` and `skill_<brain>` for each brain type and reference brain |
| `bench/stepNNNNNNNN.json` | The full food-v1 results for that snapshot |

The `bench.jsonl` file is the learning curve. If evolution works, `skill_<brain>` goes up from about 0 as the step goes up.

The trainer scores each snapshot on a small number of seeds, so a small change can be noise. Score an important snapshot again with more seeds. See [How to measure agent performance](measure-agent-performance.md).

## Continue a run

1. Find the last snapshot in `runs/evo-1/snapshots/`.
2. Start the trainer with `--load` and the same log directory:

   ```bash
   .venv/bin/python -m evolutionary_neural_networks.train --steps 100000 --load runs/evo-1/snapshots/step00100000.pkl --log-dir runs/evo-1
   ```

The world step continues from the step in the snapshot. The trainer adds rows to the end of the log files.

## After an extinction

If all agents die, the world adds new agents. With `--reseed evolved` (the default in the food world), the world adds children of the 4 agents that lived longest since the last refill (`--reseed-parents`). So evolution continues. With `--reseed random`, they are new random agents, and evolution starts again. Snapshots from before 2026-12-01 use `random` until you give `--reseed evolved`.

## Continue a run in a different food world

With `--load`, the trainer uses the world config of the snapshot. These options change it:

- `--food-spawn`, `--food-amount`, and `--food-decay`
- `--food-patches`, `--food-patch-radius`, and `--food-patch-move-every`
- `--reproduce-threshold` and `--reproduce-cost`
- `--reseed` and `--reseed-parents`

They change only how food and births work, so the population can continue. Use a new log directory, because `config.json` keeps the config of the first start.

```bash
.venv/bin/python -m evolutionary_neural_networks.train --steps 100000 --load runs/evo-1/snapshots/step00100000.pkl --food-decay 0.003 --log-dir runs/evo-1-sparse
```

To watch a population, start the viewer with `--load` and a snapshot.

## Choose genomes in the arena

In the open world, selection is indirect and noisy. The `es` command gives each genome its own fitness: the food that it eats alone in the food-v1 arena. Each generation runs the genomes on new training seeds, keeps the best genomes (the elites), and fills the population with their mutated children. The training seeds are never the benchmark seeds.

1. Start from a genome file, a snapshot, or fresh genomes:

   ```bash
   .venv/bin/python -m evolutionary_neural_networks.es --genomes runs/best-mem-mut01-s2-1M/genomes.npz --mut-std 0.03 --generations 300
   ```

2. Read the progress. `runs/es-<time>/log.jsonl` has one row for each generation. Every 10 generations (`--bench-every`), the 8 best genomes get validation scores on 32 held-out validation seeds (`food_rank0`, `food_top`, `share_top`, and `val_forager`; old `skill_*` fields stay for compatibility). At the end of the search, the final 8 best genomes also get scored once on the benchmark seeds 0 to 31 (`bench_food_rank0`, `bench_food_top`, `bench_share_top`, and `bench_forager`).
3. Use the result. `runs/es-<time>/genomes.npz` holds the latest elites, and `genomes-best.npz` holds the elites from the highest validation check. Start a new search from either file with `--genomes`. The file stores the next training seed, so a continued search never uses old training seeds again.

Other options: `--population` (default 256), `--elites` (default 32), `--seeds` (training seeds for each genome, default 8), and `--brain` (default `hebbian`, or `growing` for the stages 2 to 4 masked CTRNN). Give `--benchmark` to choose `food-v1`, `patch-v1` to `patch-v3`, `water-v1` to `water-v3`, `cue-v1`, `cue-mild-v1`, `cue-rand-v1`, `flip-v1`, or their `-64` (`patch-64-v2`, `water-64-v2`) variants. Pass a comma-separated list to `--benchmark` to train on mixed arenas (mean `food_share`), and `--held-out` to score one extra unseen arena at the end.

For `growing` genomes, `--grow-cost-synapse` and `--grow-cost-neuron` set per-step size energy costs. `--mut-add-conn`, `--mut-del-conn`, `--mut-add-neuron`, and `--mut-del-neuron` set structural mutation rates. `--speciate-reserve` (default 4) reserves elite slots for new network sizes. `log.jsonl` records `conns_top_mean` and `hidden_top_mean` at each validation check.

Pass `--archive-mode behavior` to reserve 8 of 32 elite slots for behavior representatives instead of the size bins. The search measures `move_rate`, `action_rate`, and `plast_delta` per genome in the rollout and groups genomes into population-relative quartile cells. Each generation logs `archive_cells_filled`, `archive_cells_seen`, and the `desc_move_*`, `desc_action_*`, and `desc_plast_*` ranges. The default `size` keeps the old behavior exactly.

For `hebbian` and `growing` genomes, each score in `log.jsonl` also has `food_top_learning_off` and `share_top_learning_off`: the score of the same genomes with plasticity turned off. If it is equal to `food_top`, the genomes are static solvers. With 256 genomes and 8 seeds, one generation runs 2,048 arenas.

## Put the food in patches

New food lands near patch centers. Since 2026-12-01, a new world has 8 patches that move.

| Option | Default | Meaning |
| :--- | ---: | :--- |
| `--food-patches` | 8 | The number of patch centers. With 0, food lands at random cells. |
| `--food-patch-radius` | 3 | How far the food spreads from a center, in cells |
| `--food-patch-move-every` | 500 | Each center jumps to a new place every this many steps on average. With 0, the patches stay. |
| `--food-patch-min-distance` | 12 | The least distance between two centers, in cells, at the start and after each jump |

```bash
.venv/bin/python -m evolutionary_neural_networks.train --steps 100000 --food-patches 0 --log-dir runs/random-food-1
```

These options also work with `--load`. Then the patches start on the first step. A snapshot from before 2026-12-01 keeps random food until you give `--food-patches`.

## Add lakes

With `--water-bodies L`, the map has L lakes. `--water-radius` sets their mean radius in cells (the default is 3).

An agent cannot move onto water. If a move ends on water, the agent keeps only the part along one axis that stays on land. So it slides along the shore. It still pays the energy for the whole move. No food stays on water, and agents start on land.

```bash
.venv/bin/python -m evolutionary_neural_networks.train --steps 100000 --food-patches 8 --water-bodies 12 --log-dir runs/lakes-1
```

Water has a higher move cost in the terrain view, so every brain can see it. For a water cell, the Hebbian brain gets a food input of minus one. So its genome does not change size, and a genome from a world without water acts as before on land.
