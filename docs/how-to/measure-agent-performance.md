---
type: How-To
title: "How to measure agent performance"
description: "Shows how to read the run metrics, save a population, and score agents with the food-v1 benchmark."
status: active
tags:
  - metrics
  - benchmark
  - viewer
generated:
  by: human+agent
  at: "2026-11-30T00:00:00Z"
stale_after: "2027-05-30"
---

# How to measure agent performance

Use two kinds of measurement:

- **Run metrics** show what happens in the evolving world. The world changes as the population changes, so these values are not a fixed score.
- **The food-v1 benchmark** puts one agent at a time in a fixed arena on fixed seeds. Use it to compare brains and runs.

## Prerequisites

- Set up the venv and JaxLife as the `README.md` file shows. Apply all four patches in `patches/`. Patch `0003` adds the food and death data that the metrics use. Patch `0004` makes the arena about 15 times faster, with the same results.

## Read the run metrics

1. Start the viewer. It logs to `runs/viewer-<time>/` unless you give `--log-dir` or `--no-log`:

   ```bash
   .venv/bin/python -m evolutionary_neural_networks.viewer --num-agents 64 --map-size 64 --log-dir runs/my-run
   ```

2. Read the **History** charts on the page. Each brain type has its own colour.
3. Read the full log in `runs/my-run/metrics.jsonl`. Each line is the mean over one update.

| Column | Meaning |
| :--- | :--- |
| `count_<brain>` | Living agents of this brain type |
| `food_per_agent_<brain>` | Food that each living agent of this type eats in one step |
| `energy_<brain>`, `age_<brain>` | Mean energy and mean age of the living agents of this type |
| `births_<brain>`, `deaths_<brain>` | Births and deaths of this type in one step. Births include random replacement agents. |
| `food_eaten`, `food_per_agent` | Food that all agents eat in one step, in total and for each living agent |
| `births`, `deaths`, `death_age` | Births and deaths in one step, and the mean age at death |
| `num_agents`, `mean_energy`, `average_age` | JaxLife's own population metrics |

Rows with `"event"` record a start or a reset. The `epoch` value goes up after each reset.

## Save a population

1. Click **Save** in the viewer.
2. Find the file in `runs/my-run/snapshots/`. The file holds the whole world state: all agents, genomes, and terrain.
3. To continue from the file, start the viewer with `--load runs/my-run/snapshots/<file>.pkl`.

A snapshot is a pickle file. Load only files that you made.

## Run the food-v1 benchmark

1. Score a saved population:

   ```bash
   .venv/bin/python -m evolutionary_neural_networks.bench --snapshot runs/my-run/snapshots/<file>.pkl
   ```

2. Without `--snapshot`, the benchmark scores fresh, unevolved genomes of each brain type. Use these scores as the starting point.
3. Read the table that the command prints, and the full results in `runs/bench-<time>/results.json`.

The benchmark does these steps:

- It takes up to 16 living agents of each brain type (`--agents-per-type`).
- It puts each agent alone in a 32 by 32 food arena. The food value is the same as in the food world. For each cell, the arena gets the same new food as the food world: 4 items for each 4,096 cells in each step. But the food in the arena does not decay.
- The agent can move and eat. It cannot reproduce.
- It runs 400 steps (`--steps`) on 32 fixed seeds (`--seeds`). The seeds start at 1,000,000, so they do not overlap the seeds of evolving worlds.
- It runs three reference brains on the same seeds:
  - **random:** random outputs (the floor).
  - **still:** does nothing (the cost of living alone).
  - **greedy:** goes to the nearest visible food and eats it (a practical ceiling).

| Result | Meaning |
| :--- | :--- |
| `food` | Food that the agent eats in the arena. This is the main score. |
| `steps_alive` | Steps until the agent dies, at most `--steps` |
| `skill` | The food score on a scale from random (0) to greedy (1) |
| `food_vs_random`, `food_vs_greedy` | Paired differences on the same seeds, with a 95% confidence interval |
| `food_first_half`, `food_second_half` | Food in the first and second half of the arena. A brain that learns during its life eats more in the second half. |
| `per_agent` | The food and skill of each scored agent, with its slot in the world |

### The patch-v1 benchmark

Give `--benchmark patch-v1` to use a different arena. The food has the same value and comes at the same rate, but it lands in 2 patches. Each patch jumps to a new place every 100 steps on average, so it moves about 4 times in 400 steps. Food at the old place goes away at 1% for each step. To eat well, an agent must find a patch, stay at it, and find the new place after a jump. The world changes during a life, so learning and memory can help here.

`patch-v2` and `water-v2` are `patch-v1` and `water-v1` with the two patch centers always at least 10 cells apart. In `patch-v1` and `water-v1`, the two patches can overlap.

`--benchmark water-v1` is `patch-v1` with 3 lakes of mean radius 3 cells. Agents cannot enter the lakes, so they must go around them to reach a patch. The greedy brain does not plan a path, so it can get stuck at a shore.

Each score in an arena with patches must also show the score with all learning off (see "Arena selection" in [How to run an evolution](run-an-evolution.md)). If the two scores are the same, learning adds nothing.

## Save the best brains

A genome file holds only the genomes of some agents, not the world. It is much smaller than a snapshot (about 2 KB for each Hebbian agent).

1. Score all living agents and save the genomes of the 8 agents that eat the most food:

   ```bash
   .venv/bin/python -m evolutionary_neural_networks.bench --snapshot runs/my-run/snapshots/<file>.pkl --agents-per-type 64 --save-genomes 8
   ```

2. Find `genomes.npz` next to `results.json`.
3. Read it in Python with `snapshot.load_genomes(path)`. The result has `genome_params` (one row for each agent), `agents` (slot, brain type, food, and skill), `config`, `brain_types`, and `meta` (the source snapshot, its step, and the benchmark seeds).

The command saves only agents that it scored. Without `--agents-per-type 64`, the benchmark scores at most 16 agents of each brain type, chosen at random.

The file keeps the genome: for a Hebbian agent, the learning rule. It does not keep what the agent learned during its life. Each new life starts with zero weights, so the genome is enough to make the same brain again. The world config is in the file because a genome fits only a world with the same brain types, sizes, and observations.

A genome file does not use pickle, so it is safe to open.

## Rules for comparisons

- Compare brains only on the same seeds and the same benchmark name (`food-v1`).
- A change to the arena values in `bench/arena.py` needs a new benchmark name.
- Record each result and decision in the project's results log.
