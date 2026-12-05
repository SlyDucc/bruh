---
type: How-To
title: "How to use the experiment dashboard"
description: "Shows how to start the dashboard, edit experiments, start and stop runs, and compare their learning curves."
status: active
tags:
  - dashboard
  - training
  - experiments
generated:
  by: human+agent
  at: "2026-11-30T00:00:00Z"
stale_after: "2027-05-30"
---

# How to use the experiment dashboard

The dashboard is a local web page. Use it to edit experiments, start training runs, and watch the results. It runs the trainer (`evolutionary_neural_networks.train`) for you. See [How to run an evolution](run-an-evolution.md) for the trainer.

## Prerequisites

- Set up the venv and JaxLife as the `README.md` file shows.

## Start the dashboard

1. Go to the project root.
2. Run the dashboard:

   ```bash
   .venv/bin/python -m evolutionary_neural_networks.dashboard
   ```

3. Open `http://localhost:8090` in a browser.

The dashboard accepts requests only from this computer. To use a different port, add `--port`.

## Make or edit an experiment

An experiment is a saved set of trainer options. The dashboard keeps each experiment in `experiments/<name>.json`. Add these files to git, so that the options of each result stay on record.

1. Click **+ New**, or click an experiment in the list.
2. Type a name and a description.
3. Set the options. An empty field uses the trainer default, which shows in grey. A field that you change shows in blue. Hover over a field to see its meaning.
4. Click **Save**. To keep the old version, click **Save as copy**.

The `mem_fraction` option sets the part of the GPU memory that the run can use. To run 2 or 3 experiments at the same time, keep it at 0.3 or less.

## Start a run

1. Open the experiment.
2. Click **Save and run**.

The dashboard starts the trainer as a separate process and writes its files to `runs/<experiment>-<time>/`. The run continues when you close the page or stop the dashboard. A new dashboard finds the run again. A tool that stops the dashboard together with all its child processes also stops the runs. Push Ctrl+C to stop only the dashboard.

## Watch a run

Click a run in the list. The run page shows these items:

- The status, the step, the steps for each second, and the time that remains.
- The food-v1 skill and food of each snapshot. This is the learning curve.
- The number of agents, food, energy, age, births, and deaths of each brain type.
- The trainer output.
- The world at each saved step (see the next section).
- The launch commands and the snapshots.

Write notes about the run in **Notes** and click **Save notes**. The notes go in `runs/<run>/run.json`.

## Watch an evolution search run

The run list also shows the runs of the evolution search (`evolutionary_neural_networks.es`). These runs have `log.jsonl` and `config.json` in their directory. The list shows `gen` and the generation, and the validation skill of the top genomes.

The run page of an evolution search run shows these items:

- The validation skill and food of the top genomes, at each `bench_every` generation.
- The training fitness of each generation.
- The number of connections and hidden neurons of the top genomes.
- The search output (`es.log`), if the run has it, and the search options.

The dashboard only shows these runs. It cannot start, stop, or continue them. A run shows as running when an `evolutionary_neural_networks.es` process writes to its directory through `--out`.

### Watch the agents of an evolution search run

The search keeps genomes, not worlds. The **Arena** panel puts the genomes back in the arena of their benchmark, and shows one episode in the world viewer.

1. Open an evolution search run.
2. In **Arena**, choose a genome file. `genomes-best.npz` has the genomes of the best validation check. `genomes.npz` has the genomes of the last generation.
3. Type a genome (`0` is the best) and a benchmark seed.
4. Click **Watch arena**, then click **Resume** in the viewer.

The arena holds copies of the genome, as in the search. If the search used `--group-mode mixed`, the arena holds the group of top genomes that the benchmark used for that seed. Seed `s` shows the same episode that the benchmark scores for seed `s`. The viewer stops at the end of the episode. To see a different episode, type a seed in the viewer and click **Reset**.

In the scout arenas (`scout-pred-v1`, `scout-pred-v2`, and `signal-cue-v1`), the agent in slot `0` is the scout. The viewer shows the scout with a cyan ring. A dashed square shows the cells that the scout sees. Click an agent to see its role.

## See the world of a run

The trainer saves the whole world at each snapshot: all agents, their genomes and state, the food, and the random state.

1. Open a run.
2. In **World**, choose a saved step.
3. Click **Show world**.

The dashboard starts the world viewer on that snapshot and shows it in the run page. The viewer starts paused at the saved state. Click **Resume** in the viewer to continue the simulation from that step. On the same code and computer, it shows what the run did after that step.

Only one world shows at a time, because each viewer uses GPU memory. A new choice stops the old viewer. The viewer stops when the dashboard stops. It uses port 8091; to change it, start the dashboard with `--viewer-port`.

## Stop or continue a run

- To stop a run, click **Stop**. The trainer saves a snapshot of its last step and stops.
- To continue a stopped or finished run, type a number of steps and click **Continue**. The run continues from its newest snapshot, in the same directory.
- To try changed options, click **Edit as new experiment**. The dashboard opens a new experiment with the options of the run.

## Compare runs

1. Choose the check boxes of the runs in the list.
2. Click **Compare**.

The page shows the food-v1 skill, the food, the number of agents, and the food for each agent of all the selected runs. All runs use the same benchmark seeds, so you can compare their curves at the same step.
