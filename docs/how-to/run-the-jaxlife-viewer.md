---
type: How-To
title: "How to run the JaxLife viewer"
description: "Shows how to run a JaxLife world and watch it in a browser on localhost."
status: active
tags:
  - jaxlife
  - viewer
  - visualization
generated:
  by: human+agent
  at: "2026-11-30T00:00:00Z"
stale_after: "2027-05-30"
---

# How to run the JaxLife viewer

**Scope:** Legacy JaxLife 2D world.
New work uses the 3D material world.
See [How to use the physics sandbox](use-the-physics-sandbox.md) for the material-world counterpart.

To see the world of a training run, use the **World** panel of the experiment dashboard. See [How to use the experiment dashboard](use-the-experiment-dashboard.md). Use the viewer directly only to watch a new world without a training run.

The viewer runs a JaxLife world on the GPU and shows it in a browser.
The server and the page are in `src/evolutionary_neural_networks/viewer/`.

## Prerequisites

- Set up the venv as the `README.md` file shows.
- Clone JaxLife in `vendor/jaxlife`, and apply all patches in `patches/` as the `README.md` file shows.
- Run `scripts/link_jaxlife.sh` once for each venv.

## Steps

1. Start the server from the repository root:

   ```bash
   XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 .venv/bin/python -m evolutionary_neural_networks.viewer --num-agents 64 --map-size 64
   ```

2. Open `http://localhost:8080` in a browser. WSL2 forwards the port to Windows. Port 8080 stays reserved for the owner live viewer. Pass `--port 8091` or a higher value when that viewer runs.
3. Wait for the status to change from `compiling` to `running`. The first compile takes about 45 seconds.
4. Scroll on the map to zoom, and drag to pan. Double-click the map or click **Reset view** to see the full map.
5. Choose a terrain layer in the **Layer** menu. Move the pointer over the map to read the value of a cell.
6. Click an agent to see its brain type, energy, age, and last action. The page follows the agent from tick to tick.
7. Use **Pause**, **Step**, **Steps/tick**, and **Reset** to control the world. These controls act within about 8 world steps and do not compile again.
8. Press `Ctrl+C` in the terminal to stop the server.

## Options

| Option | Default | Effect |
| :--- | :--- | :--- |
| `--port` | `8080` | Port of the server |
| `--host` | `127.0.0.1` | Interface to bind. Keep the default to stay on localhost. |
| `--steps-per-tick` | `4` | World steps between two snapshots |
| `--max-tps` | `30` | Highest number of snapshots each second. `0` means no limit. |
| `--num-agents`, `--num-bots`, `--map-size`, `--seed` | JaxLife defaults | World settings. A change needs a restart. |
| `--world` | `food` | `food`: food appears at random cells and stays. Agents can only move, eat, and reproduce. `jaxlife`: the original JaxLife world. |
| `--brains` | `lstm=0.5,mlp=0.5` | Brain types in one population, and their share of agents made from scratch. Types: `lstm`, `mlp`, `hebbian`, `random`, `still`, `greedy`. |
| `--food-initial`, `--food-spawn`, `--food-amount` | `256`, `4`, `32` | Food cells at the start, new food items in each step, and the energy in one item |
| `--food-decay` | `0.001` | Part of the food on each cell that goes away in each step. Use `0` for no decay |
| `--reproduce-threshold`, `--reproduce-cost` | `96`, `48` | Food world: the energy an agent needs to have a child, and the energy that the parent pays. The cost must be more than the start energy of a child (32). |
| `--log-dir`, `--no-log` | `runs/viewer-<time>` | Where to write metrics and snapshots, or no logs |
| `--load` | none | Start from a saved snapshot |
| `--arena` | none | Show one benchmark arena episode of the genomes in a genome file of an evolution search (`genomes.npz`). The viewer does not use the world options. It stops at the end of the episode. |
| `--arena-rank`, `--arena-seed` | `0`, `0` | `--arena`: the genome to show (`0` is the best) and the benchmark seed of the episode. Seed `s` shows the same episode that the benchmark scores for seed `s`. |
| `--arena-benchmark` | the benchmark of the file | `--arena`: the arena to show |

## Troubleshooting

- **The server prints that JaxLife is not importable:** Run `scripts/link_jaxlife.sh`.
- **The status shows `error`:** Read the traceback in the terminal.
- **The world is slow:** JaxLife makes a full copy of the world changes for each agent and each bot. A 64 by 64 map with 64 agents runs at about 17 steps each second on an RTX 5070 Ti Laptop GPU. Use a smaller map or fewer agents.
