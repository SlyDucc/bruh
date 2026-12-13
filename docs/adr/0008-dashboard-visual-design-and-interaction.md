---
type: ADR
title: "0008: dashboard visual design, run visualization, and manual interaction"
description: "Specifies a new visual design, run summary tiles, interactive charts, an arena replay view, run controls, and a world editor for the experiment dashboard."
status: superseded
tags:
  - architecture
  - dashboard
  - visualization
generated:
  by: human+agent
  at: "2026-12-09T00:00:00Z"
stale_after: "2027-06-09"
---

# ADR 0008: dashboard visual design, run visualization, and manual interaction

- **Status:** Superseded by [ADR 0015](0015-retire-legacy-2d-jaxlife-stack.md)
- **Date:** 2026-12-09
- **Changes:** Extends [ADR 0007](0007-dashboard-module-architecture.md). The module split stays. Page files are in `src/evolutionary_neural_networks/web/` ([ADR 0009](0009-group-code-by-use.md)).

## Context

The dashboard works, but it is hard to read, and it does not show the data that the experiments need.

- **Run view:** the important numbers are in 1 line of gray text. The 4 charts have no axis titles, no hover values, and no marks for the best generation or the reference scores (`random`, `forager`).
- **Charts:** `charts.js` draws on a canvas. A reader cannot read a value at a generation, and the page has no table of the values.
- **Arena viewer:** the viewer (`web/viewer.html`, 515 lines) runs a live world. It cannot go back in time. It does not show messages, hearing range, vision range, or the brain, so it cannot show signaling, the main open question of [ADR 0005](0005-cooperative-ecosystem-design.md).
- **Run control:** the dashboard can start, stop, and continue trainer runs. It shows evolution search runs as "read only". Runs on a remote GPU box start from the command line.
- **Look:** the page uses generic defaults: cards on all items, a blue tint on dark surfaces, and series colors that nobody checked for color blindness.

The user asked for a design that looks deliberate and not generic, and for this specification before any code.

## Decision

### 1. Design principles

Visual quality is the first priority of this work. Each step must look clean and finished before the next step starts.
Each pull request shows screenshots of each changed view: light mode, dark mode, and a narrow window (390 px).


The dashboard is a laboratory instrument, not a marketing page.

1. **The data is the loudest thing on the page.** Chrome (borders, panels, labels) stays quiet. Color is for data and for status only.
2. **Hierarchy comes from type, space, and alignment.** Do not put each item in a card. Use cards only for parts that the user can collapse or move.
3. **Density is good.** A researcher compares many numbers. Show more numbers at a smaller size, aligned in columns, and not fewer numbers at a large size.
4. **Each number has a unit or a reference.** Show "38.6 food (random 50.0, forager 441.3)", not "38.6".
5. **No decoration.** No gradients, shadows, glows, emoji, icons that only decorate, or animation that does not show a change in data.
6. **The same thing looks the same everywhere.** One run has one color in all charts. The scout has one mark in all views.

### 2. Visual system

All values are CSS custom properties in `web/css/tokens.css`. Other files use only the tokens.

- **Color:** use the reference palette of the `dataviz` skill (`references/palette.md`), light and dark. The tool checked that palette for color blindness and contrast on the surfaces `#ffffff` and `#191919`. The dashboard uses the same surfaces, so the checks stay valid.
  - Series: the 8 categorical slots, in their fixed order. A run keeps its slot while it is on the page. A 9th series goes into small charts or is not shown.
  - Status: `good`, `warning`, `serious`, `critical`, with an icon and a word. Run status (running, finished, stopped, failed) uses these colors and never a series color.
  - Dark mode uses its own values, not inverted light values. The page follows the system setting. A toggle in the header overrides it.
  - Change the palette only after you run `scripts/validate_palette.js` from the skill. That script needs Node.js.
- **Type:** the system sans font for all text. Numbers in tables and on axes use `tabular-nums`. Sizes: 12, 13, 15, 20, and 32 px. One weight for headings (600) and one for text (400).
- **Space:** a 4 px grid. Gaps of 4, 8, 12, 16, 24, and 32 px.
- **Lines:** 1 px hairlines for borders and grids. Radius 6 px on controls and 8 px on panels.

### 3. Run view layout

From top to bottom:

1. **Header row:** run name, status (icon and word), benchmark, start source, and actions (section 6).
2. **Summary tiles**, in 1 row that wraps on narrow screens:

   | Tile | Value | Context line |
   | :--- | :--- | :--- |
   | Generation | `126 / 600` and a thin progress bar | `5.2 s/gen · 41 min left` |
   | Best validation | food of the top genomes at the best check | `gen 100 · random 50.0 · forager 441.3` |
   | Last validation | food at the last check | change from the check before |
   | Training fitness | best fitness of the last generation | a sparkline of the last 50 generations |
   | Network | mean synapses and hidden neurons of the top genomes | change from generation 0 |
   | Social effect | `msg_zero` and `msg_shuffled` food drops, when an ablation file exists | "no ablation yet" if not |

   A tile has a label, a value, and 1 context line. The value is 20 px. A tile has no colored background.
3. **Charts** (section 4), in a grid of 2 columns on wide screens and 1 column on narrow screens.
4. **Arena replay** (section 5), collapsed until the user opens it.
5. **Notes, log, and run options**, in collapsible sections. The page shows them closed at first.

### 4. Charts

Replace the canvas charts in `charts.js` with an SVG line chart module, `web/chart/`.

- **Marks:** 2 px lines. Markers of 8 px only at validation checks. A 10% area wash between `fitness_mean` and `fitness_max`, to show the spread of the population.
- **Axes:** solid 1 px grid lines. Axis titles with units, for example "generation" and "food eaten per agent life".
- **Reference lines:** horizontal hairlines for `random` and `forager`, with a text label at the right end. A vertical hairline at the best validation generation.
- **Hover:** a vertical crosshair that snaps to the nearest generation. 1 tooltip shows all series at that generation, with the value first and the name second. The same tooltip shows on keyboard focus.
- **Linked charts:** hover on one chart moves the crosshair on all charts of the run.
- **Zoom:** drag on a chart to zoom to a range of generations. Double-click to reset. All charts of the run use the same range.
- **Legend:** always present for 2 or more series, with a line key. Click a legend item to hide or show the series.
- **Table view:** each chart has a "Table" toggle that shows the same values in a table.
- **Live update:** new rows add to the chart without a redraw of the full page. While data loads, the old chart stays.
- **Compare view:** the same module. Each run keeps its color slot. The y axis can show raw values or values relative to `forager` (forager = 1.0), because benchmarks differ.

Charts of a run:

| Chart | Series | Source |
| :--- | :--- | :--- |
| Validation food | top genomes, best genome, `forager` and `random` lines | `bench` rows |
| Training fitness | max, elites, and a band from mean to max | `log.jsonl` |
| Network size | synapses, hidden neurons, social-input synapses | `bench` rows |
| Signaling | `msg_std`, social-input synapses, ablation drops | `bench` rows and ablation files |

The signaling chart shows only for runs with `GROW_SOCIAL`.

### 5. Arena replay

A new view replaces the live viewer for evolution search runs. The live viewer stays for trainer runs.

#### Recording

- A new server job records 1 full episode (genome file, rank, seed) to `runs/<run>/replays/<file>-r<rank>-s<seed>.npz`.
- Each step stores: positions, energy, alive flags, last action, sent and heard messages, food per cell, and predator positions. Each step also stores the activity of the brain of each agent.
- The job uses `bench/replay.py`, so the episode is the same as the benchmark episode. The seed comes from the request, so a replay is reproducible.
- An episode of 400 steps with 4 agents on a 32 × 32 map is less than 5 MB. The page loads it once and then plays it locally.

#### Display

- **Map:** food as a 1-hue scale (light to dark) per cell. Agents as filled circles in their series color, with a short line for the direction of the last move. The scout has a ring. Predators have a different shape (a triangle), not only a different color.
- **Ranges:** for the selected agent, a square for the vision range and a circle for `HEAR_RANGE`.
- **Messages:** when an agent sends, an expanding ring shows the call. Ring opacity shows loudness. A line from the sender to each agent that hears the call shows the heard strength.
- **Trails:** the last 20 positions of each agent, as a fading line.
- **Timeline:** a scrubber under the map with marks for deaths, eating, and calls. Keys: space to play or pause, left and right arrows for 1 step, shift and arrows for 10 steps.
- **Message raster:** a strip under the timeline. 1 row for each agent and channel, 1 column for each step, with a diverging blue-to-red scale (gray at 0). The raster shows if calls follow events, for example the scout calls after it finds food.
- **Brain panel:** for the selected agent, a graph of the growing brain. Input, hidden, and output nodes in columns. Only active synapses. Line width shows weight, and node fill shows activity at the current step. Social inputs and message outputs are in their own groups, so a signaling path is easy to see.
- **Agent panel:** energy, age, food eaten, actions as bars, and the messages it sent and heard at the current step.

### 6. Manual interaction

Manual interaction has 2 levels: control of runs, and a world editor for arenas.

#### Map benchmarks

A saved map can become a benchmark. Evolution search runs and the compare view can then use it like the benchmarks in `bench/arena.py`.

- **Contents:** a map benchmark has a base benchmark (for example `recruit-v1`), the start terrain, and a few rule changes. The start terrain has food, poison, water, and patch centers. All other rules come from the base benchmark.
- **Each seed:** the arena starts from the saved terrain, not from random terrain. Agents and predators start at random land cells from the seed, as in the base benchmark. Food spawns, patch jumps, and other random events still come from the seed.
- **Water:** a map with water turns on the water rules, with no random lakes.
- **Files:** `src/evolutionary_neural_networks/bench/maps/<name>-v<N>.npz` and `<name>-v<N>.json`. Git tracks them, so a benchmark is part of the code. The JSON has the base benchmark, the rule changes, and a hash of the terrain.
- **Name:** `map:<name>-v<N>`. `bench/maps.py` adds each map to `BENCHMARKS` when the module loads.
- **Fixed:** the dashboard never changes a saved map benchmark. A change to a map makes version `N + 1`. A run stores the hash of its map, so each result points to one exact map.
- **Dashboard:** "Save as benchmark" in the editor writes the 2 files. The page then shows "new benchmark, not committed" until the user commits the files. The benchmark list of the evolution search form shows map benchmarks in their own group.
- **Tests:** the fast arena step must give the same result as `World.step` on each map benchmark, as for the other benchmarks.

#### Run control

- **Evolution search runs** get start, stop, and continue in the dashboard, as trainer runs have now. This needs a `start`, `resume`, and `stop` method in `kinds/es.py` and an option form from the `es` parser (`OptionSchema`).
- **Continue** fills the form with the options in `config.json`. It uses the last genome file and the next generation, as `resume_state` does. The user can change the number of generations only, so a continued run stays the same experiment.
- **Clone as new experiment** fills the form from a run, with a new output name.
- **Remote runs:** the dashboard can show runs from a remote box with an SSH tunnel, as now. A later change can add 1 or more remote run folders as sources. This ADR does not decide that.

#### World editor

The world editor changes an arena by hand: food, water, predators, agents, and world rules.
Each change makes a **branch**. The original replay does not change.

- **Where a branch starts:**
  - at the current step of a replay, or
  - at step 0 of a new arena: the benchmark config of the run, a seed, and an empty, random, or saved map.
- **When the user edits:** at any step, while the user pauses the branch. The edits apply at that step. Then the branch runs live, and the user can pause and edit again.

Tools, in a toolbar to the left of the map:

| Tool | Action | Notes |
| :--- | :--- | :--- |
| Food brush | Add food to cells, with an amount for each cell | Brush size 1, 3, or 5 cells. No food on water. |
| Poison brush | Add poison items | Only in arenas with `FOOD_CUES`. |
| Eraser | Delete food and poison from cells | |
| Water brush | Make cells water | Deletes the food on those cells. Does not put water under an agent. |
| Land brush | Make water cells land again | |
| Patch tool | Move a food patch center, or add or delete a center | Only in arenas with `FOOD_PATCHES`. |
| Predator tool | Put, move, or delete a predator | Only in arenas with predators. |
| Agent tool | Move or delete an agent, set its energy, or add an agent with a genome from the run | |
| Rules panel | Change a rule from this step: cue polarity, food spawn rate, food decay, hearing range, message cost | Only the rules that the step function reads each step. |
| Ablation panel | Turn off received messages (zero or shuffle), hormones, or plasticity | The same switches as `experiments/ablate_social.py`. |

The editor has no tool to control an agent by hand. The brains of the run always choose the actions of the agents.

Editor behavior:

- **Undo and redo** for edits that are not yet applied. After the branch runs, an edit is part of its history.
- **Keys:** 1 to 9 choose a tool. `[` and `]` change the brush size. Space plays or pauses. `Z` with Ctrl undoes.
- **Preview:** the brush shows its cells before a click. Water and land show their final look before the branch runs.
- **Edit list:** a panel lists each edit with its step. The user can delete an edit that is not yet applied.
- **Save map:** the user can save the terrain at a step (food, poison, water, patch centers) as a named map. A new branch can start from it.
- **Save as benchmark:** the user can make a saved map into a benchmark (section 6, map benchmarks).
- **Compare:** the page shows the branch and its parent side by side, with food eaten and alive agents for both.

Water rules:

- The step function stops agents from moving onto water, and keeps food off water, only when `WATER_BODIES > 0` (`world/setup.py`, `world/food.py`). In arenas without lakes, painted water would show but have no effect.
- So a branch with painted water turns on the water rules for that branch, with the same `WATER_MOVE_COST`. The branch then is not the same arena as the benchmark. The page shows this with a "modified rules" label.

Reproducible:

- Each branch stores its parent (replay or map), the start step, the seed, and the list of edits, each with its step.
- An edit never uses a random value. A brush stroke stores the cells it changed. An added agent stores its genome rank.
- The server can run the same branch again and get the same result.

### 7. Architecture

The module split of [ADR 0007](0007-dashboard-module-architecture.md) stays. New and changed modules:

| Module | Job |
| :--- | :--- |
| `web/css/tokens.css` | All color, type, and space tokens, light and dark. |
| `web/css/dashboard.css` | Layout and components. It uses only tokens. |
| `web/chart/` | The SVG line chart: scales, axes, marks, crosshair, tooltip, zoom, legend, table view. No other module draws charts. |
| `web/tiles.js` | Summary tiles from a list of tile definitions. Each run kind gives its own list. |
| `web/replay/` | Replay loader, map renderer (canvas, because a map has many cells), timeline, raster, brain graph, and branch controls. |
| `web/kinds/es.js` | Tiles, charts, and actions of evolution search runs. |
| `dashboard/kinds/es.py` | `start`, `resume`, and `stop` for evolution search runs, and replay jobs. |
| `dashboard/replays.py` | Replay, branch, and map jobs: start, status, and files. One job at a time, because each job uses GPU memory. |
| `web/replay/editor/` | The world editor: tools, brush preview, edit list, undo, and rules and ablation panels. |
| `bench/replay.py` | Records the per-step arrays of an episode, and runs a branch from a step with a list of edits. |
| `bench/edits.py` | Applies each kind of edit to a world state as a pure function, so each edit is easy to test. |
| `bench/maps.py` | Loads, checks, and saves map benchmarks, and adds them to `BENCHMARKS`. |

New routes:

| Method and path | Job |
| :--- | :--- |
| `POST /api/runs/{run}/replays` | Records a replay (genome file, rank, seed). |
| `GET /api/runs/{run}/replays` | Lists replays and jobs. |
| `GET /api/runs/{run}/replays/{name}` | Sends a replay file. |
| `POST /api/runs/{run}/replays/{name}/branch` | Starts a branch (step, seed) from a replay. |
| `POST /api/runs/{run}/branches` | Starts a branch at step 0 from a seed and an empty, random, or saved map. |
| `POST /api/runs/{run}/branches/{id}/control` | Pauses, steps, or plays a branch, and applies a list of edits at the current step. |
| `GET /api/runs/{run}/branches/{id}/state` | Sends the current state of a branch. |
| `POST /api/runs/{run}/maps` | Saves the terrain at a step as a named map. |
| `POST /api/maps/{name}/benchmark` | Makes a saved map into a map benchmark (the next free version). |

Rules:

- No build step and no front-end framework, as in ADR 0007. No external scripts: the dashboard must work on a box with no internet access.
- The server stays on the standard library. JAX work runs in a child process, as the viewer does now, so the server never imports JAX.
- Replay and branch jobs check the GPU memory first. They refuse to start when a training run uses the GPU and the free memory is too small, and they tell the user why.
- Insert run names, file names, and other data with `textContent`, never with `innerHTML`.

### 8. Order of work

1. Tokens, type, and layout (section 2). The old charts stay.
2. Summary tiles (section 3).
3. The SVG chart module and the new run charts (section 4). Then the compare view.
4. Start, stop, and continue for evolution search runs (section 6, run control).
5. Replay recording and the replay view without branches (section 5).
6. Branches from a replay with ablations, food, and agent edits (section 6, world editor).
7. Water, patch, predator, and rules edits, branches from a new arena, and saved maps.
8. Map benchmarks.

Each step is a separate commit with tests. Each step can ship alone.

## Alternatives considered

- **Keep the canvas charts and add hover.** Canvas hover, focus, and table views need much custom code. SVG gives a DOM element for each mark, for hover and keyboard focus. The run charts have fewer than 10,000 points, so SVG is fast enough. Rejected. The map stays on canvas.
- **A chart library (Chart.js, uPlot, ECharts).** This adds a vendored dependency and its own look, and the page must work with no internet access. A small chart module with 1 chart type is less code than the configuration of a general library. Rejected.
- **A live arena with interaction, and no recording.** This needs less disk space, but the user cannot go back in time, and a branch has no fixed parent. Rejected.
- **A separate application for replays.** This duplicates the server, the security checks, and the run list. Rejected.

## Consequences

### Positive

- A user can read the state of a run in a few seconds from the tiles.
- Charts show exact values, references, and the best generation, in light and dark mode, with a table view.
- The replay view shows messages, ranges, and brain activity, so a user can look for signaling in an episode.
- The world editor and ablations let a user test a cause in a reproducible way. An example: "Does this agent turn when the call stops?"
- Evolution search runs, including remote runs over a tunnel, start and continue from the dashboard.

### Negative and risks

- This is a large change. Step 5 and step 6 need new JAX code in `bench/replay.py`, which must stay equal to the benchmark episode. Tests must compare a recorded replay with the benchmark score of the same seed.
- Replays with brain activity for large brains (64 hidden neurons) can be large. If a file is more than 20 MB, store activity for the selected agent only.
- Edits change the world state between 2 calls of the step function. They must keep the rules that the step function expects. Examples: no agent on water, no negative food, and no more than `FOOD_MAX_PER_CELL` food in a cell. `bench/edits.py` tests each edit for these.
- A replay or branch job and a training run share the GPU. The memory check makes the risk smaller, but the risk stays.
- The `dataviz` palette check needs Node.js, which is not installed on this computer now.

## Open questions

- Should the dashboard show runs from a remote box and local runs in 1 list?
