---
type: ADR
title: "0008: dashboard visual design, run visualization, and manual interaction"
description: "Specifies a new visual design, run summary tiles, interactive charts, an arena replay view, and manual run and arena controls for the experiment dashboard."
status: proposed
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

- **Status:** Proposed
- **Date:** 2026-12-09
- **Changes:** Extends [ADR 0007](0007-dashboard-module-architecture.md). The module split stays.

## Context

The dashboard works, but it is hard to read, and it does not show the data that the experiments need.

- **Run view:** the important numbers are in 1 line of gray text. The 4 charts have no axis titles, no hover values, and no marks for the best generation or the reference scores (`random`, `forager`).
- **Charts:** `charts.js` draws on a canvas. A reader cannot read a value at a generation, and the page has no table of the values.
- **Arena viewer:** the viewer (`viewer/static/index.html`, 515 lines) runs a live world. It cannot go back in time. It does not show messages, hearing range, vision range, or the brain, so it cannot show signaling, the main open question of [ADR 0005](0005-cooperative-ecosystem-design.md).
- **Run control:** the dashboard can start, stop, and continue trainer runs. It shows evolution search runs as "read only". Runs on a remote GPU box start from the command line.
- **Look:** the page uses generic defaults: cards on all items, a blue tint on dark surfaces, and series colors that nobody checked for color blindness.

The user asked for a design that looks deliberate and not generic, and for this specification before any code.

## Decision

### 1. Design principles

The dashboard is a laboratory instrument, not a marketing page.

1. **The data is the loudest thing on the page.** Chrome (borders, panels, labels) stays quiet. Color is for data and for status only.
2. **Hierarchy comes from type, space, and alignment.** Do not put each item in a card. Use cards only for parts that the user can collapse or move.
3. **Density is good.** A researcher compares many numbers. Show more numbers at a smaller size, aligned in columns, and not fewer numbers at a large size.
4. **Each number has a unit or a reference.** Show "38.6 food (random 50.0, forager 441.3)", not "38.6".
5. **No decoration.** No gradients, shadows, glows, emoji, icons that only decorate, or animation that does not show a change in data.
6. **The same thing looks the same everywhere.** One run has one color in all charts. The scout has one mark in all views.

### 2. Visual system

All values are CSS custom properties in `static/css/tokens.css`. Other files use only the tokens.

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

Replace the canvas charts in `charts.js` with an SVG line chart module, `static/js/chart/`.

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

Manual interaction has 2 levels.

#### Run control

- **Evolution search runs** get start, stop, and continue in the dashboard, as trainer runs have now. This needs a `start`, `resume`, and `stop` method in `kinds/es.py` and an option form from the `es` parser (`OptionSchema`).
- **Continue** fills the form with the options in `config.json`. It uses the last genome file and the next generation, as `resume_state` does. The user can change the number of generations only, so a continued run stays the same experiment.
- **Clone as new experiment** fills the form from a run, with a new output name.
- **Remote runs:** the dashboard can show runs from a remote box with an SSH tunnel, as now. A later change can add 1 or more remote run folders as sources. This ADR does not decide that.

#### Arena interaction

These actions make a **branch** of a replay. A branch starts at the current step and runs live. The original replay does not change.

- **Ablations:** turn off at a step: received messages (zero), received messages (shuffle across agents), hormones, or plasticity. These use the same switches as `experiments/ablate_social.py`.
- **World edits:** put food in a cell, delete food, move an agent, move the predator, or delete an agent.
- **Compare:** the page shows the branch and the original side by side, with food eaten and alive agents for both.
- **Reproducible:** each branch stores its parent replay, the step, the list of edits, and the seed. The server can run the same branch again and get the same result. Edits never use a random value without a seed.

### 7. Architecture

The module split of [ADR 0007](0007-dashboard-module-architecture.md) stays. New and changed modules:

| Module | Job |
| :--- | :--- |
| `static/css/tokens.css` | All color, type, and space tokens, light and dark. |
| `static/css/dashboard.css` | Layout and components. It uses only tokens. |
| `static/js/chart/` | The SVG line chart: scales, axes, marks, crosshair, tooltip, zoom, legend, table view. No other module draws charts. |
| `static/js/tiles.js` | Summary tiles from a list of tile definitions. Each run kind gives its own list. |
| `static/js/replay/` | Replay loader, map renderer (canvas, because a map has many cells), timeline, raster, brain graph, and branch controls. |
| `static/js/kinds/es.js` | Tiles, charts, and actions of evolution search runs. |
| `dashboard/kinds/es.py` | `start`, `resume`, and `stop` for evolution search runs, and replay jobs. |
| `dashboard/replays.py` | Replay and branch jobs: start, status, and files. One job at a time, because each job uses GPU memory. |
| `bench/replay.py` | Records the per-step arrays of an episode, and runs a branch from a step with a list of edits. |

New routes:

| Method and path | Job |
| :--- | :--- |
| `POST /api/runs/{run}/replays` | Records a replay (genome file, rank, seed). |
| `GET /api/runs/{run}/replays` | Lists replays and jobs. |
| `GET /api/runs/{run}/replays/{name}` | Sends a replay file. |
| `POST /api/runs/{run}/replays/{name}/branch` | Runs a branch (step, edits, seed). |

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
6. Branches, ablations, and world edits (section 6, arena interaction).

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
- Branches and ablations at a step let a user test a cause in a reproducible way. An example: "Does this agent turn when the call stops?"
- Evolution search runs, including remote runs over a tunnel, start and continue from the dashboard.

### Negative and risks

- This is a large change. Step 5 and step 6 need new JAX code in `bench/replay.py`, which must stay equal to the benchmark episode. Tests must compare a recorded replay with the benchmark score of the same seed.
- Replays with brain activity for large brains (64 hidden neurons) can be large. If a file is more than 20 MB, store activity for the selected agent only.
- A replay or branch job and a training run share the GPU. The memory check makes the risk smaller, but the risk stays.
- The `dataviz` palette check needs Node.js, which is not installed on this computer now.

## Open questions

- Does "manual interaction" also mean control of an agent by hand (keyboard moves an agent)? This ADR does not include it. It is possible as a world edit in a branch.
- Should the dashboard show runs from a remote box and local runs in 1 list?
