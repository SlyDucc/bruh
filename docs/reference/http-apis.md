---
type: Reference
title: "HTTP APIs reference"
description: "Lists matter viewer and physics sandbox routes with methods, fields, responses, and status codes verified against source code."
status: active
tags:
  - http
  - api
  - viewer
  - sandbox
generated:
  by: human+agent
  at: "2026-12-31T02:45:00Z"
sources:
  - id: adr-0012
    title: "ADR 0012: the material world"
    resource: ../adr/0012-material-world.md
stale_after: "2027-06-29"
---

# HTTP APIs reference

This reference lists routes from source code at the base commit.
All servers use the Python standard library only.
All servers bind a loopback address by default.
Error bodies use JSON with one `error` field.
List responses return a JSON array.
Detail responses return a JSON object.

## Ports

| Port | Server | Source default |
| :--- | :--- | :--- |
| 8080 | Matter viewer | `viewer/matter.py` |

Port 8080 is the viewer default port.
Tests and benchmarks use port 0 or a port from 8090 upward, so they do not collide with a running viewer.
`scripts/bench_sandbox.py` rejects port 8080.

## Viewer server (shared)

`viewer/server.py` serves one simulation.
The matter command passes page `matter_viewer.html`.
Static files serve only `.html`, `.css`, and `.js` files under `web/`.
Unknown API paths return 404 with error `not found`.

### Guards and limits

| Rule | Value | Status on failure |
| :--- | :--- | :--- |
| Host header on loopback | `127.0.0.1`, `localhost`, or `[::1]` with port | 403 `forbidden host` |
| Control body limit (`MAX_BODY`) | 128 KiB | 400 `bad body length` |
| Scene body limit (`MAX_SCENE_BODY`) | 8 MiB | 413 `scene body too large` |
| Control content type | `application/json` | 415 |
| Scene content type | `application/octet-stream` | 415 |
| Control body shape | one JSON object | 400 |

### Routes

| Method | Path | Query or body | Response |
| :--- | :--- | :--- | :--- |
| GET | `/` and `/index.html` | none | 200 page HTML |
| GET | `/api/info` | none | 200 fixed world facts object |
| GET | `/api/status` | none | 200 run status object |
| GET | `/api/state` | `?v=N` version | 200 state JSON or 204 with `X-Version` |
| GET | `/api/history` | `?since=S` step | 200 metrics rows with step greater than S |
| POST | `/api/control` | JSON command object | 200 status or training result |
| GET | `/api/cell` | `?x=&y=&z=` | 200 cell object (sandbox only) |
| GET | `/api/agent_senses` | `?slot=N` | 200 vision mask object (sandbox only) |
| GET | `/api/scene` | none | 200 scene `.npz` bytes (sandbox only) |
| POST | `/api/scene` | raw scene `.npz` bytes | 200 status object (sandbox only) |
| GET | static file path | none | 200 file or 404 |

`GET /api/state` returns 204 when the caller version matches.
The response carries `X-Version` in both cases.
Non-sandbox sims return 404 for cell, senses, and scene routes.
Invalid cell coordinates return 400.
Invalid agent slot values return 400.

## Matter viewer

Command module: `evolutionary_neural_networks.viewer.matter`.
File: `viewer/matter.py`.
Simulation: `MatterSimulation` in `viewer/matter_sim.py`.
The plain matter mode has no cell or scene routes.

### Command line defaults

| Flag | Default |
| :--- | :--- |
| `--host` | `127.0.0.1` |
| `--port` | 8080 |
| `--size X Y Z` | 32, 16, 32 |
| `--agents` | 4 |
| `--seed` | 42 |
| `--steps-per-tick` | 1 |
| `--max-tps` | 30.0 |
| `--physics-ticks` | the value saved with `--genome`, else 4 (range 1 to 16) |
| `--start-paused` | off |
| `--genome` | none; replays one genome in every agent with its saved training settings |
| `--training` and `--no-training` | on for `localhost` / `127.0.0.1`, off for other hosts; explicit `--training` also starts paused |
| `--gpu` and `--cpu` | both off; the pair errors when both set |
| `--sandbox` | off; starts the physics sandbox paused |
| `--fluid-flow` and `--no-fluid-flow` | Keep the saved solver by default. Either flag starts the sandbox. |
| `--grid X Y Z` | none; overrides `--size` |
| `--preset` | none; `empty` with `--sandbox` |
| `--scene` | none; implies `--sandbox` |

### Info and status fields

`GET /api/info` returns kind `matter`, shape, and layout fields.
It returns top layout, cell size, tick length, physics ticks, agent count, and seed.
It returns max steps per tick and max tps.
It returns overlays, state names, and the material palette.
In training mode it also returns `stages`, with the name and the choices of each stage for a new run.

Matter overlays are `temp`, `light`, `odor`, and `sound`.
Matter state names are `solid`, `powder`, `liquid`, and `gas`.

`palette.textures.data` contains base64 bytes for a square grayscale tile per material in palette order.
Each tile contains `side × side` bytes in row order. Both `side` and `neutral` are fields of `palette.textures`.
Divide a byte by `neutral` to get the brightness multiplier for the material color.
The 3D viewer hides the patterns when a field overlay is active.

`GET /api/status` returns status, paused, step, and tick.
It returns epoch, seed, steps per tick, and max tps.
It returns steps per second and error.

### Control actions

`POST /api/control` takes one `action` field.

| Action | Extra fields | Effect |
| :--- | :--- | :--- |
| `pause` | none | Pauses the loop |
| `resume` | none | Resumes the loop |
| `step` | none | Pauses and runs one agent step |
| `reset` | `seed` (optional) | Restarts with the given or current seed |
| `set` | `steps_per_tick` and/or `max_tps` | Changes speed settings |

An unknown action returns 400.
`set` with neither field returns 400.
The response is the status object.

### Training controls

Training mode is on by default when you run `python -m evolutionary_neural_networks.viewer.matter` on localhost.
Pass `--no-training` to hide it, or pass `--training` to force it on and start paused.
The 3D view stays on the page, and one dock next to it shows one page at a time.
Drag the vertical divider between the 3D view and the dock to resize the dock.
Double-click the divider to reset its width.
Charts on **Metrics** show the mean energy, the mean health, and the living agents over time.

**View** has the cut sliders, the outer shell, the overlay with its color scale, and the side and top views.
**Metrics** shows the selected cell, the world summary, the simulation
speed, and the agents table. Click an agent in the 3D view, the top view, or the table to select it. The selection
moves with the agent. **Training** shows **Experiments** and **Training progress** in training mode.
The sandbox adds the **Edit**, **Physics**, and **Help** pages.
Add `--sandbox` to `--training` to get the edit pages and the **Training** page in one viewer.
A replayed training world has no edit pages: the replay does not accept edits.
Your editor or demo world stays paused in memory. Click **Leave training world** to go back to it.

In **Experiments**, expand **New training run** to choose a task, device, seed, and generation count.
**Tiny test** uses the two-generation smoke settings of the selected script.
The viewer starts one training process at a time.
The play controls change only the displayed world.

Training mode adds these actions to `POST /api/control`.

| Action | Fields | Result |
| :--- | :--- | :--- |
| `runs` | None | Run list and viewer revision |
| `train` | `stage`, `seed`, `gens` | New job with a unique directory under `runs/` |
| `stop_training` | `id` | Stop request for a job that this viewer started |
| `unlimited` | `enabled` (boolean) | Sets unlimited playback for checkpoint replays |
| `replay` | `id`, optional `generation`, `index`, and `follow` | Status of the new world. It is paused, or with `follow` it keeps the playback settings |
| `leave_replay` | None | Status of the world that was open before the first replay |
| `metrics` | `id`, optional `offset` | History rows of the run from the byte `offset`: `rows`, `start`, and `next` |

The stage names are `stage1`, `stage2`, `stage3`, `stage4`, `stage4_stepup`, and `comm`.
Optional fields for `train` include `device` (`cpu` or `cuda`), `fluid`, `smoke`, and `coev` for communication.
For fresh Stage 1 and Stage 2 runs, `hidden_layers` sets the number of square matrices after the projection.
It defaults to `1`. Use `0` to send the projected features directly to the readout.
For stages that accept an initial genome, set `from_run` to a run ID and omit `hidden_layers`.
This starts a new population from that checkpoint.

The run list shows each training run of this checkout, from the viewer or the command line, in any output folder.
It also shows remote runs while [`vast_batch.sh`](../how-to/run-on-vast-ai.md) copies them to `runs/`.
At its start, a run writes `run.json` with its stage and arguments, and adds its folder to `.cache/run-index.txt`.
Set `ENN_RUN_INDEX` to use another index file. The viewer also scans `runs/` and `experiments/results/`.
Use **Find a run** to filter by name, stage, state, habitat, or grid. Try `seasonal 64x16x64`.
To skip a backup tree during the scan, put an empty `.viewer-ignore` file in its top folder.
The viewer still reads runs in the index.
A run with `--no-write` keeps no files, so the viewer cannot show it.

A run is `running` while its process is alive on this computer, and `finished` after it writes its summary.
A run that ended before its summary is `interrupted`.
A run without `run.json`, or a copy of a run on another computer, shows `in progress or interrupted` and its last write.
**Stop training** appears only for a run that this viewer started.
The world of a run is available after the first evaluation, which saves the first checkpoint.
A stop request keeps the last complete checkpoint.

**Training progress** shows charts of the selected run by generation: fitness, food, survival, task success,
hidden neurons, and synapses. The data is the `history.jsonl` file of the run, which has one row for each generation.
A chart appears only when the stage logs its values. The page gets new rows each 5 seconds, so the charts follow
a run in progress. Move the pointer on a chart to read the values of one generation.
Use **Compare with** to add a second run of the same stage. The page draws its lines dashed, each in the color of
the same value in the selected run.
For `metrics`, send the `next` value of the last response as `offset` to get only new rows.
When `start` is 0, the rows replace the rows of earlier responses. The rows keep only finite numbers.

Choose a run and click **Load training world** to reconstruct a layout.
The API counts generations and world indices from zero. The page numbers worlds from one.
Playback uses the current code and the saved genome in each evolved slot of the first group.

**Follow new checkpoints** is on by default. When the shown run saves a better genome, the page loads the world of
that generation and continues to play it. A paused world does not change, also when you pause it during the load.

**Unlimited playback** is on by default. The world continues past the training episode until you pause it.
Clear the checkbox to pause at the episode limit. The status then shows `Episode ended`.
Choose **Resume** to play the episode again, or turn unlimited playback on first to continue past the limit.
This setting has no effect on training or scores. The `episode_steps` field of the status
gives the limit, or `null` with unlimited playback on.

Change the generation to view another layout with the same saved genome.
Recorded settings take priority. The viewer estimates missing settings from stage defaults.
For older Stage 1 runs, it uses the historical defaults of eight agents and 400 steps for missing values.
New Stage 1 runs default to four agents and 4,000 steps under [ADR 0022](../adr/0022-survival-costs.md).

### Joint foraging checkpoints

The viewer lists a folder with both `body.npz` and `values.npz` as a joint policy.
Choose a world and click **Run checkpoint**. The viewer reads the settings from the parent run's `manifest.json`.
It runs both agents on the CPU. Each agent forms its own memories from the start of the episode.
If the original validation settings are absent, the page labels the new worlds as examples.

The `runs` response gives `joint`, `preview_type`, and the available `world_seeds`.
For a policy that needs older code, the viewer can play saved actions from its validation trace.
In this case, `recorded_trace` is true and **Load replay** offers only the saved seeds.
If the viewer cannot run the policy or play a trace, `playback_error` gives the reason.
These checkpoints use a fixed episode length. They cannot start a new population from the page.

On **Metrics**, the daylight strip in a seasonal world shows the measured sky light along the x axis.
The numbers show where the living agents are. The light below a canopy can be lower.
Move the pointer over a history plot to hold its values while you read them.
Move the pointer away to see the latest samples.

Open a [seasonal recording](../how-to/run-matter-evolution-stages.md#train-with-wind-and-changes-to-the-terrain).
After the first step, choose an agent to see its heat budget.
The `foraging.heat` object gives outdoor temperature, wind direction, speed, and insulation.

Its `bodies` array gives local conditions, heat production, signed heat loss, and shivering cost for each slot.
An agent that was already dead has a `null` entry. The viewer compares these values with the recording on each step.

For [solar heating](../how-to/run-matter-evolution-stages.md#train-with-wind-and-changes-to-the-terrain),
`foraging.heat.solar` gives two values per agent slot for the last step.
The first value is the gain in full sunlight. The second is the heat the body absorbed before exchange with its cell.
Both values use degrees Celsius. The viewer checks both against the recording before it shows the frame.

### Foraging recordings

Choose a run marked **(recording)** and a world. Click **Load replay**, then **Resume**.
The viewer rebuilds the world from the recorded habitat and seed, then applies the saved actions.
It runs the current physics code and needs no policy weights.
Playback stops after the last action. **Resume** then starts the recording again.

For exact playback, keep the original Sim library. A change to world generation can change the map for the same seed.
The run's `manifest.json` gives the Sim revision in `replay.revision` and the library hash in `replay.library_sha256`.

Store `foraging-replay.npz` in a separate folder under `runs/` or `experiments/results/`.
The viewer gives a saved genome in the same folder priority.
Use each decimal world seed as the key for its action array.
Older recordings use consecutive seeds from `31000` and the corresponding holdout physics keys.

For other worlds, include both `world_seeds` and `world_keys` in the same archive.
For `N` worlds, use an `int64` vector of `N` unique seeds from 0 to 4294967295 and an `int32` array of shape `(N, 2)`.
Each row of `world_keys` holds the two signed integers passed to Sim at reset for the matching seed.
The `runs` response includes `world_seeds` in the recorded order. The world selector uses the same order.

The optional archive key `habitat` holds a scalar Unicode string.
Use one [environment name](matter-guide.md#world-generation) or a comma list such as `groves,valleys`.
The world seed modulo the list length chooses the entry, starting at zero.
The viewer uses `ecosystem` when the key is absent.

For a nondefault habitat or a mix, the run list includes `habitat`.
For a mix, `world_habitats` lists the names in the same order as the recorded worlds.
The world selector shows the habitat next to each seed.
After you load a world, `GET /api/info` gives its name in `replay.habitat`.

Each world array has shape `(steps, agents, 13)`.
Use `int8` for discrete actions or `float32` to keep fractional values.
Supply six motion outputs, one signal, and six interaction scores.
Use finite values from −1 to 1 inclusive.

Set the optional integer `signal_channels` to 1 for a signed voice channel.
With 0 or no key, calls produce ambient sound and the viewer hides the call table.
Both modes use the same 13 outputs.

The optional archive key `extra_food_density` holds one finite, nonnegative number for all worlds.
The viewer adds this food before it chooses spawn points. Recordings without this key use zero extra food.
The viewer uses the block solver and one physics tick per step.

The optional `grid` key holds three even integers in x, y, z order. The default is 32 × 16 × 32.
The optional `season_steps` key holds the number of agent steps in one [year][seasons].
A missing key or a value of zero gives constant sunlight.
With a different grid or a seasonal cycle, both the run list and `replay` include `grid` and `season_steps`.

[seasons]: ../how-to/run-matter-evolution-stages.md#change-the-grid-and-the-seasons

The optional `spawn` key holds a scalar Unicode string with the starting layout.
Use `spread` (default), `cluster`, or `random`.
The viewer uses each world seed to reconstruct the [starting positions](matter-guide.md#world-generation).
For `cluster` and `random`, the run list includes `spawn` and `GET /api/info` includes `replay.spawn`.
The viewer labels the starting layout in the recording details.

The optional `layout_sha256` key holds a `uint8` array of shape `(N, 32)` in world order.
The recorder adds it when the run changes the default habitat, starting layout, grid, or daylight cycle.
Each row holds the 32 bytes of a SHA-256 digest. At reset, hash these two arrays in sequence.

1. The `uint8` material IDs in C order over `(X, Y, Z)`.
2. The starting `(x, y, z)` coordinates as little-endian `int32` in agent slot order.

The viewer checks the selected world before playback.
If its digest differs, load that world with the original Sim library. Other worlds remain available.
The check covers the initial materials and positions. Later physics can still differ.
The viewer skips this check for archives without the key.

Set `plant_energy` to the finite number `-1` for a new Stage 1 recording.
Stage 1 archives without this key keep the catalog value of 20.

Set the boolean `fruit_decays_to_seed` to `True` for new recordings in both stages.
Each uneaten fruit becomes one seed at age 80.
Archives with `False` or no key keep the earlier rules. Fruit can drop seeds while it grows and becomes rot at age 80.

Include the optional key `food_interval` for a Stage 2 recording.
It holds a positive integer number of steps between changes in food values.
The world seed sets which food starts at 60 energy and which starts at 40.
Only these two values change. Stage 2 recordings default to `plant_energy` of −1.

The `runs` action marks these entries with `recording: true`. Send `replay` with the run `id` and zero-based `index`.
For recordings and new Stage 1 and Stage 2 ecosystem checkpoint replays, `GET /api/state` includes a `foraging` object.
Its `cells` field counts seeds, plants, and fruit. Other worlds return `null` for `foraging`.

For runs with a plant value or a food interval, `foraging.food_values` gives the energy for the next step.
Its keys are `seed`, `plant` and `fruit`.
The values exclude costs and the energy cap. With unlimited checkpoint playback, the final values stay in effect.

The `meals`, `score`, and `energy_delta` arrays use agent slot order.
A meal counts when the agent eats food with positive energy and no toxicity.
A plant bite at −1 reduces the reserve without adding a meal.
The score adds the positive energy gain on each meal step after costs and the energy cap.

The **ΔE** column shows `energy_delta`, the change in energy on the last step, including costs.
It includes the step when the agent dies. It reads zero at reset and on later steps for a dead agent.

For recordings with a voice channel, `foraging.calls` contains four arrays in agent slot order.
`sent` gives each call on the displayed step. `heard` gives each listener's input for its next decision.
The **Source** column uses `forward` and `right` to show the direction relative to the listener.

Distance weakens the signal. A listener cannot hear its own call.
An agent can send a call on the step it dies. No listener hears that call on the next step.

## Physics sandbox

Sandbox mode uses `SandboxSimulation` in `viewer/sandbox/sim.py`.
Status and info come from `viewer/sandbox/view.py`.
Sandbox mode adds cell, senses, and scene routes.
It also adds mutation control actions.

### Info and status fields

Sandbox info adds `sandbox` true, device, pass names, presets, and agent kinds.
It adds `has_genome` for a loaded genome flag.
Sandbox status adds device and physics ticks.
It adds last step milliseconds, pass toggles, and pass rates.
It adds undo depth, redo depth, snapshot flag, preset, and agent kinds.

### Control actions

| Action | Fields | Effect |
| :--- | :--- | :--- |
| `pause`, `resume`, `step` | none | Same as matter mode |
| `tick` | `n` from 1 to 64 | Queues physics ticks without agent steps |
| `reset` | `seed` (optional) | Restarts the world with the given or current seed |
| `set` | `steps_per_tick`, `max_tps`, `physics_ticks` (at least one) | Changes speed or physics ticks |
| `edit` | `edit` object; `epoch` and `edit.stroke` optional | Applies one sandbox edit |
| `undo` | none | Restores the cells that the last edit changed |
| `redo` | none | Reapplies the undone edit |
| `snapshot` | none | Stores the current scene in memory |
| `restore` | none | Restores the stored snapshot scene |
| `passes` | `enabled`, `rates` | Sets pass toggles or rates by list or name map |
| `preset` | `name`; `seed`, `grid` optional | Loads a named preset scene |
| `spawn_agent` | `kind`, `x`, `y`, `z`; `facing`, `slot` optional | Adds one agent to the world |
| `remove_agent` | `slot` | Deletes one agent from the world |
| `clear_agents` | none | Deletes every agent from the world |

Pass lists align with `pass_names` in info.
Pass maps use pass names as keys.
Unknown pass names return 400.
A stale edit epoch returns 400 with error `stale epoch`.
Undo with an empty stack returns 400.
Consecutive edits with the same `stroke` string make one undo step.
Restore with no snapshot returns 400.

### Scene transfer

`GET /api/scene` returns scene `.npz` bytes.
`POST /api/scene` accepts raw scene `.npz` bytes.
The POST limit is 8 MiB.
An oversize body returns 413.
A bad scene returns 400.
A good POST returns the status object.
