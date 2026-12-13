---
type: Reference
title: "HTTP APIs reference"
description: "Lists viewer and dashboard routes with methods, fields, responses, and status codes verified against source code."
status: active
tags:
  - http
  - api
  - viewer
  - dashboard
  - sandbox
generated:
  by: human+agent
  at: "2026-12-12T00:00:00Z"
sources:
  - id: adr-0008
    title: "ADR 0008: dashboard and world editor"
    resource: ../adr/0008-dashboard-visual-design-and-interaction.md
  - id: adr-0012
    title: "ADR 0012: the material world"
    resource: ../adr/0012-material-world.md
stale_after: "2027-06-12"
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
| 8080 | Matter viewer and legacy JaxLife viewer | `viewer/matter.py`, `viewer/__main__.py` |
| 8090 | Experiment dashboard | `dashboard/__main__.py` |
| 8091 | World viewer started by the dashboard | `dashboard/__main__.py` |

Port 8080 holds the owner live viewer.
Tests and review servers never contact port 8080.
Test servers use port 0 or a port from 8091 upward.
The dashboard viewer port defaults to 8091 and accepts `--viewer-port`.

## Viewer server (shared)

`viewer/server.py` serves one simulation.
The matter command passes page `matter_viewer.html`.
The legacy command passes the default page `viewer.html`.
Static files serve only `.html`, `.css`, and `.js` files under `web/`.
Unknown API paths return 404 with error `not found`.

### Guards and limits

| Rule | Value | Status on failure |
| :--- | :--- | :--- |
| Host header on loopback | `127.0.0.1`, `localhost`, or `[::1]` with port | 403 `forbidden host` |
| Control body limit (`MAX_BODY`) | 4096 bytes | 400 `bad body length` |
| Scene body limit (`MAX_SCENE_BODY`) | 8 MiB | 413 `scene body too large` |
| Control content type | `application/json` | 415 |
| Control body shape | one JSON object | 400 |

### Routes

| Method | Path | Query or body | Response |
| :--- | :--- | :--- | :--- |
| GET | `/` and `/index.html` | none | 200 page HTML |
| GET | `/api/info` | none | 200 fixed world facts object |
| GET | `/api/status` | none | 200 run status object |
| GET | `/api/state` | `?v=N` version | 200 state JSON or 204 with `X-Version` |
| GET | `/api/history` | `?since=S` step | 200 metrics rows with step greater than S |
| POST | `/api/control` | JSON command object | 200 status object |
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
| `--max-tps` | 10.0 |
| `--physics-ticks` | 4 (range 1 to 16) |
| `--start-paused` | off |
| `--genome` | none; replays one genome in every agent |
| `--gpu` and `--cpu` | both off; the pair errors when both set |
| `--no-warmup` | off (sandbox mode only) |
| `--sandbox` | off; starts the physics sandbox paused |
| `--grid X Y Z` | none; overrides `--size` |
| `--preset` | none; `empty` with `--sandbox` |
| `--scene` | none; implies `--sandbox` |

### Info and status fields

`GET /api/info` returns kind `matter`, shape, and layout fields.
It returns cell size, tick length, physics ticks, agent count, and seed.
It returns overlays, state names, and the material palette.
Matter overlays are `temp`, `light`, `odor`, and `sound`.
Matter state names are `solid`, `powder`, `liquid`, and `gas`.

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

## Physics sandbox

Sandbox mode uses `SandboxSimulation` in `viewer/sandbox_sim.py`.
Status and info come from `viewer/sandbox_state.py`.
Sandbox mode adds cell, senses, and scene routes.
It also adds mutation control actions.

### Info and status fields

Sandbox info adds `sandbox` true, device, pass names, presets, and agent kinds.
It adds `has_genome` for a loaded genome flag.
Sandbox status adds device and physics ticks.
It adds compile state, label, elapsed seconds, and count.
It adds last step milliseconds, pass toggles, and pass rates.
It adds undo depth, redo depth, snapshot flag, preset, and agent kinds.

### Control actions

| Action | Fields | Effect |
| :--- | :--- | :--- |
| `pause`, `resume`, `step` | none | Same as matter mode |
| `tick` | `n` from 1 to 64 | Queues physics ticks without agent steps |
| `reset` | `seed` (optional) | Restarts the world with a fresh seed |
| `set` | `steps_per_tick`, `max_tps`, `physics_ticks` | Changes speed or physics ticks |
| `edit` | `edit` object, `epoch` optional | Applies one sandbox edit |
| `undo` | none | Restores the previous cells |
| `redo` | none | Reapplies the undone cells |
| `snapshot` | none | Stores the current scene in memory |
| `restore` | none | Restores the stored snapshot scene |
| `passes` | `enabled`, `rates` | Sets pass toggles or rates by list or name map |
| `preset` | `name`, `seed`, `grid` (optional) | Loads a named preset scene |
| `spawn_agent` | `kind`, `x`, `y`, `z`; `facing`, `slot` optional | Adds one agent to the world |
| `remove_agent` | `slot` | Deletes one agent from the world |
| `clear_agents` | none | Deletes every agent from the world |

Pass lists align with `pass_names` in info.
Pass maps use pass names as keys.
Unknown pass names return 400.
A stale edit epoch returns 400 with error `stale epoch`.
Undo with an empty stack returns 400.
Restore with no snapshot returns 400.

### Scene transfer

`GET /api/scene` returns scene `.npz` bytes.
`POST /api/scene` accepts raw scene `.npz` bytes.
The POST limit is 8 MiB.
An oversize body returns 413.
A bad scene returns 400.
A good POST returns the status object.

## Legacy JaxLife viewer

Command module: `evolutionary_neural_networks.viewer`.
File: `viewer/__main__.py`.
Simulation: `Simulation` in `viewer/sim.py`.
This server serves the JaxLife world and arena replays.
It has no cell, senses, or scene routes.

### Command line defaults

| Flag | Default |
| :--- | :--- |
| `--host` | `127.0.0.1` |
| `--port` | 8080 |
| `--steps-per-tick` | 4 |
| `--max-tps` | 30.0; 0 means no cap |
| `--log-dir` | `runs/viewer-<time>` |
| `--no-log` | off |
| `--start-paused` | off |
| `--arena` | none; genome file for one arena episode |
| `--arena-rank` | 0 |
| `--arena-seed` | 0 |
| `--arena-benchmark` | none; benchmark of the genome file |

World and brain flags come from `world/cli.py` (`add_world_args`).

### Info and status fields

`GET /api/info` returns map size, cell size, and world size.
It returns agent and bot counts, initial energy, and seed.
It returns layer names, action names, metric keys, and brain types.
It returns scout vision fields for limited vision worlds.

`GET /api/status` returns the run status object.
`GET /api/history` returns metric rows past the `since` step.
Each history row carries the epoch value.

### Control actions

| Action | Extra fields | Effect |
| :--- | :--- | :--- |
| `pause` | none | Pauses the loop |
| `resume` | none | Resumes the loop |
| `step` | none | Pauses and runs one world step |
| `reset` | `seed` (optional) | Restarts with the given or current seed |
| `set` | `steps_per_tick` | Changes steps per snapshot chunk |
| `save` | none | Writes a snapshot file; needs a log dir |

`save` adds a `saved` path field to the status response.
`save` fails when logging is off (`--no-log`).
An unknown action returns 400.

## Experiment dashboard

Command module: `evolutionary_neural_networks.dashboard`.
Files: `dashboard/server.py`, `dashboard/routes.py`, and `dashboard/replays.py`.
The dashboard binds loopback only and errors on other addresses.
Default port is 8090 (`--port`).
Default viewer port is 8091 (`--viewer-port`).
Project root comes from `--project` (default `.`).

### Guards and limits

| Rule | Value | Status on failure |
| :--- | :--- | :--- |
| Host header | loopback name with port | 403 `forbidden host` |
| Origin header on POST | must match Host when present | 403 `forbidden origin` |
| POST content type | `application/json` | 415 |
| POST body limit (`MAX_BODY`) | 64 KiB | 413 `body too large` |
| POST body shape | one JSON object | 400 |
| `options` field | one JSON object when present | 400 |

Handlers raise `KeyError` for 404, `ValueError` for 400, and `OSError` for 500.
A handler tuple `(status, object)` sends that status with JSON.
A replay start returns 202 with the job object.
A replay file return sends raw bytes with a filename header.

### Routes

| Method | Path | Query or body | Response |
| :--- | :--- | :--- | :--- |
| GET | `/api/options` | none | 200 train and es option schemas |
| GET | `/api/experiments` | none | 200 saved experiment list |
| POST | `/api/experiments/save` | `name`, `description`, `options`, `old_name` | 200 saved experiment |
| POST | `/api/experiments/delete` | `name` | 200 `{"ok": true}` |
| GET | `/api/runs` | none | 200 run summaries, newest first |
| GET | `/api/gpu` | none | 200 GPU status object or null |
| GET | `/api/runs/<run>` | none | 200 run detail object |
| GET | `/api/runs/<run>/metrics` | `?since=S` | 200 metric rows past S |
| GET | `/api/runs/<run>/bench` | none | 200 benchmark rows |
| GET | `/api/runs/<run>/log` | `?lines=N` (1 to 2000, default 200) | 200 `{"log": text}` |
| POST | `/api/runs/start` | `experiment`, `options`, `name`, `kind` | 200 `{"run": name}` |
| POST | `/api/runs/<run>/stop` | `{}` | 200 `{"ok": true}` |
| POST | `/api/runs/<run>/resume` | `steps` or generations fields | 200 `{"ok": true}` |
| POST | `/api/runs/<run>/notes` | `notes` | 200 `{"ok": true}` |
| POST | `/api/runs/<run>/replays` | `genome`, `rank`, `seed`, extras | 202 replay job object |
| GET | `/api/runs/<run>/replays` | none | 200 replay files and jobs |
| GET | `/api/runs/<run>/replays/<name>` | none | 200 replay `.npz` file bytes |
| GET | `/api/runs/<run>/replays/<name>/data` | none | 200 replay JSON data |
| POST | `/api/runs/<run>/replays/<name>/branch` | `step`, `seed`, `edits` | 200 `{"id": branch}` |
| POST | `/api/runs/<run>/branches` | `seed`, `map`, `benchmark`, `edits` | 200 `{"id": branch}` |
| POST | `/api/runs/<run>/maps` | `name`, `branch_id`, `replay`, `step` | 200 `{name, step, hash}` |
| POST | `/api/runs/<run>/branches/<id>/control` | `action`, `edits`, `n` | 200 branch control result |
| GET | `/api/runs/<run>/branches/<id>/state` | none | 200 branch meta, shapes, and edits |
| GET | `/api/viewer` | none | 200 viewer status or null |
| POST | `/api/viewer/start` | `snapshot`, `rank`, `seed` | 200 viewer start result |
| POST | `/api/viewer/stop` | `{}` | 200 `{"ok": true}` |

Run start `kind` defaults to `train`.
Kind `es` starts an evolution search run.
Resume accepts `steps`, `generations`, or nested `options` values.
Replay start also accepts `genome_file`, `steps`, `benchmark`, `group_mode`, and `activity`.

Branch create needs a start `step` and a `seed`.
Step zero branch create needs `seed`.
The `map` field takes `empty`, `random`, a saved name, or a kind object.
Map save needs a `name`.
Viewer start takes a snapshot name or a genome `.npz` file.

Viewer routes return 400 when the dashboard has no viewer.
Other viewer POST paths return 404.

### Static pages

`GET /` serves `web/index.html`.
Other GET paths outside `/api/` serve `.html`, `.css`, and `.js` files under `web/`.
Missing static files return 404.
