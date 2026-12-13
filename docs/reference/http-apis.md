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
| 8080 | Matter viewer | `viewer/matter.py` |
| 8091 | Matter viewer manual checks | `viewer/matter.py` |

Port 8080 holds the owner live viewer.
Tests and review servers never contact port 8080.
Test servers use port 0 or a port from 8091 upward.

## Viewer server (shared)

`viewer/server.py` serves one simulation.
The matter command passes page `matter_viewer.html`.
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
