---
type: How-To
title: "How to use the physics sandbox"
description: "Shows how to start the 3D physics sandbox, edit cells, reach the interior, and save or load scenes."
status: active
tags:
  - matter
  - sandbox
  - physics
  - viewer
generated:
  by: human+agent
  at: "2026-12-11T00:00:00Z"
stale_after: "2027-06-11"
---

# How to use the physics sandbox

Use the sandbox to build and test a 3D matter world in a browser.
You edit the world in the WebGL2 3D view only.
The Side and Top 2D slices stay read-only.
You can pause the world, edit it, and run it again.
For cell fields, materials, passes, senses, and actions, read the [matter guide](../reference/matter-guide.md).

## Prerequisites

- Set up the venv as the `README.md` file shows.
- Start each command from the repository root.

## Start the sandbox

1. Start the viewer with the sandbox flag:

   ```bash
   .venv/bin/python -m evolutionary_neural_networks.viewer.matter --sandbox
   ```

2. Open the address that the server prints in your browser.
3. Wait for the 3D view to show the starting world.
4. Press `Space` or `P`, or click **Resume**, to run the world.

The sandbox starts paused on the `empty` preset.
Pass `--preset NAME` to start from a named preset.
Pass `--grid X Y Z` to set the grid size at start.
Pass `--scene FILE` to load a saved `.npz` scene at start.
The `--scene` flag turns sandbox mode on.

Pass `--cpu` to run the world on the CPU.
Pass `--gpu` to run the world on a GPU.
Pass `--physics-ticks N` to set physics ticks per step.
The range for `N` is 1 to 16.
The default is the value saved with the `--genome` file, or 4 without one.

Pass `--genome FILE` to run a saved genome.
The sandbox uses the vision, eat cost, inventory, signal, and fluid settings of its training run.
An older file without these settings gets the default values.
A scene file keeps its own ticks, rates, and fluid solver.

Pass `--no-warmup` to turn off background warmup at start.
Do not pass `--cpu` and `--gpu` together.
The command gives exit code `2` and prints an error to stderr.

```bash
.venv/bin/python -m evolutionary_neural_networks.viewer.matter --sandbox --grid 32 16 32 --preset water_cycle
```

```bash
.venv/bin/python -m evolutionary_neural_networks.viewer.matter --scene saved-scene.npz
```

## Choose a device

The server prints the chosen device and the reason at start.
With `--sandbox`, the server probes the GPU first.
The probe reads the card name, used memory, total memory, and util.
The server chooses the GPU only when both limits hold.

Free memory stays at 3000 MB or more.
Free memory also covers 0.20 of the total memory plus 1024 MB.
The card util stays at or under 20 percent.
The server falls back to the CPU when a limit fails.
`--cpu` forces the CPU.

`--gpu` forces a GPU.
When you pass neither flag, a non-empty `JAX_PLATFORMS` wins.
Without `--sandbox`, the default device is the CPU.
Pass `--gpu` to opt in to a GPU for the non-sandbox viewer.

For the sandbox, the server caps viewer VRAM at a fraction of 0.20.
The cap uses `XLA_PYTHON_CLIENT_MEM_FRACTION`.
The server keeps a value that you set in the environment.

```bash
.venv/bin/python -m evolutionary_neural_networks.viewer.matter --sandbox --cpu
```

```bash
.venv/bin/python -m evolutionary_neural_networks.viewer.matter --sandbox --gpu --physics-ticks 2
```

## Use the compile cache and warmup

The server sets `JAX_COMPILATION_CACHE_DIR` to `.cache/jax` in the repository root.
The cache persists across runs on the same machine.
Repeat starts then reuse compiled kernels from disk.
The server sets `JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS` to `0`.
The server sets `JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES` to `-1`.
These two values cache each compile, even a fast one.

Set `ENN_NO_JAX_CACHE=1` to turn the cache off.
The fallback cache path is `~/.cache/enn-jax`.

```bash
ENN_NO_JAX_CACHE=1 .venv/bin/python -m evolutionary_neural_networks.viewer.matter --sandbox
```

At start, the server warms up the physics path in a background thread.
Warmup compiles and dry-runs one physics tick.
Warmup never blocks edits or status requests.
Warmup never changes the step count or the tick count.

Pass `--no-warmup` to skip warmup.
The first step then pays the compile cost.
Read the compile banner section for the warmup state.

## Pick a safe port

`/api` tests and manual checks never use port 8080.
Port 8080 stays reserved for the live viewer.
Test servers bind port 0, and the system gives a free port.
Manual check servers use `--port` with 8090 or a higher value.

```bash
.venv/bin/python -m evolutionary_neural_networks.viewer.matter --sandbox --port 8091
```

## Presets

Choose a preset from the preset loader in the browser.
You can also pass `--preset NAME` at start.
The preset names are `empty`, `ecosystem`, `building`, `step_up`, and `water_cycle`.
The next names are `fire_cycle`, `plant_cycle`, `support_collapse`, `powder_flow`, and `comm`.
The environment types are `wetland`, `arid`, `forest`, `highlands`, `patchwork` (ADR 0024), and `sinkholes` (ADR 0035).

## Move the camera

| Action | Control |
| :--- | :--- |
| Orbit | Drag with the right mouse button |
| Pan | Drag with the middle mouse button |
| Pan | `Shift` and drag with the right mouse button |
| Pan | `Space` and drag with the left mouse button |
| Zoom | Mouse wheel, or pinch with two fingers |
| Orbit on a trackpad | `Alt` and drag with the left mouse button |
| Pan on a trackpad | `Shift` and `Alt` and drag with the left mouse button |
| Pan the camera focus | `W`, `A`, `S`, `D` |
| Raise or lower the focus | `Q` and `E` |
| Focus on a cell | `F` |
| Reset the 3D view | `Shift` and `F` |

A right-button drag orbits the camera.
A short right-button click does not orbit.
The short click has a tool action.
Read the Tools section for that action.

## Use the work plane

The work plane is a visible grid.
You use the plane to place cells in empty air.
The plane starts horizontal at the top of the floor.
The toolbar shows the plane axis and the plane index.

1. Move the pointer over empty air near the plane.
2. Check that the ghost preview sits in a plane cell.
3. Click with the **Attach** tool to fill that cell.

| Action | Control |
| :--- | :--- |
| Move the plane by one cell | `PageUp` or `PageDown` |
| Move the plane by one cell | `Shift` and mouse wheel |
| Make the plane match the X axis | `X`, or the toolbar toggle |
| Make the plane match the Y axis | `Y`, or the toolbar toggle |
| Make the plane match the Z axis | `Z`, or the toolbar toggle |
| Turn the plane on or off | `Shift` and `P`, or the toolbar toggle |

A voxel in front of the plane wins over the plane.
The pointer then targets that voxel, not the plane cell.
Turn the plane off to target air past the plane.
The ghost preview shows plane targets and cut targets too.

## Use the tools

Choose a material from the palette first.
The palette groups materials by state.
Press `/` to search the palette.
Use the mouse, or press the tool key.

| Tool | Key | Action |
| :--- | :--- | :--- |
| Attach | `T` or `1` | Place material on the face of the hit cell |
| Erase | `R` or `2` | Erase the hit cell to air |
| Box | `B` or `3` | Fill a box from two corners and a height |
| Heat/Cool | `H` or `4` | Set or change the temperature of cells |
| Charge | `C` or `5` | Set the charge of cells |
| Inspect | `I` or `6` | Show the fields and reactions of a cell |
| Spawn Agent | `G` or `7` | Add an agent at the target cell |

Set the brush radius from 0 to 8.
Press `[` and `]` to change the radius.
Press `-` and `+` to change the radius too.
Press `V` to swap the cube brush and the sphere brush.

### Attach and erase cells

1. Choose **Attach**, and hover over a face of a cell.
2. Confirm that the ghost sits on the face side of the hit cell.
3. Click to place material in the ghost cells.

Choose **Erase** to clear the hit cell to air.
Hold `Shift` and click to swap the two tools.
Hold `Shift` with **Attach** to erase the hit cell.
Hold `Shift` with **Erase** to attach on the face side.
The ghost changes at once when you press `Shift`.

Do a short right-button click to erase fast.
The click erases the hit cell to air.
Use this action when you do not want a tool switch.

Do a short middle-button click to pick a material.
A short `Alt` and left-button click picks a material too.
This eyedropper action copies the material of the hit voxel.
The palette then uses that material for **Attach**.

### Make a box

1. Choose **Box**.
2. Click and drag to set two corners on a surface.
3. Move the pointer up or down to set the box height.
4. Click again to commit the box.

The surface can be a voxel face.
The surface can be the work plane.
The surface can be a cut face.
The height runs along the surface normal.
Press `Esc` or choose another tool to cancel the box.
You can orbit and pan the camera before you commit the box.
Hold `Shift` for the first corner to make an erase box.

### Heat cells and set charge

Choose **Heat/Cool** to heat or cool cells.
Hold `Shift` to swap heat and cool.
Set the target temperature in the tool bar.
Choose **Charge** to set the charge of cells.
Set the charge value in the tool bar.

### Inspect a cell

1. Choose **Inspect**.
2. Click a cell in the 3D view.
3. Read the material, fields, and reactions in the panel. The values update while the world runs.

The panel lists the cell fields.
The panel lists contact reactions with the six face neighbors.
The panel marks each reaction as eligible now or not eligible now.
Click an agent with **Inspect** to select the agent and show its senses.
The selection and the senses move with the agent. The cell values update while the world runs.

### Spawn an agent

1. Choose **Spawn Agent**.
2. Choose an agent kind from the dropdown.
3. Choose a facing value from 0 to 3.
4. Click a face in the 3D view to add the agent.

The agent spawns in the cell on the face side of the hit cell.
Use the agent panel to inspect the senses of an agent.
Use the panel to delete an agent or clear all agents.

## Reach the interior

Use the cut sliders on the **View** page to open the world.
`Cut X`, `Cut Y`, and `Cut Z` hide cells past the cut index.
You can then click cells inside the world. The tools reach only the visible cells.
A cut face counts as a surface for tools.
You can attach on the first cell past a cut.

1. Move `Cut X`, `Cut Y`, or `Cut Z` to open the world.
2. Hover inside the opening and check the ghost preview.
3. Click to edit the cell that the ghost marks.

Use **Reset cuts** to restore the full world view.
Tick **Show shell** to draw and target the outer shell.
Clear **Show shell** to hide the shell from view and from picking.
The outer shell stays protected from edits by default.

Hide a material with the eye toggle in the palette.
Hidden materials vanish from the 3D view.
Hidden materials also vanish from picking.
Use **Hide liquids** and **Hide gases** for a fast state filter.
Show the material again with the same eye toggle.

## Use the bottom play bar

The play bar sits at the bottom of the 3D panel.
You reach every playback control in one place.
Each control gives a hit target of at least 40px.
The header keeps the title, the status line, the message, and **Theme**.
The play bar holds the playback controls only.

| Control | Id | Action |
| :--- | :--- | :--- |
| Pause and Resume | `#pause` | Hold or run the world |
| Step | `#step` | Run one step while paused |
| Reset | `#reset` | Restart the world from the seed |
| Speed | `#speed` | Set the ticks per second cap |
| Steps/tick | `#spt` | Set the steps per tick |
| Ticks/step | the Ticks/step control | Set physics ticks in each step |
| Seed | `#seed` | Set the seed for the next reset |
| Stats | `#perf-toggle` | Show or hide the perf panel |

Speed caps the tick rate at 1, 2, 5, 10, 20, 30, or 60 TPS. The default is 30.
Steps/tick offers 1, 2, 4, 8, or 16 steps.
Each tick shows only its last step, so more steps per tick run faster on screen.
Ticks/step offers 1, 2, or 4 physics ticks.
The server accepts physics ticks from 1 to 16.

Change Ticks/step at any time, even while the world runs.
The change triggers no new physics compile.
The play bar shows a one-line CPU hint near Ticks/step on the CPU.

Steps/tick and Ticks/step do different jobs.
Steps/tick sets how many steps run per tick.
Ticks/step sets how many physics ticks run in each step.
Press `Space` or `P` to toggle Pause and Resume too.

### Feel instant controls

Click Pause, Resume, or Reset, and the button reacts at once.
The label flips on the same frame as the click.
The status text flips at the same time.
The change hits the screen before the server reply lands.
The page restores the prior state when the request fails.

Pause, Resume, Speed, and Reset never wait for pending edits.
Reset drops unsent edits at once and clears the world on the server.
The cleared world comes back in one snapshot round trip.
Pending edits show in the ghost preview on the click frame.
Undo and Redo still wait for pending edits, by design.

### Read the compile banner

The compile banner appears in the 3D panel while the server compiles.
The banner names the current job, such as `physics` or `agents`.
A brain job reads as `brain:<kind>`.
The banner shows the elapsed seconds for the current job.
The state runs from warming to compiling to ready.
The banner hides at the ready state.

Edits and status requests still work during a compile.
The status line shows the device and the last step time in ms.

### Read the perf panel

Click **Stats** in the play bar to open the perf panel.
Click **Stats** again to hide the panel.
The panel shows frame, draw, edit, and step readings:

- **Frame p50 and p95:** the time between frames, in ms.
- **Draw p95:** the draw time per frame at the 95th percentile.
- **Edit p50 and p95:** the time from an edit to the next snapshot, in ms.
- **Step ms:** the last server step time in ms.
- **Samples:** the count of frames in the current window.

A frame p95 under 16.7 ms keeps motion smooth at 60 frames per second.
Drag the camera and paint cells to stress the readings.
Use the panel to find slow frames before you file a report.

## Run, undo, and snapshot

Press `.` or `ArrowRight` to run one tick.
Hold `Shift` with `.` to run four ticks.
Use **+1t** and **+4t** in the dock for the same steps.
Use **+16t** or a custom count for a longer run.

Press `Ctrl` and `Z` to undo an edit.
Press `Ctrl` and `Shift` and `Z` to redo an edit.
Press `Ctrl` and `Y` to redo too.
Use **Undo**, **Redo**, **Snapshot**, and **Restore** in the dock.

**Snapshot** saves a bookmark of the full scene in memory.
**Restore** returns the world to that bookmark.
Undo and redo act on edits. All cells that you change in one drag are one step.
Undo restores only the cells that the edit changed. The other cells keep the result of the ticks since then.
If an edited material moved since the edit, the moved material stays.
Undo of a **Heat/Cool** edit restores the temperature only. Ice that became steam stays steam.
**Restore**, **Reset**, a preset, and a loaded scene clear the undo and redo steps.
Snapshot and restore act on the full scene.

## Turn passes on and set rates

The dock lists nine passes by name.
The pass names are `move`, `support`, `react`, and `heat`.
The next names are `fire`, `charge`, `life`, `fields`, and `moisture`.

1. Tick a pass checkbox to turn the pass on or off.
2. Set the rate input next to a pass to change its rate.
3. Click **Apply passes** to send the settings.
4. Run ticks and read the result in the 3D view.

A rate greater than 1 runs the pass on fewer ticks.
Turn a pass off to isolate the effect of the other passes.
The rates follow Ticks/step as they do in training, until you change a rate.

## Save and load a scene

1. Click **Save scene** in the dock to download the scene as `scene.npz`.
2. Choose a `.npz` file with the scene file input in the dock to load it.
3. Check the 3D view and the dock status after the load.

Pass `--scene FILE` at start to load a scene file.
The load restores cells, agents, seed, and pass settings.
If the scene has another grid size, the page reloads.
If the load fails, the dock shows the reason.
The reload gives the same world that you saved.
In a running world, the save waits for the current step to end.

## Use the sandbox without a browser

Python code uses the same edit gate as the browser.
Call `apply_edit` to change cells.
Call `load_scene` to read a saved scene.
Save a scene with `save_scene`.
Run ticks with `step_scene_ticks`.

```python
from evolutionary_neural_networks.matter.sandbox import apply_edit, load_scene

scene = load_scene("saved-scene.npz", chem)
edit = {"op": "paint", "x": 4, "y": 2, "z": 4, "material": soil_id}
cells = apply_edit(scene.cells, edit, chem)
```

Use `load_scene` as a `pytest` fixture:

```python
import pytest
from evolutionary_neural_networks.matter.sandbox import load_scene


@pytest.fixture
def saved_scene(chem):
    return load_scene("saved-scene.npz", chem)
```

Pass the `chem` object from your matter tests.
Replace `soil_id` with a material id from the same `chem` object.
`apply_edit` returns new cells and does not change the input cells.
The browser tools and Python tests share this one edit path.
The shell guard applies in Python code too.

## Troubleshooting

- **Attach does nothing in empty air:** Turn the work plane on, and move the plane into the grid.
- **The ghost sits in the wrong cell:** Check the cut sliders, and check hidden materials in the palette.
- **Edits skip the outer cells:** Tick **Show shell** to target the shell. The shell guard protects edge cells by default.
- **The plane stays out of view:** Press `F` on a cell, and check the plane index in the toolbar.
- **A box does not commit:** Drag up or down to set a height, and click again to commit.
- **Undo does nothing:** Undo acts on edits only, so restore a snapshot for a full scene reset.
- **The server picks the CPU for `--sandbox`:** The probe found free memory under 3000 MB.
  The probe found free memory under 0.20 of the total plus 1024 MB, or util over 20 percent.
  Free the card, or pass `--gpu`.
- **The first step takes long:** Start without `--no-warmup`, so background warmup pays the compile cost first.
- **The compile banner stays open:** Read the job label and the elapsed seconds, and wait for the ready state.
  Copies of the cache speed up later starts.
- **Frame p95 stays high in the perf panel:** Lower Ticks/step, shrink the grid, or pause agents before you paint.
- **A manual check port fails:** Bind port 0 for tests, or use `--port` with 8090 or a higher value.
  Never use port 8080 for checks.
