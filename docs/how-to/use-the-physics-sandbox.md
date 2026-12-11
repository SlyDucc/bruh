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

```bash
.venv/bin/python -m evolutionary_neural_networks.viewer.matter --sandbox --grid 32 16 32 --preset water_cycle
```

```bash
.venv/bin/python -m evolutionary_neural_networks.viewer.matter --scene saved-scene.npz
```

## Presets

Choose a preset from the preset loader in the browser.
You can also pass `--preset NAME` at start.
The preset names are `empty`, `ecosystem`, `building`, `step_up`, and `comm`.
The cycle scenes are `water_cycle`, `fire_cycle`, and `plant_cycle`.
The last two cycle scenes are `support_collapse` and `powder_flow`.
The `step_up` and `comm` names appear when the project has those scenes.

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
| Zoom on a trackpad | `Ctrl` and `Alt` and drag with the left mouse button |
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
Press `Esc` to cancel the box.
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
3. Read the material, fields, and reactions in the panel.

The panel lists the cell fields.
The panel lists contact reactions with the six face neighbors.
The panel marks each reaction as eligible now or not eligible now.

### Spawn an agent

1. Choose **Spawn Agent**.
2. Choose an agent kind from the dropdown.
3. Choose a facing value from 0 to 3.
4. Click a face in the 3D view to add the agent.

The agent spawns in the cell on the face side of the hit cell.
Use the agent panel to inspect the senses of an agent.
Use the panel to delete an agent or clear all agents.

## Reach the interior

Use the cut sliders to open the world.
`Cut X`, `Cut Y`, and `Cut Z` hide cells past the cut index.
You can then click cells inside the world.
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
Undo and redo act on edits.
Snapshot and restore act on the full scene.

## Turn passes on and set rates

The dock lists eight passes by name.
The pass names are `move`, `support`, `react`, and `heat`.
The next names are `fire`, `charge`, `life`, and `fields`.

1. Tick a pass checkbox to turn the pass on or off.
2. Set the rate input next to a pass to change its rate.
3. Run ticks and read the result in the 3D view.

A rate greater than 1 runs the pass on fewer ticks.
Turn a pass off to isolate the effect of the other passes.

## Save and load a scene

1. Click **Save** in the dock to download the scene as `.npz`.
2. Click **Load** and choose a `.npz` file to load it.
3. Check the 3D view and the dock status after the load.

Pass `--scene FILE` at start to load a scene file.
The load restores cells, agents, seed, and pass settings.
The reload gives the same world that you saved.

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
