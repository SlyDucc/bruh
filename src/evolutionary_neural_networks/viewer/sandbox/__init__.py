"""Live material sandbox simulation modules for the viewer.

Start at `sim.py`, the entry point the server uses. `state.py` owns the world, and these modules act on it:

- `controls.py` applies page commands, and `view.py` answers page reads.
- `edit_history.py` keeps the undo and redo steps.
- `loop.py` is the background thread, and `runner.py` runs one step of it.
- `brain_runner.py` runs the agents' brains inside a step.
- `publish.py` sends snapshots and metrics to the page.

`settings.py`, `presets.py`, `agent_kinds.py`, and `body_slots.py` hold options, starting worlds, spawnable agents,
and slot resizing.
"""
