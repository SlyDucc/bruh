"""Live material sandbox simulation modules for the viewer.

Start at `sim.py`, the entry point the server uses. It builds these parts, and each part owns its own data:

- `state.py` owns the world: cells, bodies, agent slots, random key, pass settings, and undo history.
- `step_gate.py` owns the step lock, and lets page edits go ahead of a running step.
- `run_control.py` owns the run flags, queued work, and speed.
- `compile_tracker.py` owns the compile count and progress.
- `publish.py` owns the page snapshot, the metrics rows, and the epoch.

These modules act on the parts through their public methods:

- `controls.py` applies page commands and scene files, and `view.py` answers page reads.
- `loop.py` is the background thread, and `runner.py` runs one step of it.
- `brain_runner.py` runs the agents' brains inside a step.

`edit_history.py`, `settings.py`, `presets.py`, `agent_kinds.py`, and `body_slots.py` hold undo steps, options,
starting worlds, spawnable agents, and slot changes.
"""
