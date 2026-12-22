"""Worlds, tasks, and evolution stages shared by the experiments and the viewer.

- `environments/`: what a world looks like (terrain, biomes, spawn spots).
- `tasks/`: what the agents must do in it (world setup and rollout of each task).
- `evolution/`: how one generation becomes the next (selection, mutation, placement, population files).
- `runner/`: how a stage run goes from the command line to saved results.
- `evaluation/`: how each stage trains, scores, and judges its agents.
- `stage_common.py`: seeds, batching, and world setup that the folders share.
"""

from . import _moved

_moved.install()
