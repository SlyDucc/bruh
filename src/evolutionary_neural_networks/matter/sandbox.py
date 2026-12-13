"""Headless physics sandbox core: edits, ray picking, inspection, scenes.

Layer 7 module for brief 230 slice 1, as amended by mail 232. The
implementations live in `sandbox_edits`, `sandbox_ray`,
`sandbox_inspect`, and `sandbox_scene`; this module only re-exports
their public surface. This file quotes no catalog material name;
materials travel as integer ids only.
"""

from .sandbox_edits import MAX_BRUSH_RADIUS, TEMP_MAX, TEMP_MIN, apply_edit
from .sandbox_edits import _finish_cells as _finish_cells
from .sandbox_inspect import INTERACT_NAMES, agent_vision_mask, decode_action_logits, inspect_cell
from .sandbox_ray import ray_pick_voxel
from .sandbox_scene import (
    PASS_NAMES,
    SCENE_FORMAT_VERSION,
    Scene,
    empty_bodies,
    load_scene,
    save_scene,
    step_scene_ticks,
)

__all__ = [
    "INTERACT_NAMES",
    "MAX_BRUSH_RADIUS",
    "PASS_NAMES",
    "SCENE_FORMAT_VERSION",
    "TEMP_MAX",
    "TEMP_MIN",
    "Scene",
    "agent_vision_mask",
    "apply_edit",
    "decode_action_logits",
    "empty_bodies",
    "inspect_cell",
    "load_scene",
    "ray_pick_voxel",
    "save_scene",
    "step_scene_ticks",
]
