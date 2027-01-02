"""Measure occupied shelter geometry after physics, independently of action or fitness scores."""

import numpy as np
import torch

from evolutionary_neural_networks.scenarios.foraging.weather import windbreaks
from evolutionary_neural_networks.sim_adapter.chemistry import SOLID

FACES = ("-x", "+x", "-z", "+z", "above", "below", "two_above")


def neighbors(material, pos):
    """Read the four adjacent sides and the ceiling in world coordinates for each recorded body."""
    _, width, height, depth = material.shape
    x, y, z = pos.long().unbind(-1)
    # Inactive slots can have sentinel coordinates. Their samples do not enter occupancy statistics.
    offset = height * depth
    index = x.clamp(1, width - 2) * offset + y.clamp(1, height - 2) * depth + z.clamp(1, depth - 2)
    ceiling = index + torch.where(y < height - 2, 2 * depth, depth)
    sites = torch.stack(
        (index - offset, index + offset, index - 1, index + 1, index + depth, index - depth, ceiling), -1
    )
    return material.flatten(1).gather(1, sites.flatten(1)).reshape_as(sites)


def record(state, chem):
    """Keep observed fuel separate from new ignitions or any claim about who produced the heat."""
    bodies = state.bodies
    wood = chem.names.index("wood")
    contact = neighbors(state.cells.material, bodies.pos)
    burning = neighbors(state.cells.burn, bodies.pos)
    lit = (burning[..., :6] > 0) & (contact[..., :6] == wood)
    carried = (bodies.inv_mat == wood) & (bodies.inv_burn > 0) & bodies.inv_has.bool()
    return dict(neighbors=contact, near_burning_wood=lit.any(-1), carried_embers=carried.sum(-1, dtype=torch.int32))


def fire(data):
    """Count successful transfers from changes to the burning wood inventory."""
    held = data["carried_embers"]
    delta = np.diff(held, axis=1, prepend=np.zeros_like(held[:, :1]))
    live = data["track"][..., 5] > 0
    pickup = (delta > 0) & (data["edits"][..., 2] > 0) & live
    release = (delta < 0) & (data["edits"][..., 1] > 0) & live
    near = data["near_burning_wood"] & live
    return dict(
        pickups=int(pickup.sum()),
        placements=int(release.sum()),
        carriers=int(pickup.any(1).sum()),
        placers=int(release.any(1).sum()),
        adjacent_steps=int(near.sum()),
        adjacent_bodies=int(near.any(1).sum()),
    )


def _longest(inside, position):
    if not inside.any():
        return 0
    # A move between adjacent rooms starts a new stay.
    continuation = np.zeros_like(inside)
    same = (position[:, 1:] == position[:, :-1]).all(-1)
    continuation[:, 1:] = inside[:, 1:] & inside[:, :-1] & same
    time = np.arange(inside.shape[1])[None, :, None]
    start = np.maximum.accumulate(np.where(continuation, 0, time), axis=1)
    return int(((time - start + 1) * inside).max())


def measure(material, track, chem):
    """Separate solid construction from powder windbreaks, excluding the map boundary and dead bodies."""
    live = track[..., 11] > 0
    barrier = windbreaks(chem).numpy()
    barrier[chem.names.index("bedrock")] = False
    solid = (chem.state.numpy() == SOLID) & barrier
    faces = solid[material]
    walls = faces[..., :4].sum(-1)
    roof = faces[..., 4]
    inside = live & (walls == 4) & roof
    return dict(
        open_top_steps=np.bincount(walls[live & ~roof], minlength=5).tolist(),
        roofed_steps=np.bincount(walls[live & roof], minlength=5).tolist(),
        enclosed_bodies=int(inside.any(axis=1).sum()),
        longest_stay=_longest(inside, track[..., 6:9]),
        enclosed_steps_with_powders=int((live & barrier[material[..., :5]].all(-1)).sum()),
        higher_ceiling_steps=int((live & ~roof & faces[..., 6]).sum()),
    )
