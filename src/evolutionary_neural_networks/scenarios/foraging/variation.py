"""Draw occasional coherent changes in a sensory response or an action bias at several score scales."""

import numpy as np
import torch

from evolutionary_neural_networks.brains.io import CAMERA_INPUTS
from evolutionary_neural_networks.scenarios.foraging import credit, mobility, steering, thermogenesis, wind
from evolutionary_neural_networks.scenarios.foraging.actions import AIMS
from evolutionary_neural_networks.sim_adapter.agents import SCALAR_INPUTS
from evolutionary_neural_networks.tensors import tree_leaves


def _blocks(layout, action, motors, air):
    """Expose the same body sensors for discrete and continuous actions, leaving recurrent state intact."""
    body = slice(CAMERA_INPUTS, CAMERA_INPUTS + SCALAR_INPUTS)
    parts = layout.split(torch.from_numpy(action))
    moves = parts.motor.numpy()
    tools = parts.tool.numpy()
    shared = tools[:, : layout.shared]
    yield moves[:, -1:], False
    yield moves[:, body], False
    yield shared[:, -1:], True
    yield shared[:, body], True
    yield tools[:, layout.shared : layout.shared + len(AIMS)], False
    if motors is not None:
        controls = motors.reshape(steering.CONTROLS, steering.FEATURES)
        yield controls[:, -1:], False
        yield controls[:, body], False
    if air is not None:
        scores = air.reshape(-1, len(wind.CHANNELS))[layout.projected :]
        yield scores[: credit.MOTORS], False
        yield scores[credit.MOTORS :], False


def draw(layout, action, motors, air, rng, scale, *, heating=None):
    """Change one block along a random output direction and a random mixture of its inputs."""
    blocks = list(_blocks(layout, action, motors, air))
    if heating is not None:
        blocks.append((heating, False))
    block, relative = blocks[rng.integers(len(blocks))]
    if block is heating:
        # The bounded heat command receives body and wind inputs plus a unit-normalized group of recurrent inputs.
        scale /= np.sqrt(len(thermogenesis.BODY) + len(wind.CHANNELS) + 1)
        block = block[None]
    rows, columns = block.shape
    direction = rng.standard_normal(rows + relative)
    if relative:
        # A fixed zero represents the empty interaction. Draw its offset too, then subtract it from every row.
        direction = direction[1:] - direction[0]
    inputs = rng.standard_normal(columns) if columns > 1 else np.ones(1)
    block[:] = np.outer(direction, inputs) * (scale * 2 ** rng.uniform(-2, 2))


def interleave(family, rng, scale, observations=None):
    """Reserve one child for a calibrated movement response and keep other focused and ordinary draws."""
    slots = slice(1, None, 2) if scale else slice(1, 2)
    inherited = (family.values, family.rates, family.rules, family.credit_rules, family.mobility)
    for rows in (*tree_leaves(family.brains), *inherited):
        if rows is not None:
            rows[slots].copy_(rows[:1])

    # Generate shifts on the host for deterministic draws and one transfer per matrix.
    count = len(family.action[slots])
    tensors = family.action, family.motors, family.wind, family.heating
    shifts = [None if t is None else np.zeros((count, t.shape[-1]), dtype=np.float32) for t in tensors]
    if observations is not None:
        delta = mobility.perturb(observations, rng)
        family.mobility[1].add_(family.mobility.new_tensor(delta))
    for i in range(int(observations is not None), count):
        action, motors, air, heating = (None if shift is None else shift[i] for shift in shifts)
        draw(family.policy.layout, action, motors, air, rng, scale, heating=heating)
    for rows, shift in zip(tensors, shifts, strict=True):
        if rows is not None:
            rows[slots].copy_(rows[:1] + rows.new_tensor(shift))
