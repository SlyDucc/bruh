"""Draw occasional coherent changes in a sensory response or an action bias at several score scales."""

import numpy as np
import torch

from evolutionary_neural_networks.brains.io import CAMERA_INPUTS
from evolutionary_neural_networks.scenarios.foraging import (
    conditional,
    credit,
    mobility,
    steering,
    thermogenesis,
    wind,
)
from evolutionary_neural_networks.scenarios.foraging.actions import AIMS
from evolutionary_neural_networks.sim_adapter.agents import SCALAR_INPUTS
from evolutionary_neural_networks.tensors import tree_leaves


def _blocks(layout, action, motors, air, release):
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
    for matrix in (air, release):
        if matrix is None:
            continue
        rows = layout.projected + credit.MOTORS + credit.TOOLS
        scores = matrix.reshape(rows, -1)[layout.projected :]
        yield scores[: credit.MOTORS], False
        yield scores[credit.MOTORS :], False


def draw(layout, action, motors, air, rng, scale, *, heating=None, release=None, choices=None):
    """Change one block along a random output direction and a random mixture of its inputs."""
    blocks = list(_blocks(layout, action, motors, air, release))
    if heating is not None:
        blocks.append((heating, False))
    index = rng.integers(len(blocks) + int(choices is not None))
    if index == len(blocks):
        conditional.perturb(choices, rng, scale)
        return
    block, relative = blocks[index]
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
    inherited = (family.values, family.rates, family.rules, family.credit_rules, family.mobility, family.alignment)
    for rows in (*tree_leaves(family.brains), *inherited):
        if rows is not None:
            rows[slots].copy_(rows[:1])

    # Generate shifts on the host for deterministic draws and one transfer per matrix.
    count = len(family.action[slots])
    tensors = family.action, family.motors, family.wind, family.heating, family.handling, family.conditional
    shifts = [None if t is None else np.zeros((count, t.shape[-1]), dtype=np.float32) for t in tensors]
    if observations is not None:
        delta = mobility.perturb(observations, rng)
        family.mobility[1, : mobility.WIDTH].add_(family.mobility.new_tensor(delta))
    for i in range(int(observations is not None), count):
        action, motors, air, heating, release, choices = (None if shift is None else shift[i] for shift in shifts)
        draw(family.policy.layout, action, motors, air, rng, scale, heating=heating, release=release, choices=choices)
    for rows, shift in zip(tensors, shifts, strict=True):
        if rows is not None:
            rows[slots].copy_(rows[:1] + rows.new_tensor(shift))


def heat_response(rows, rng):
    """Draw a sparse heat row with the transition inside the range of recent living inputs."""
    varying = np.flatnonzero(np.ptp(rows[:, 1:], axis=0) > 0) + 1
    if not varying.size:
        return None
    count = min(varying.size, rng.integers(1, 3))
    indices = rng.choice(varying, size=count, replace=False)
    direction = np.zeros(mobility.WIDTH, dtype=np.float32)
    direction[indices] = rng.standard_normal(count)
    scores = rows @ direction
    low, high = np.quantile(scores, (0.1, 0.9))
    # A rare binary input can have identical deciles. Keep small numerical differences from exploding.
    width = max(high - low, 0.25 * np.ptp(scores), 0.05 * np.linalg.norm(direction))
    if not width:
        return None
    gain = 2 ** rng.uniform(-1, 1) / width
    direction *= gain
    direction[0] = 0.5 - gain * rng.uniform(low, high)
    return direction


def isolate(family, slot):
    """Restore the incumbent's entire policy before a focused mutation."""
    inherited = (family.values, family.rates, family.rules, family.credit_rules)
    controls = (
        family.action,
        family.motors,
        family.wind,
        family.mobility,
        family.handling,
        family.conditional,
        family.heating,
    )
    for tensor in (*tree_leaves(family.brains), *inherited, *controls, family.alignment):
        if tensor is not None:
            tensor[slot].copy_(tensor[0])


def calibrate_maxout(family, rows, seed, *, children, reserved, sampled=False):
    """Try a movement response without consuming the draws for any of the other children."""
    slot = 1 + 2 * reserved
    if slot > children or rows is None:
        return False
    delta = mobility.second_response(family.mobility[0], rows, seed)
    if delta is None:
        return False
    if sampled:
        pair = mobility.sampled_pair(family.mobility[0], rows, seed, delta)
        if pair is None:
            return False
        isolate(family, slot)
        family.mobility[slot].copy_(family.mobility.new_tensor(pair))
        return True
    isolate(family, slot)
    second = family.mobility[slot, mobility.WIDTH :]
    second.add_(second.new_tensor(delta))
    return True


def vary_aim(family, seed, count):
    """Offer alternatives to a saturated aim without disturbing the other choices in that child."""
    if not count:
        return
    rng = np.random.default_rng([seed, 6])
    layout = family.policy.layout
    directions = layout.split(family.action[0]).tool[:, layout.shared : layout.shared + len(AIMS)]
    # Leave odd slots for focused responses and slot two for a pending confirmation.
    for index in range(count):
        slot = 4 + 2 * index
        isolate(family, slot)
        verb = int(rng.integers(len(directions)))
        sample = rng.standard_normal(len(AIMS)) * 2 ** rng.uniform(-2, 2)
        conditional.redraw_aim(family.conditional[slot], directions[verb], verb, directions.new_tensor(sample))


def focus_hand(family, seed, scale, *, children, reserved):
    """Use a free focused slot for one verb without displacing heat, mobility or an archive reference."""
    slot = children - int(children % 2 == 0)
    if family.alignment is None or not scale or slot < 1 + 2 * reserved:
        return
    isolate(family, slot)
    row = family.alignment[slot]
    rng = np.random.default_rng([seed, 3])
    index = int(rng.integers(len(row)))
    row[index].lerp_(row.new_tensor(rng.random()), min(1.0, scale))


def calibrate_heat(family, rows, seed, *, mobility_draw, children):
    """Give one existing child a fresh heat row while retaining the parent's other inherited parameters."""
    if children == 0 or rows is None:
        return
    rng = np.random.default_rng([seed, 1])
    slot = 3 if mobility_draw else 1
    if slot > children:
        # With only one focused slot, give the two controls equal chances to use it.
        if rng.integers(2):
            return
        slot = 1
    response = heat_response(rows, rng)
    if response is None:
        return
    isolate(family, slot)
    # A clipped parent can hide arbitrarily large offsets. Replace this one row including its recurrent tail.
    weights = family.heating[slot]
    weights.zero_()
    weights[: mobility.WIDTH].copy_(weights.new_tensor(response))
