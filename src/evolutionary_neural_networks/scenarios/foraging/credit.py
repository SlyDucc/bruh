"""Learn delayed action preferences from each body's prediction errors and recent choices."""

from typing import NamedTuple

import torch
from torch import Tensor

from evolutionary_neural_networks.brains.plasticity import sigmoid
from evolutionary_neural_networks.scenarios.foraging.actions import AIMS, KINDS, MOVES
from evolutionary_neural_networks.scenarios.world.rollout import cuda_kernel

MOTORS = 2 * len(MOVES)
TOOLS = 1 + (KINDS - 1) * len(AIMS)
FEATURES = 10
OUTCOMES = 3
WIDTH = OUTCOMES + 2
DISCOUNT = 0.99


class History(NamedTuple):
    forecast: Tensor
    eligibility: Tensor
    preference: Tensor


def initial(weights):
    """Start with signed energy only. Evolution can use the other two predicted body changes."""
    return weights.new_tensor([1.0, 0.0, 0.0, -3.0, 3.5])


def start(energy):
    n = energy.numel()
    forecast = energy.new_zeros(n, FEATURES, OUTCOMES)
    eligibility = energy.new_zeros(n, MOTORS + TOOLS, FEATURES)
    return History(forecast, eligibility, torch.zeros_like(eligibility))


def _context(energy, health, temp, loaded, grounded, facing):
    # These are proprioceptive inputs, independent of the wind field, terrain IDs and event log.
    direction = facing[:, None] == torch.arange(4, device=energy.device)
    features = torch.stack((1 - loaded, loaded, 2 * energy - 1, 1 - health, temp, grounded), -1)
    vector = torch.cat((features, direction), -1)
    return vector / vector.square().sum(-1, keepdim=True).sqrt()


def _body(body, cfg):
    return _context(
        body.energy.flatten() / cfg.max_energy,
        body.health.flatten() / cfg.max_health,
        ((body.body_temp.flatten() - cfg.initial_temp) / 20).tanh(),
        body.inv_has.float().mean(-1).flatten(),
        body.grounded.float().flatten(),
        body.facing.flatten(),
    )


def _project(history, context):
    change = (history.preference * context[:, None]).sum(-1)
    return change.tanh().split((MOTORS, TOOLS), -1)


def scores(history, body, cfg):
    return _project(history, _body(body, cfg))


def _update(history, rule, current, following, outcome, chosen, exchanged, alive, survived):
    """Update the value forecast and replace the traces of the executed motion and aimed interaction."""
    rate, retention = sigmoid(rule[..., OUTCOMES:]).unbind(-1)
    rate = rate * alive
    future = DISCOUNT * survived[:, None] * following
    error = outcome + ((future - current)[:, :, None] * history.forecast).sum(1)
    forecast = history.forecast + (rate[:, None] * current)[:, :, None] * error[:, None]

    motor, tool = chosen.unbind(-1)
    verb = (tool + len(AIMS) - 1) // len(AIMS)
    # Inventory changes distinguish a real transfer from a repeated empty-handed command.
    transfer = (verb == 2) | (verb == 3)
    tool = torch.where(transfer & ~exchanged, 0, tool)
    rows = torch.arange(MOTORS + TOOLS, device=chosen.device)
    active = (rows == motor[:, None]) | (rows == MOTORS + tool[:, None])
    faded = history.eligibility * (DISCOUNT * retention[..., None, None])
    # The immediate cue model already sees this step's meal. Apply surprise to earlier choices only.
    modulation = (error * rule[..., :OUTCOMES]).sum(-1)
    preference = history.preference + (rate * modulation)[:, None, None] * faded
    traces = torch.where(active[:, :, None], current[:, None], faded)
    traces = torch.where(survived[:, None, None], traces, 0.0)
    return History(forecast, traces, preference)


def learn(history, rule, choice, before, after, reward, cfg):
    """Retain the observed energy change and separately forecast changes in health and temperature."""
    # Use the energy scale of Policy.choose. A large meal must not overpower the inherited movement readout.
    outcome = torch.stack((reward, after.health - before.health, after.body_temp - before.body_temp), -1) / 40
    transferred = before.inv_has.ne(after.inv_has).any(-1)
    update = cuda_kernel(_update) if reward.is_cuda else _update
    return update(
        history,
        rule,
        _body(before, cfg),
        _body(after, cfg),
        outcome.view(-1, OUTCOMES),
        choice[..., :2].reshape(-1, 2).long(),
        transferred.flatten(),
        before.alive.flatten(),
        after.alive.flatten(),
    )
