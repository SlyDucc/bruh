"""Learn delayed action preferences from each body's prediction errors and recent choices."""

from typing import NamedTuple

import torch
from torch import Tensor

from evolutionary_neural_networks.brains.plasticity import sigmoid
from evolutionary_neural_networks.scenarios.foraging.actions import AIMS, KINDS, MOVES
from evolutionary_neural_networks.scenarios.world.rollout import cuda_kernel
from evolutionary_neural_networks.sim_adapter.fields import HeatExchange

MOTORS = 2 * len(MOVES)
TOOLS = 1 + (KINDS - 1) * len(AIMS)
FEATURES = 10
OUTCOMES = 3
WIDTH = OUTCOMES + 2
ENERGY_WIDTH = 6
LONG_WIDTH = ENERGY_WIDTH + 2
ENERGY_WIDTHS = (ENERGY_WIDTH, LONG_WIDTH)
WIDTHS = (WIDTH, *ENERGY_WIDTHS)
AIR = 3
DISCOUNT = 0.99


class History(NamedTuple):
    forecast: Tensor
    eligibility: Tensor
    preference: Tensor


class EnergyHistory(NamedTuple):
    forecast: Tensor
    eligibility: Tensor
    preference: Tensor
    baseline: Tensor
    modulation: Tensor
    gain: Tensor


def initial(weights, mode="inherit"):
    """The six-parameter rule evolves how to learn from reserve changes, without changing the reward."""
    if mode == "energy":
        # Four logits control actor rate, trace retention, forecast rate and baseline rate.
        # The last two entries are the log energy scale and log action-score gain.
        return weights.new_tensor([-2.6, 2.35, -2.0, -1.1, -1.35, 2.0])
    if mode != "inherit":
        raise ValueError("Unknown action credit mode")
    return weights.new_tensor([1.0, 0.0, 0.0, -3.0, 3.5])


def start(energy, rule=None):
    n = energy.numel()
    if rule is not None and rule.shape[-1] in ENERGY_WIDTHS:
        forecast = energy.new_zeros(n, FEATURES + AIR)
        preference = energy.new_zeros(n, MOTORS + TOOLS, FEATURES + AIR)
        count = 2 if rule.shape[-1] == LONG_WIDTH else 1
        eligibility = energy.new_zeros(n, MOTORS + TOOLS, count * (FEATURES + AIR))
        return EnergyHistory(forecast, eligibility, preference, *(energy.new_zeros(n) for _ in range(3)))
    forecast = energy.new_zeros(n, FEATURES, OUTCOMES)
    eligibility = energy.new_zeros(n, MOTORS + TOOLS, FEATURES)
    return History(forecast, eligibility, torch.zeros_like(eligibility))


def _context(energy, health, temp, loaded, grounded, facing, air=None):
    # Combine body measurements before normalization so each trace has unit length.
    direction = facing[:, None] == torch.arange(4, device=energy.device)
    features = torch.stack((1 - loaded, loaded, 2 * energy - 1, 1 - health, temp, grounded), -1)
    vector = torch.cat((features, direction), -1)
    if air is not None:
        vector = torch.cat((vector, air.reshape(-1, AIR) / HeatExchange.wind_speed), -1)
    return vector / vector.square().sum(-1, keepdim=True).sqrt()


def _body(body, cfg, air=None):
    return _context(
        body.energy.flatten() / cfg.max_energy,
        body.health.flatten() / cfg.max_health,
        ((body.body_temp.flatten() - cfg.initial_temp) / 20).tanh(),
        body.inv_has.float().mean(-1).flatten(),
        body.grounded.float().flatten(),
        body.facing.flatten(),
        air,
    )


def _energy_context(body, cfg, air):
    if air is None:
        air = body.energy.new_zeros(body.energy.numel(), AIR)
    return _body(body, cfg, air)


def _project(history, context):
    change = (history.preference * context[:, None]).sum(-1)
    return change.tanh().split((MOTORS, TOOLS), -1)


def scores(history, body, cfg, air=None):
    if isinstance(history, EnergyHistory):
        motion, tools = _project(history, _energy_context(body, cfg, air))
        return motion * history.gain[:, None], tools * history.gain[:, None]
    return _project(history, _body(body, cfg))


def _actions(chosen, exchanged):
    motor, tool = chosen.unbind(-1)
    verb = (tool + len(AIMS) - 1) // len(AIMS)
    # Inventory changes distinguish a real transfer from a repeated empty-handed command.
    transfer = (verb == 2) | (verb == 3)
    tool = torch.where(transfer & ~exchanged, 0, tool)
    rows = torch.arange(MOTORS + TOOLS, device=chosen.device)
    return (rows == motor[:, None]) | (rows == MOTORS + tool[:, None])


def _update(history, rule, current, following, outcome, chosen, exchanged, alive, survived):
    """Update the value forecast and replace the traces of the executed motion and aimed interaction."""
    rate, retention = sigmoid(rule[..., OUTCOMES:]).unbind(-1)
    rate = rate * alive
    future = DISCOUNT * survived[:, None] * following
    error = outcome + ((future - current)[:, :, None] * history.forecast).sum(1)
    forecast = history.forecast + (rate[:, None] * current)[:, :, None] * error[:, None]

    active = _actions(chosen, exchanged)
    faded = history.eligibility * (DISCOUNT * retention[..., None, None])
    # The immediate cue model already sees this step's meal. Apply surprise to earlier choices only.
    modulation = (error * rule[..., :OUTCOMES]).sum(-1)
    preference = history.preference + (rate * modulation)[:, None, None] * faded
    traces = torch.where(active[:, :, None], current[:, None], faded)
    traces = torch.where(survived[:, None, None], traces, 0.0)
    return History(forecast, traces, preference)


def extend(rule):
    """Keep the inherited short trace and evolve both the decay and influence of a slower one."""
    if rule.shape[-1] == LONG_WIDTH:
        return rule
    if rule.shape[-1] != ENERGY_WIDTH:
        raise ValueError("Long traces require energy credit")
    return torch.cat((rule, rule.new_tensor([5.5, -1.1])))


def _eligibility(previous, current, active, retain, rule):
    """Each choice replaces its own traces. Keep the total weight of the current choice unchanged."""
    fast = previous[..., : FEATURES + AIR] * (DISCOUNT * retain[..., None, None])
    fast = torch.where(active[:, :, None], current[:, None], fast)
    if rule.shape[-1] != LONG_WIDTH:
        return fast, fast
    decay, mix = sigmoid(rule[..., ENERGY_WIDTH:]).unbind(-1)
    slow = previous[..., FEATURES + AIR :] * decay[..., None, None]
    slow = torch.where(active[:, :, None], current[:, None], slow)
    return torch.cat((fast, slow), -1), torch.lerp(fast, slow, mix[..., None, None])


def _energy_update(history, rule, current, following, reward, chosen, exchanged, alive, survived):
    """Apply centered TD errors to the current choice and earlier decayed choices in the same life."""
    rate, retain, predict, center = sigmoid(rule[..., :4]).unbind(-1)
    # Bound sensitivity after mutation. Large meals still have their full value in energy and in the cue learner.
    scale, gain = rule[..., 4:ENERGY_WIDTH].clamp(-4, 4).exp().unbind(-1)
    difference = reward - history.baseline
    baseline = history.baseline + center * alive * scale * (difference / scale).tanh()
    future = DISCOUNT * survived[:, None] * following
    error = difference + ((future - current) * history.forecast).sum(-1)
    change = (error / scale).tanh()
    forecast = history.forecast + (predict * alive * scale * change)[:, None] * current

    active = _actions(chosen, exchanged)
    traces, influence = _eligibility(history.eligibility, current, active, retain, rule)
    preference = history.preference + (rate * alive * change)[:, None, None] * influence
    traces = torch.where(survived[:, None, None], traces, 0.0)
    return EnergyHistory(
        forecast,
        traces,
        preference,
        baseline,
        torch.where(alive, change, history.modulation),
        torch.where(alive, gain, history.gain),
    )


def learn(history, rule, choice, before, after, reward, cfg, wind_before=None, wind_after=None):
    """Associate experienced changes with the private action trace, including the final living step."""
    if isinstance(history, EnergyHistory):
        update = cuda_kernel(_energy_update) if reward.is_cuda else _energy_update
        return update(
            history,
            rule,
            _energy_context(before, cfg, wind_before),
            _energy_context(after, cfg, wind_after),
            reward.flatten(),
            choice[..., :2].reshape(-1, 2).long(),
            before.inv_has.ne(after.inv_has).any(-1).flatten(),
            before.alive.flatten(),
            after.alive.flatten(),
        )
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
