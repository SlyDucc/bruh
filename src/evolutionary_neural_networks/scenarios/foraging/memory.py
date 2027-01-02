"""Learn the immediate energy effect of an interaction from each agent's own sensory and motor history."""

from typing import NamedTuple

import torch
from torch import Tensor

from evolutionary_neural_networks.scenarios.foraging import reach
from evolutionary_neural_networks.scenarios.foraging.actions import KINDS, POSES
from evolutionary_neural_networks.scenarios.world.rollout import kernel_for

SLOTS = 24
VERBS = KINDS - 1
CUE = 5
EAT = 1


class Memory(NamedTuple):
    cues: Tensor
    last: Tensor
    outcomes: Tensor
    motion: Tensor
    visits: Tensor
    activity: Tensor


class Forecast(NamedTuple):
    route: Tensor
    effect: Tensor
    poses: Tensor
    potential: Tensor | None = None


class Decision(NamedTuple):
    route: Tensor
    cues: Tensor
    prediction: Tensor
    patch: Tensor | None = None


def start(energy, *, context=False):
    """Keep a separate table for each body, including both agents in the same world."""
    n = energy.numel()
    return Memory(
        energy.new_zeros(n, SLOTS, CUE),
        energy.new_zeros(n, SLOTS),
        energy.new_zeros(n, SLOTS, VERBS, 3),
        energy.new_zeros(n, 9, 2),
        energy.new_zeros(n, reach.ROUTES, POSES),
        energy.new_zeros(n, 5 if context else 3),
    )


def _cue(sample):
    # Moisture scales all three color channels together. Keep hue, physical state and density.
    rgb = sample[..., :3]
    return torch.cat((rgb / rgb.amax(-1, keepdim=True).clamp_min(1e-6), sample[..., 3:CUE]), -1)


def _nearest(cues, saved):
    # Keep each short infinity-norm comparison local to its slot instead of launching a block per pair.
    return (cues[:, :, None] - saved[:, None]).abs().amax(-1).min(-1)


def _lookup(memory, cues):
    if cues.is_cuda:
        distance, slot = kernel_for(cues, _nearest)(cues, memory.cues)
    else:
        distance, slot = torch.cdist(cues, memory.cues, p=float("inf")).min(-1)
    known = (distance < 0.04) & (memory.last.gather(1, slot) > 0)
    return slot, known


def _read(memory, cells, energy, capacity, inventory, valuation=None):
    sensed = cells[..., :CUE]
    if inventory is not None:
        sensed = torch.cat((sensed, inventory.reshape(-1, 1, CUE)), 1)
    slot, known = _lookup(memory, _cue(sensed))
    raw = memory.outcomes.gather(1, slot[..., None, None].expand(-1, -1, VERBS, 3))
    contact, hit, miss = raw.unbind(-1)
    # A gain beyond the remaining reserve cannot improve the current energy change.
    room = (capacity - energy).view(-1, 1, 1)
    value = torch.lerp(miss, torch.minimum(hit, room), contact)
    capped = torch.where(known[..., None], value, 0.0)
    if inventory is None:
        return capped, None
    # Saturation limits the immediate payoff. It does not erase the earlier evidence about this cue.
    effects = torch.lerp(miss, hit, contact)
    if valuation is not None:
        capped = torch.where(known[..., None], valuation.apply(value, effects), 0.0)
    strongest = effects.gather(-1, effects.abs().argmax(-1, keepdim=True)).squeeze(-1)
    return capped[:, :-1], torch.where(known, (strongest / 10).tanh(), 0.0)


def predict(memory, cells, indices, routes, energy, capacity, *, inventory=None, valuation=None):
    """Average over possible end positions before sampling either movement or interaction."""
    key, probs = reach.predict(memory.visits, cells, routes)
    forecast = kernel_for(cells, _forecast)
    return forecast(memory, cells, indices, key, probs, energy, capacity, inventory, valuation)


def _forecast(memory, cells, indices, key, probs, energy, capacity, inventory, valuation):
    values, potential = _read(memory, cells, energy, capacity, inventory, valuation)
    gather = indices.flatten(1)[..., None].expand(-1, -1, VERBS)
    effect = values.gather(1, gather).view(*indices.shape, VERBS)
    expected = (effect * probs[:, :, None, :, None]).sum(-2)
    aimed = expected.transpose(-1, -2).flatten(-2)
    return Forecast(key, torch.cat((torch.zeros_like(aimed[..., :1]), aimed), -1), probs, potential)


def selected(forecast, local, choice):
    """Retain the prediction made before the action, including on exploratory steps."""
    key, effect = forecast.route, forecast.effect
    move, tool, _ = choice.unbind(-1)
    selected = move * effect.shape[-1] + tool
    return Decision(
        key.gather(1, move[:, None]).flatten(),
        local.view(len(move), POSES, -1)[..., :CUE],
        effect.flatten(1).gather(1, selected[:, None]).flatten(),
    )


def _baseline(stats, cmd, moved, cost, learn, rate):
    """Back off to the agent's other motion-only outcomes until a comparable one occurs."""
    turn, voice = cmd[:, 0] != 0, cmd[:, 6] != 0
    group = 1 + 4 * moved.long() + 2 * turn.long() + voice.long()
    index = torch.arange(stats.shape[1], device=stats.device)
    matched = index == group[:, None]
    update = learn[:, None] & (matched | (index == 0))
    value, count = stats.unbind(-1)
    previous = (value * matched).sum(-1)
    baseline = torch.where((count * matched).sum(-1) > 0, previous, value[:, 0])
    learning = rate[:, None] if isinstance(rate, Tensor) and rate.ndim else rate
    estimate = torch.where(count > 0, torch.lerp(value, cost[:, None], learning), cost[:, None])
    return baseline, torch.stack((torch.where(update, estimate, value), count + update), -1)


def _outcome(old, contact, sample, energy, capacity, rate):
    chance, hit, miss = old.unbind(-1)
    previous = torch.where(contact, hit, miss)
    error = sample - previous
    # At either reserve limit the observation bounds the effect on a body with room to gain or lose.
    error = torch.where(energy >= capacity, error.clamp_min(0), error)
    error = torch.where(energy <= 0, error.clamp_max(0), error)
    estimate = previous + rate * error
    chance = torch.lerp(chance, contact.float(), rate)
    return torch.stack((chance, torch.where(contact, estimate, hit), torch.where(contact, miss, estimate)), -1)


def _write(memory, cue, verb, contact, sample, energy, capacity, rate):
    """Update one association. A new cue reuses the least recently updated slot."""
    slot, known = _lookup(memory, cue[:, None, :])
    slot = torch.where(known, slot, memory.last.argmin(1, keepdim=True))
    at = torch.arange(SLOTS, device=cue.device) == slot
    active = (verb > 0) & (cue.abs().sum(-1) > 0)
    at = at & active[:, None]
    cues = torch.where(at[..., None], cue[:, None, :], memory.cues)
    last = torch.where(at, memory.last.amax(1, keepdim=True) + 1, memory.last)
    old = memory.outcomes.gather(1, slot[..., None, None].expand(-1, 1, VERBS, 3)).squeeze(1)
    old = torch.where(known[..., None], old, 0.0)
    action = torch.arange(1, KINDS, device=cue.device) == verb[:, None]
    prior = (old * action[..., None]).sum(1)
    value = _outcome(prior, contact, sample, energy, capacity, rate)
    updated = torch.where(action[..., None], value[:, None], old)
    outcomes = torch.where(at[..., None, None], updated[:, None], memory.outcomes)
    return cues, last, outcomes


def _activity(previous, displacement, delta, live):
    x, y, z = displacement.reshape(-1, 3).unbind(-1)
    observed = torch.stack(((x != 0) | (z != 0), y != 0, delta / 40), -1)
    recent = torch.lerp(previous[:, :3], observed, 0.125)
    if previous.shape[1] > 3:
        gain = (delta > 0).float()
        short = torch.lerp(previous[:, 3], gain, 0.125)
        long = torch.lerp(previous[:, 4], gain, 1 / 64)
        recent = torch.cat((recent, torch.stack((short, long), -1)), -1)
    return torch.where(live[:, None], recent, previous)


def learn(memory, decision, command, displacement, bite, reward, energy, capacity, alive, rate, *, observed=None):
    """Associate the actual contact with its energy change relative to a similar move without interaction."""
    reached = reach.pose(displacement.reshape(-1, 3))
    cmd = command.flatten(0, -2)
    live, delta, reserve = alive.flatten(), reward.flatten(), energy.flatten()
    verb = torch.where(live, cmd[:, 7:].argmax(-1), 0)
    baseline, motion = _baseline(memory.motion, cmd, reached > 0, delta, live & (verb == 0), rate)
    visits = reach.record(memory.visits, decision.route, reached, live)
    seen = observed
    if seen is None:
        seen = decision.cues.gather(1, reached[:, None, None].expand(-1, 1, CUE)).squeeze(1)
    sensed = bite.flatten(0, -2)
    consumed = (verb == EAT) & (sensed[:, 0] >= 0)
    cue = _cue(torch.where(consumed[:, None], sensed[:, :CUE], seen))
    contact = (verb != EAT) | consumed
    saved = _write(memory, cue, verb, contact, delta - baseline, reserve, capacity, rate)
    return Memory(*saved, motion, visits, _activity(memory.activity, displacement, delta, live))
