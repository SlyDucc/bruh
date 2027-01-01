"""Represent the legal motion and interaction choices in the agent's local sensory frame."""

from dataclasses import dataclass

import torch
from torch import Tensor

from evolutionary_neural_networks import randomness

MOVES = tuple((t, f, s) for t in (0, 1, -1) for f, s in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)))
AIMS = ((0, 0), (0, 1), (0, -1)) + tuple((p, y) for p in (-1, 1) for y in (0, 1, -1, 0.29))
SIGNALS = (0, 1, -1)
KINDS = 6
DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))
NEAR = 18
POSES = 3


def _aim(turn, pitch, yaw):
    # Sim uses the vertical neighbor for small yaw and a diagonal for intermediate yaw.
    if pitch and abs(yaw) < 0.25:
        return 0, pitch, 0
    x, z = DIRECTIONS[(turn + (yaw > 0.33) - (yaw < -0.33)) % 4]
    return x, pitch, z


def _poses(grounded, jump, turn, forward, side):
    # Collision and contact with other agents are unknown when the brain picks an action.
    x, z = DIRECTIONS[turn % 4]
    dx, dz = forward * x - side * z, forward * z + side * x
    rest = (0, 0, 0)
    if not grounded:
        return rest, (0, -1, 0), rest
    if jump:
        return rest, (0, 1, 0), (dx, 1, dz)
    return rest, (dx, 0, dz), rest


def _targets(grounded, motion, aim):
    turn, forward, side, jump = motion
    i, j, k = _aim(turn, *aim)
    cells = []
    for x, y, z in _poses(grounded, jump, turn, forward, side):
        idx = _cell(x + i, y + j, z + k)
        cells.append(idx if idx not in cells else NEAR)
    return cells


def _cell(f, up, s):
    if f in (0, 1) and abs(up) <= 1 and abs(s) <= 1:
        return 9 * f + 3 * (up + 1) + s + 1
    return NEAR


def _route(grounded, motion):
    """Group moves that pass through the same sensed obstacles, independent of the intended interaction."""
    turn, forward, side, jump = motion
    poses = _poses(grounded, jump, turn, forward, side)
    if not grounded:
        return 0, _cell(*poses[1]), NEAR, NEAR
    if not jump:
        return (1, NEAR, NEAR, NEAR) if poses[0] == poses[1] else (2, _cell(*poses[1]), NEAR, NEAR)
    if poses[1] == poses[2]:
        return 3, _cell(*poses[1]), NEAR, NEAR
    x, _, z = poses[2]
    return 4, _cell(*poses[1]), _cell(x, 0, z), _cell(*poses[2])


@dataclass(frozen=True)
class Actions:
    motion: Tensor
    aim: Tensor
    signal: Tensor
    verb: Tensor
    targets: Tensor
    routes: Tensor

    @classmethod
    def create(cls, device):
        motions = [(*move, jump) for jump in (0, 1) for move in MOVES]
        targets = [[[_targets(g, m, a) for a in AIMS] for m in motions] for g in (False, True)]
        return cls(
            torch.tensor(motions, dtype=torch.float32, device=device),
            torch.tensor(AIMS, dtype=torch.float32, device=device),
            torch.tensor(SIGNALS, dtype=torch.float32, device=device),
            torch.eye(KINDS, device=device),
            torch.tensor(targets, device=device),
            torch.tensor([[_route(g, m) for m in motions] for g in (False, True)], device=device),
        )

    def commands(self, choice):
        motion, interaction, signal = choice.unbind(-1)
        verb = (interaction + len(AIMS) - 1) // len(AIMS)
        aim = self.aim[(interaction - 1).clamp_min(0) % len(AIMS)]
        return torch.cat((self.motion[motion], aim, self.signal[signal, None], self.verb[verb]), -1)


def _inventory_choices(interaction, fill, draw):
    """Only the actor can change its load. Movement and other actors can still change the target cell."""
    blocked = torch.where(fill <= 0, 3, torch.where(fill >= 1, 2, KINDS))
    columns = torch.arange(interaction.shape[-1], device=interaction.device)
    verbs = (columns + len(AIMS) - 1) // len(AIMS)
    allowed = interaction.masked_fill(verbs == blocked[:, None, None], -torch.inf)
    # Reuse the fraction of the same uniform draw to redistribute only the forbidden verb over the other verbs.
    original = draw * KINDS
    chosen = original.long()
    other = ((original - chosen) * (KINDS - 1)).long()
    return allowed, torch.where(chosen == blocked, other + (other >= blocked), chosen)


def _rerank(interaction, move, chosen, preferences):
    """Keep the selected verb's peak score and compare only its directions before exploration."""
    first = (chosen - 1).clamp_min(0) // len(AIMS) * len(AIMS)
    indices = first[:, None] + torch.arange(len(AIMS), device=move.device)
    scores = interaction[torch.arange(len(move), device=move.device), move]
    adjusted = scores.gather(1, indices + 1) + preferences.gather(1, indices)
    return torch.where(chosen > 0, first + 1 + adjusted.argmax(-1), chosen)


def select(
    values, interaction, signal, keys, epsilon, *, explore_signal=True, rates=None, inventory=None, response=None
):
    """Maximize the joint score, including reachable targets, before independently exploring each choice."""
    # Pass the same offset as a tensor so the compiled graph need not construct a ctypes integer.
    offset = keys.new_full(keys.shape[:-1], 8707)
    draws = randomness.uniform(randomness.fold_in(keys, offset), (7,)).unbind(-1)
    if response is not None:
        interaction = interaction + response[0][:, None]
    if inventory is None:
        kind = (draws[2] * KINDS).long()
    else:
        interaction, kind = _inventory_choices(interaction, inventory, draws[2])
    best, at_move = interaction.max(-1)
    scores = values + best
    move = scores.argmax(-1)
    motor = epsilon if rates is None else rates.probability(epsilon, 0, scores)
    move = torch.where(draws[0] < motor, (draws[1] * values.shape[-1]).long(), move)
    chosen = at_move.gather(-1, move.unsqueeze(-1)).squeeze(-1)
    if response is not None:
        chosen = _rerank(interaction, move, chosen, response[1])
    tool = epsilon
    if rates is not None:
        # An exploratory step can change which targets the agent can reach.
        index = move[:, None, None].expand(-1, 1, interaction.shape[-1])
        tool = rates.probability(epsilon, 1, interaction.gather(1, index).squeeze(1))
    aimed = 1 + (kind - 1) * len(AIMS) + (draws[3] * len(AIMS)).long()
    chosen = torch.where(draws[4] < tool, torch.where(kind > 0, aimed, 0), chosen)
    call = signal.argmax(-1)
    if explore_signal:
        call = torch.where(draws[5] < epsilon, (draws[6] * len(SIGNALS)).long(), call)
    return torch.stack((move, chosen, call), -1)
