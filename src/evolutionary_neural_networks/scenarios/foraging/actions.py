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
        f, up, s = x + i, y + j, z + k
        idx = 9 * f + 3 * (up + 1) + s + 1
        visible = f in (0, 1) and abs(up) <= 1 and abs(s) <= 1
        cells.append(idx if visible and idx not in cells else NEAR)
    return cells


@dataclass(frozen=True)
class Actions:
    motion: Tensor
    aim: Tensor
    signal: Tensor
    verb: Tensor
    targets: Tensor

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
        )

    def commands(self, choice):
        motion, interaction, signal = choice.unbind(-1)
        verb = (interaction + len(AIMS) - 1) // len(AIMS)
        aim = self.aim[(interaction - 1).clamp_min(0) % len(AIMS)]
        return torch.cat((self.motion[motion], aim, self.signal[signal, None], self.verb[verb]), -1)


def select(values, interaction, signal, keys, epsilon):
    """Maximize the joint score, including reachable targets, before independently exploring each choice."""
    draws = randomness.uniform(randomness.fold_in(keys, 8707), (7,)).unbind(-1)
    best, at_move = interaction.max(-1)
    move = (values + best).argmax(-1)
    move = torch.where(draws[0] < epsilon, (draws[1] * values.shape[-1]).long(), move)
    chosen = at_move.gather(-1, move.unsqueeze(-1)).squeeze(-1)
    kind = (draws[2] * KINDS).long()
    aimed = 1 + (kind - 1) * len(AIMS) + (draws[3] * len(AIMS)).long()
    chosen = torch.where(draws[4] < epsilon, torch.where(kind > 0, aimed, 0), chosen)
    signal = torch.where(draws[5] < epsilon, (draws[6] * len(SIGNALS)).long(), signal.argmax(-1))
    return torch.stack((move, chosen, signal), -1)
