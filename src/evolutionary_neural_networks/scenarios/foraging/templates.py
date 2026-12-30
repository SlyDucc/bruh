"""Select two distinct camera colors using personal outcomes and an optional training estimate."""

import torch
from torch import Tensor

from evolutionary_neural_networks.scenarios.foraging.memory import Memory

TOLERANCE = 0.04


def pool(samples):
    """Let every training body contribute at most one bounded, signed estimate to each candidate hue."""
    colors, effects = (torch.cat(part).cpu() for part in zip(*samples, strict=True))
    strength = (effects / 10).tanh()
    best = colors.new_zeros(4)
    for hue in colors.flatten(0, 1).unique(dim=0):
        matched = (colors - hue).abs().amax(-1) < TOLERANCE
        contribution = (matched * strength).sum(-1) / matched.sum(-1).clamp_min(1)
        score = 10 * contribution.mean()
        if score.abs() > best[3].abs():
            best = torch.cat((hue, score[None]))
    return best


def _pick(colors, effects, last):
    # The last write breaks ties without biasing energy estimates toward a recent weak cue.
    magnitude = effects.abs()
    tied = magnitude == magnitude.amax(1, keepdim=True)
    slot = torch.where(tied, last, 0.0).argmax(1, keepdim=True)
    effect = effects.gather(1, slot)
    color = colors.gather(1, slot[..., None].expand(-1, -1, 3))
    return torch.where(effect[..., None] != 0, color, 0.0), effect


def retrieve(memory: Memory, prior: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Return normalized RGB queries and signed estimates for each flattened body."""
    rgb = memory.cues[..., :3]
    brightness = rgb.amax(-1)
    colors = rgb / torch.where(brightness > 0, brightness, 1.0)[..., None]
    contact, hit, miss = memory.outcomes.unbind(-1)
    expected = torch.lerp(miss, hit, contact)
    verb = expected.abs().argmax(-1, keepdim=True)
    strongest = expected.gather(-1, verb).squeeze(-1)
    effects = torch.where((memory.last > 0) & (brightness > 0), strongest, 0.0)

    first, primary = _pick(colors, effects, memory.last)
    # Distant rays cannot distinguish memories that differ only in density or physical state.
    distinct = (colors - first).abs().amax(-1) >= TOLERANCE
    second, secondary = _pick(colors, torch.where(distinct, effects, 0.0), memory.last)
    if prior is not None:
        # A personal observation of this hue takes precedence even when its estimated effect is zero.
        same = (colors - prior[:3]).abs().amax(-1) < TOLERANCE
        known = (same & (memory.last > 0)).any(1, keepdim=True)
        use = ~known & (secondary.abs() < prior[3].abs())
        second = torch.where(use[..., None], prior[:3], second)
        secondary = torch.where(use, prior[3], secondary)
    return torch.cat((first, second), 1), torch.cat((primary, secondary), 1)
