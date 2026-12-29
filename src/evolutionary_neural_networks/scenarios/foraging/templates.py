"""Select two distinct camera colors from each body's learned energy effects."""

import torch
from torch import Tensor

from evolutionary_neural_networks.scenarios.foraging.memory import Memory


def _pick(colors, effects, last):
    # The last write breaks ties without biasing energy estimates toward a recent weak cue.
    magnitude = effects.abs()
    tied = magnitude == magnitude.amax(1, keepdim=True)
    slot = torch.where(tied, last, 0.0).argmax(1, keepdim=True)
    effect = effects.gather(1, slot)
    color = colors.gather(1, slot[..., None].expand(-1, -1, 3))
    return torch.where(effect[..., None] != 0, color, 0.0), effect


def retrieve(memory: Memory) -> tuple[Tensor, Tensor]:
    """Return normalized RGB queries and signed, uncapped energy estimates for each flattened body."""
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
    distinct = (colors - first).abs().amax(-1) >= 0.04
    second, secondary = _pick(colors, torch.where(distinct, effects, 0.0), memory.last)
    return torch.cat((first, second), 1), torch.cat((primary, secondary), 1)
