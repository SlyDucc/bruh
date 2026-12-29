"""Replay hearing from a separate pair at the matching step of each recipient life."""

from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import Tensor

from evolutionary_neural_networks.scenarios.environments import environment_for_seed, parse_mix
from evolutionary_neural_networks.scenarios.evaluation.foraging import HOLDOUT_SEED_BASE
from evolutionary_neural_networks.scenarios.foraging.benchmark import Ecosystem
from evolutionary_neural_networks.scenarios.foraging.voice import Voice
from evolutionary_neural_networks.scenarios.stage_common import world_sequence


def donor_pairs(count, *, offset=0):
    """Keep the donor stream separate even when the user increases the holdout count."""
    return world_sequence(HOLDOUT_SEED_BASE + 2**31, count, offset=offset)


def _check_pairs(recipients, donors, habitat):
    if len(recipients) != len(donors):
        raise ValueError("Each recipient world needs its own donor")
    seeds, keys = zip(*recipients, *donors, strict=True)
    unique = np.unique(torch.stack(keys).cpu().numpy(), axis=0)
    if len(unique) != len(keys) or len(set(seeds)) != len(seeds):
        raise ValueError("Donors and recipients need distinct world seeds and keys")
    mix = parse_mix(habitat)
    for (seed, _), (donor, _) in zip(recipients, donors, strict=True):
        if environment_for_seed(mix, seed) != environment_for_seed(mix, donor):
            raise ValueError(f"World {seed} and donor {donor} need the same habitat")


@dataclass(frozen=True, kw_only=True)
class RecordedVoice(Voice):
    """Keep the recipient's policy and private history while substituting the three ear inputs."""

    recording: Tensor

    @classmethod
    def from_live(cls, voice, heard, steps):
        # The donor batch can end before a recipient dies. The rest of that life has no donor calls.
        if heard.shape[1] < steps:
            heard = torch.nn.functional.pad(heard, (0, 0, 0, 0, 0, steps - heard.shape[1]))
        return cls(voice.weights, recording=heard)

    def hear(self, obs, step):
        # The native trace already includes the one-step delay (test_voice.py).
        indices = step.long()[:, None, None, None].expand(-1, 1, *self.recording.shape[-2:])
        return self.recording.gather(1, indices).squeeze(1)


@dataclass(frozen=True)
class Mismatched(Ecosystem):
    """Run ordinary live donors one batch at a time and score only the recipient worlds."""

    donors: list[tuple[int, Tensor]]

    def episodes(self, agent, pairs, epsilon, training, *, layouts=None):
        if training or agent.voice is None or agent.voice.mode != "live":
            raise ValueError("Mismatched hearing needs a live voice policy in evaluation")
        _check_pairs(pairs, self.donors, self.habitat)
        start = 0
        for seeds, data in super().episodes(agent, self.donors, epsilon, False):
            stop = start + len(seeds)
            voice = RecordedVoice.from_live(agent.voice, data["heard"], self.steps)
            del data
            yield from super().episodes(replace(agent, voice=voice), pairs[start:stop], epsilon, False, layouts=layouts)
            start = stop
