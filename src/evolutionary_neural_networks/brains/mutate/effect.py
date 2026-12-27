"""Shrink the mutation noise of a child until its actions stay close to those of its parent."""

from __future__ import annotations

from dataclasses import replace
from operator import itemgetter

import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import BrainConfig
from evolutionary_neural_networks.tensors import tree_map

HALVINGS = 6  # the smallest scale tried is 1/64


def effect_scale(config: BrainConfig, probe, target: float):
    """Return `(params, noise) -> scale`: the largest of 1, 1/2, ... 1/64 whose effect is at most `target`.

    The effect is the root mean square change of the action logits over the `probe` observations, with learning on.
    `probe` is a `BrainObs` whose leaves start with `(sequences, steps)`. The rescaling follows safe mutation through
    rescaling (Lehman and others, 2018, https://arxiv.org/abs/1712.06563). It needs forward passes and no gradients.
    When even the smallest scale moves the logits more than `target`, the child gets the smallest scale.
    """

    def brain_of(params):
        # Auto growth widens the genome during a run, so the width comes from the genome.
        return GrowingBrain(replace(config, hidden_max=params["node_mask"].shape[-1] - config.n_outputs))

    return noise_scale(brain_of, probe, target)


def noise_scale(brain_of, probe, target: float):
    """Return the scale function of `effect_scale` for any brain, where `brain_of(params)` builds the brain."""
    if probe is None:
        raise ValueError("A mutation effect limit needs probe observations")
    scales = 0.5 ** torch.arange(HALVINGS + 1, dtype=torch.float32, device=probe.spatial.device)
    key = randomness.key(0, device=probe.spatial.device)

    def scale_of(params, noise):
        brain = brain_of(params)

        def logits(genome):
            genome = brain.prepare(genome)

            def life(obs):
                # One fixed key: parent and child draw the same exploration noise.
                carry = brain.initialize_carry(key, None)
                actions = []
                for i in range(obs.spatial.shape[0]):
                    now = tree_map(itemgetter(i), obs)
                    action, carry = brain.apply(genome, carry, now)
                    actions.append(action.logits)
                return torch.stack(actions)

            return torch.vmap(life)(probe)

        def child(scale):
            return {k: v + scale * noise[k] if k in noise else v for k, v in params.items()}

        parent = logits(params)
        # One scale at a time: a batch of all scales would hold seven copies of the brain state for each child.
        effects = torch.stack([(logits(child(s)) - parent).square().mean().sqrt() for s in scales])
        return torch.where(effects <= target, scales, scales[-1]).max()

    return scale_of
