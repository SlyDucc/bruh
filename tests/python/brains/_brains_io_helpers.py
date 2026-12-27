"""Shared matter-brain configs and observations for the brain I/O tests."""

from __future__ import annotations

from operator import itemgetter

import numpy as np
import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.io import BrainObs, matter_brain_config
from evolutionary_neural_networks.tensors import tree_map


def _matter_cfg(**overrides):
    cfg = {"GROW_HIDDEN_MAX": 8, "GROW_INIT_CONNS": 6, "GROW_HORMONES": 0}
    cfg.update(overrides)
    return matter_brain_config(**cfg)


def _obs(key_int: int, reward_delta: float = 4.0, born: bool = False) -> BrainObs:
    """A seeded matter observation with independent reward and birth inputs.

    The draws are deterministic in `key_int`, so runs that must share senses across reward deltas see identical
    spatial, scalar, and aim inputs.
    """
    rng = np.random.default_rng(key_int)
    spatial = (0.5 * rng.standard_normal((54, 10))).astype(np.float32)
    scalar = np.concatenate([(0.5 * rng.standard_normal((15,))).astype(np.float32), np.ones((1,), np.float32)])
    aim = (0.5 * rng.standard_normal((10,))).astype(np.float32)
    return BrainObs(
        spatial=torch.as_tensor(spatial),
        scalar=torch.as_tensor(scalar),
        aim_features=torch.as_tensor(aim),
        reward_delta=torch.as_tensor(np.float32(reward_delta)),
        born=torch.as_tensor(np.bool_(born)),
    )


def _init_genome(brain, key_int: int, carry, obs):
    return brain.init(randomness.key(key_int), carry, obs)


def _run_steps(brain, genome, carry, obs, steps: int):
    for _ in range(steps):
        _, carry = brain.apply(genome, carry, obs)
    return carry


def _live(brain, genome, senses, key):
    """Apply one brain over a sequence of observations and collect its actions."""
    carry = brain.initialize_carry(key, None)
    logits = []
    for step in range(senses.spatial.shape[0]):
        action, carry = brain.apply(genome, carry, tree_map(itemgetter(step), senses))
        logits.append(action.logits)
    return carry, torch.stack(logits)
