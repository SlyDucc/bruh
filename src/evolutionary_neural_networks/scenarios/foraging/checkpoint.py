"""Keep a growing genome and its fitted joint action values together for transfer and playback."""

from pathlib import Path

import numpy as np
import torch

from evolutionary_neural_networks.brains.genome_io import load_genome, save_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.scenarios.foraging.policy import Policy
from evolutionary_neural_networks.scenarios.foraging.rollout import Agent
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice
from evolutionary_neural_networks.scenarios.stage_common import random_population
from evolutionary_neural_networks.scenarios.world.brain_io import check_brain_config
from evolutionary_neural_networks.sim_adapter.agents import BodyConfig
from evolutionary_neural_networks.tensors import tree_map


def initialize(seed, source: Path | None = None):
    """A checkpoint directory transfers the whole policy. A bare genome starts a new readout."""
    if source is None:
        config = matter_brain_config()
        brain = GrowingBrain(config)
        genome = tree_map(lambda x: x[0], random_population(brain, 1, seed))
    else:
        genome, config, _ = load_genome(source / "body.npz" if source.is_dir() else source)
        if config.architecture != "growing":
            raise ValueError("A growing genome is required")
        check_brain_config(config, BodyConfig())
        brain = GrowingBrain(config)
        device = torch.empty(0).device
        genome = tree_map(lambda x: x.to(device), genome)
    policy = Policy.create(config, genome)
    weights = genome["node_mask"].new_zeros(policy.layout.size, dtype=torch.float32)
    lifetime_rate = None
    voice = None
    if source is not None and source.is_dir():
        with np.load(source / "values.npz", allow_pickle=False) as z:
            values = z["weights"]
            if values.shape != tuple(weights.shape) or not np.array_equal(z["active"], policy.active.cpu().numpy()):
                raise ValueError("Action values do not match the growing brain")
            if not np.isfinite(values).all():
                raise ValueError("Non-finite action values")
            if "lifetime_rate" in z:
                lifetime_rate = float(z["lifetime_rate"].item())
                if not 0 < lifetime_rate <= 1:
                    raise ValueError("Invalid lifetime learning rate")
            if "voice" in z:
                calls = z["voice"]
                if calls.shape != (WIDTH,) or not np.isfinite(calls).all():
                    raise ValueError("Invalid voice weights")
                voice = Voice(torch.as_tensor(calls, dtype=weights.dtype, device=weights.device))
            weights.copy_(torch.from_numpy(values))
    return Agent(brain, genome, policy, weights, lifetime_rate, voice)


def save(path: Path, agent: Agent, batch: int):
    path.mkdir(parents=True, exist_ok=False)
    save_genome(path / "body.npz", agent.genome, agent.brain.config, {"batch": batch})
    values = dict(weights=agent.weights.cpu().numpy(), active=agent.policy.active.cpu().numpy())
    if agent.lifetime_rate is not None:
        values["lifetime_rate"] = np.array(agent.lifetime_rate)
    if agent.voice is not None:
        values["voice"] = agent.voice.weights.cpu().numpy()
    np.savez(path / "values.npz", **values)
