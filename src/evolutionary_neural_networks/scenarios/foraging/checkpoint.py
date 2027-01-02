"""Keep a growing genome and its fitted joint action values together for transfer and playback."""

import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from evolutionary_neural_networks.brains.genome_io import load_genome, save_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.growing.config import add_camera_grid
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.scenarios.foraging import (
    conditional,
    context,
    credit,
    exploration,
    hand,
    handling,
    mobility,
    places,
    plastic_readout,
    refinement,
    steering,
    thermogenesis,
    wind,
)
from evolutionary_neural_networks.scenarios.foraging.policy import Policy
from evolutionary_neural_networks.scenarios.foraging.rollout import Agent
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice
from evolutionary_neural_networks.scenarios.stage_common import random_population
from evolutionary_neural_networks.scenarios.world.brain_io import check_brain_config
from evolutionary_neural_networks.sim_adapter.agents import BodyConfig
from evolutionary_neural_networks.tensors import tree_map


def fingerprints(path: Path) -> dict[str, str]:
    """Identify the saved brain and action values when the same checkpoint moves between runs."""
    hashes = {}
    for name in ("body.npz", "values.npz"):
        with (path / name).open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def _matrix(saved, name, width, weights):
    values = saved[name]
    if values.shape != (width,) or values.dtype.kind not in "biuf":
        raise ValueError(f"Invalid {name} weights")
    if not np.isfinite(values).all() or float(np.abs(values).max()) > torch.finfo(weights.dtype).max:
        raise ValueError(f"Invalid {name} weights")
    return torch.as_tensor(values, dtype=weights.dtype, device=weights.device)


def _flag(saved, name):
    if name not in saved:
        return False
    setting = saved[name]
    if setting.shape != () or setting.dtype != np.bool_:
        raise ValueError(f"Invalid {name.replace('_', ' ')} setting")
    return bool(setting.item())


def _contact(saved, weights, motor, lifetime_rate):
    remember = _flag(saved, "reach_memory")
    if remember and lifetime_rate is None:
        raise ValueError("Reach memory requires lifetime learning")
    angles = _optional(saved, "hand_alignment", hand.WIDTH, weights)
    if (remember or angles is not None) and motor is None:
        raise ValueError("Hand alignment and reach memory require continuous steering")
    if angles is not None and ((angles < 0) | (angles > 1)).any():
        raise ValueError("Invalid hand_alignment fraction")
    return remember, angles


def _readouts(saved, weights, lifetime_rate):
    voice = feedback = responses = None
    if "voice" in saved:
        voice = Voice(_matrix(saved, "voice", WIDTH, weights))
    if "feedback" in saved:
        if lifetime_rate is None:
            raise ValueError("Invalid feedback weights without lifetime learning")
        feedback = _matrix(saved, "feedback", refinement.WIDTH, weights)
    if "responses" in saved:
        if voice is None or feedback is None:
            raise ValueError("Contextual responses require voice and feedback weights")
        width = saved["responses"].size
        if width not in context.WIDTHS:
            raise ValueError("Invalid responses weights")
        responses = _matrix(saved, "responses", width, weights)
    rates = None
    if "exploration" in saved:
        if voice is None or feedback is None:
            raise ValueError("Adaptive exploration requires voice and feedback weights")
        rates = _matrix(saved, "exploration", exploration.WIDTH, weights)
    return voice, feedback, responses, rates


def _camera_prior(saved, weights, responses):
    if "camera_prior" not in saved:
        return None
    if responses is None or len(responses) not in context.CAMERA:
        raise ValueError("A training color requires camera responses")
    prior = _matrix(saved, "camera_prior", 4, weights)
    if (prior[:3] < 0).any() or prior[:3].max() != 1 or prior[3].abs() > 10:
        raise ValueError("Invalid camera prior")
    return prior


def _optional(saved, name, width, weights):
    if name not in saved:
        return None
    if isinstance(width, tuple):
        if saved[name].size not in width:
            raise ValueError(f"Invalid {name} weights")
        width = saved[name].size
    return _matrix(saved, name, width, weights)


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
    inventory_mask = reach_memory = False
    hand_alignment = None
    heat_weights = mobility_weights = handling_weights = conditional_weights = None
    lifetime_rate = None
    voice = feedback = responses = rates = prior = place_weights = rule = credit_rule = motor = wind_weights = None
    if source is not None and source.is_dir():
        with np.load(source / "values.npz", allow_pickle=False) as z:
            inventory_mask = _flag(z, "inventory_mask")
            values = z["weights"]
            if values.shape != tuple(weights.shape) or not np.array_equal(z["active"], policy.active.cpu().numpy()):
                raise ValueError("Action values do not match the growing brain")
            if not np.isfinite(values).all():
                raise ValueError("Non-finite action values")
            if "lifetime_rate" in z:
                lifetime_rate = float(z["lifetime_rate"].item())
                if not 0 < lifetime_rate <= 1:
                    raise ValueError("Invalid lifetime learning rate")
            voice, feedback, responses, rates = _readouts(z, weights, lifetime_rate)
            prior = _camera_prior(z, weights, responses)
            if "local_rule" in z:
                if responses is None or responses.numel() < context.LOCAL_WIDTH:
                    raise ValueError("Local learning requires the spatial action readout")
                rule = _matrix(z, "local_rule", plastic_readout.width(brain), weights)
            place_weights = _optional(z, "place_weights", places.WIDTH, weights)
            motor = _optional(z, "steering", steering.WIDTH, weights)
            credit_rule = _optional(z, "credit_rule", credit.WIDTHS, weights)
            wind_weights = _optional(z, "wind_weights", wind.width(brain.config.projection_width), weights)
            handling_weights = _optional(z, "handling_weights", handling.widths(brain.config.projection_width), weights)
            heat_weights = _optional(z, "heat_weights", thermogenesis.width(brain.m), weights)
            mobility_weights = _optional(z, "mobility_weights", mobility.WIDTHS, weights)
            conditional_weights = _optional(z, "conditional_weights", conditional.WIDTH, weights)
            if mobility_weights is not None and motor is None:
                raise ValueError("Mobility gain requires continuous steering")
            reach_memory, hand_alignment = _contact(z, weights, motor, lifetime_rate)
            weights.copy_(torch.from_numpy(values))
    return Agent(
        brain,
        genome,
        policy,
        weights,
        lifetime_rate,
        voice,
        feedback,
        responses,
        rates,
        prior,
        place_weights,
        rule,
        credit_rule,
        motor,
        wind_weights,
        inventory_mask=inventory_mask,
        heat_weights=heat_weights,
        mobility_weights=mobility_weights,
        handling_weights=handling_weights,
        conditional_weights=conditional_weights,
        reach_memory=reach_memory,
        hand_alignment=hand_alignment,
    )


def with_camera_grid(agent: Agent, enabled: bool) -> Agent:
    """Widen a training founder without changing the layout used to replay its source checkpoint."""
    config = agent.brain.config
    if config.camera_grid == enabled:
        return agent
    if not enabled:
        raise ValueError("--no-camera-grid cannot remove the grid from a saved brain")
    brain = GrowingBrain(replace(config, camera_grid=True))
    return replace(agent, brain=brain, genome=add_camera_grid(agent.genome))


def _settings(agent):
    values = {}
    for name in ("inventory_mask", "reach_memory"):
        if getattr(agent, name):
            values[name] = np.array(True)
    if agent.lifetime_rate is not None:
        values["lifetime_rate"] = np.array(agent.lifetime_rate)
    return values


def save(path: Path, agent: Agent, batch: int):
    path.mkdir(parents=True, exist_ok=False)
    save_genome(path / "body.npz", agent.genome, agent.brain.config, {"batch": batch})
    values = dict(weights=agent.weights.cpu().numpy(), active=agent.policy.active.cpu().numpy(), **_settings(agent))
    if agent.voice is not None:
        values["voice"] = agent.voice.weights.cpu().numpy()
    if agent.feedback is not None:
        values["feedback"] = agent.feedback.cpu().numpy()
    if agent.responses is not None:
        values["responses"] = agent.responses.cpu().numpy()
    if agent.exploration is not None:
        values["exploration"] = agent.exploration.cpu().numpy()
    if agent.camera_prior is not None:
        values["camera_prior"] = agent.camera_prior.cpu().numpy()
    if agent.place_weights is not None:
        values["place_weights"] = agent.place_weights.cpu().numpy()
    if agent.local_rule is not None:
        values["local_rule"] = agent.local_rule.cpu().numpy()
    for name in (
        "steering",
        "heat_weights",
        "mobility_weights",
        "wind_weights",
        "handling_weights",
        "conditional_weights",
        "hand_alignment",
    ):
        matrix = getattr(agent, name)
        if matrix is not None:
            values[name] = matrix.cpu().numpy()
    if agent.credit_rule is not None:
        values["credit_rule"] = agent.credit_rule.cpu().numpy()
    np.savez(path / "values.npz", **values)
