"""Run a batch of worlds while keeping the time axis after the world axes (ADR 0012)."""

import os
import sysconfig
import warnings
from functools import cache
from importlib.util import find_spec
from pathlib import Path

import torch

from evolutionary_neural_networks.brains.io import BrainConfig
from evolutionary_neural_networks.tensors import tree_stack

from ..chemistry import Chemistry
from .brain_io import brain_actions
from .state import WorldConfig, WorldState
from .step import step_world


@cache
def _cuda_policy():
    """Fuse the repeated weight and eligibility updates while leaving Sim on the calling CUDA stream."""
    if os.getenv("TORCH_COMPILE_DISABLE") == "1" or os.getenv("TORCHDYNAMO_DISABLE") == "1":
        return brain_actions
    includes = [sysconfig.get_path("include"), *os.getenv("CPATH", "").split(os.pathsep)]
    if find_spec("triton") is None or not any(p and (Path(p) / "Python.h").is_file() for p in includes):
        warnings.warn("CUDA brain compilation needs Triton and Python headers. Using eager PyTorch.", stacklevel=2)
        return brain_actions
    options = {
        "emulate_precision_casts": True,
        "eager_numerics.division_rounding": True,
        "eager_numerics.disable_ftz": True,
    }
    return torch.compile(brain_actions, options=options)


def growing_rollout_backend(device: torch.device) -> str:
    """Name the numerical path requested for batched growing brains in the replay record."""
    return "inductor" if device.type == "cuda" and _cuda_policy() is not brain_actions else "eager"


def rollout_actions(brain, body, genomes, carry, obs, alive, can_act=None):
    """Use one policy for regular rollouts, paired worlds and the corresponding vision controls."""
    settings = getattr(brain, "config", None)
    growing = isinstance(settings, BrainConfig) and settings.architecture == "growing"
    policy = _cuda_policy() if alive.is_cuda and growing else brain_actions
    return policy(brain, body, genomes, carry, obs, alive, can_act)


def _empty_metrics(state: WorldState) -> dict:
    worlds = (*state.tick.shape, 0)
    agents = (*worlds, state.bodies.alive.shape[-1])
    energy = state.bodies.energy
    return {
        "alive_count": state.tick.new_empty(worlds),
        "energy_mean": energy.new_empty(worlds),
        "health_mean": energy.new_empty(worlds),
        "reward_delta": energy.new_empty(agents),
        "food_eaten": energy.new_empty(agents),
        "food_energy_gain": energy.new_empty(agents),
        "alive": state.bodies.alive.new_empty(agents),
    }


def run_steps(
    state: WorldState,
    genomes,
    chem: Chemistry,
    brain,
    config: WorldConfig,
    n_steps: int,
    rate_start_tick=None,
) -> tuple[WorldState, dict]:
    """Return the final state and metrics shaped `(..., steps)` or `(..., steps, agents)`.

    An explicit signed 32-bit clock controls pass rates independently of each world's physical tick.
    """
    if n_steps <= 0:
        return state, _empty_metrics(state)

    schedule = None
    if rate_start_tick is not None:
        schedule = torch.as_tensor(rate_start_tick, device=state.tick.device).int()
    history = []
    for _ in range(n_steps):
        state, metrics = step_world(state, genomes, chem, brain, config, rate_tick=schedule, policy=rollout_actions)
        history.append(metrics)
        if schedule is not None:
            schedule = schedule + config.physics_ticks
    return state, tree_stack(history, dim=state.tick.ndim)
