"""Configure material worlds and create their bodies, memories and feedback (ADR 0012)."""

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.sim_adapter import environment
from evolutionary_neural_networks.sim_adapter.agents import Bodies, BodyConfig, is_passable
from evolutionary_neural_networks.sim_adapter.cells import Cells, Config
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry
from evolutionary_neural_networks.sim_adapter.flow import enable_flow
from evolutionary_neural_networks.tensors import TensorRecord, tensor_record, tree_map


@dataclass(frozen=True)
class WorldConfig:
    """Grid, body constants and schedule shared by a batch of worlds."""

    grid: Config
    body: BodyConfig = field(default_factory=BodyConfig)
    max_agents: int = 4
    physics_ticks: int = 4
    use_pass_rates: bool = True
    persist_world: bool = False
    fluid_flow: bool = False
    season_ticks: int = 0


@tensor_record
class WorldState(TensorRecord):
    """Each world has a key and two clocks. Each agent has its own brain carry and feedback."""

    cells: Cells
    bodies: Bodies
    brain_carry: Any
    last_reward_delta: Tensor
    tick: Tensor
    step: Tensor
    key: Tensor


def _reset(config, chem, brain, key, spawn_pos, cells, tick):
    if cells is not None and config.fluid_flow and tick is None:
        cells = enable_flow(cells, chem)
    frame = environment.reset(config, chem, key, spawn_pos, cells, tick)
    if spawn_pos is None and not frame.bodies.alive.all():
        floor = frame.cells.material[..., 1:-1, 1, 1:-1]
        available = is_passable(floor, chem).sum(dim=(-2, -1)).min()
        raise AssertionError(f"floor row holds {available} passable cells, need {config.max_agents}")

    carry_keys = rng.split(rng.split(key)[..., 0, :], config.max_agents)
    initialize = torch.vmap(brain.initialize_carry, in_dims=(0, None))
    flat_carry = initialize(carry_keys.reshape(-1, 2), None)
    carry = tree_map(lambda x: x.contiguous().unflatten(0, frame.bodies.alive.shape), flat_carry)
    feedback = torch.zeros_like(frame.bodies.energy)
    return WorldState(brain_carry=carry, last_reward_delta=feedback, **frame._asdict())


def init_world(
    config: WorldConfig, chem: Chemistry, brain, key: Tensor, spawn_pos=None, cells: Cells | None = None
) -> WorldState:
    """Start one world per key, with explicit spawns or bodies on the passable floor cells."""
    return _reset(config, chem, brain, key, spawn_pos, cells, None)


def reset_bodies(
    state: WorldState,
    config: WorldConfig,
    chem: Chemistry,
    brain,
    key: Tensor,
    spawn_pos=None,
) -> WorldState:
    """Keep the cells and tick while resetting the bodies, feedback and brain carries."""
    return _reset(config, chem, brain, key, spawn_pos, state.cells, state.tick)
