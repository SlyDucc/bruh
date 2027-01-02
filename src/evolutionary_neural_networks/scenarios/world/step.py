"""Connect brain decisions to Sim and compute per-agent feedback and per-world metrics (ADR 0012)."""

from typing import NamedTuple

import torch
from torch import Tensor

from evolutionary_neural_networks.brains.io import camera_bank
from evolutionary_neural_networks.sim_adapter import environment
from evolutionary_neural_networks.sim_adapter.agents import Bodies, BodyConfig
from evolutionary_neural_networks.sim_adapter.agents.camera import camera_features
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry

from .brain_io import brain_actions, motor_actions, observations
from .state import WorldConfig, WorldState


def learning_signal(
    alive: Tensor,
    energy: Tensor,
    health: Tensor,
    energy_before: Tensor,
    health_before: Tensor,
    expected_step_cost: Tensor,
    cfg: BodyConfig,
) -> Tensor:
    """Reward net energy and health changes after adding back expected action costs."""
    net = (energy - energy_before) + expected_step_cost
    delta_health = health - health_before
    return torch.where(alive, net + cfg.health_m_weight * delta_health, 0.0).float()


def record_action_cost(carry, expected_cost, cfg: BodyConfig, alive=None):
    """The TD predictor pays voluntary action costs. Keep the passive life cost in the baseline."""
    if not isinstance(carry, dict) or "td_cost" not in carry:
        return carry
    cost = (expected_cost - cfg.life_cost).clamp_min(0.0)
    if alive is not None:
        cost = torch.where(alive, cost, carry["td_cost"])
    return {**carry, "td_cost": cost}


def food_energy_gain(before: Bodies, after: Bodies, food_eaten: Tensor) -> Tensor:
    """Credit only positive energy changes on safe meals, after step costs and clipping."""
    gain = (after.energy - before.energy).clamp_min(0)
    return torch.where(before.alive & (food_eaten > 0), gain, 0.0)


def alive_means(bodies: Bodies) -> tuple[Tensor, Tensor, Tensor]:
    """Count the living and average their energy and health in each world, returning zero for empty worlds."""
    count = bodies.alive.sum(dim=-1, dtype=torch.int32)
    denom = count.clamp_min(1).float()
    energy = torch.where(bodies.alive, bodies.energy, 0.0).sum(dim=-1) / denom
    health = torch.where(bodies.alive, bodies.health, 0.0).sum(dim=-1) / denom
    return count, energy, health


class ActedStep(NamedTuple):
    """Values for continuing an action after the viewer has edited the grid."""

    resolved: tuple
    food_eaten: Tensor
    energy_before: Tensor
    health_before: Tensor
    physics_key: Tensor
    next_key: Tensor


def act_step(
    cells, bodies: Bodies, logits, chem: Chemistry, body_cfg, key, bite_samples=None, *, record_events=False
) -> ActedStep:
    """Run Sim through the action phase and leave physics for the caller."""
    actions = motor_actions(logits, bodies.alive, body_cfg, continuous=bodies.pose is not None)
    resolved, food_eaten, physics_key, next_key = environment.act(
        cells, bodies, actions, chem, body_cfg, key, record_events=record_events, bite_samples=bite_samples
    )
    return ActedStep(resolved, food_eaten, bodies.energy, bodies.health, physics_key, next_key)


def settle_step(bodies: Bodies, cells, chem: Chemistry, body_cfg, energy_before, health_before, expected_cost):
    """Apply Sim's body effects and compare the result with the state before the actions."""
    after = environment.settle(bodies, cells, chem, body_cfg)
    feedback = learning_signal(
        bodies.alive, after.energy, after.health, energy_before, health_before, expected_cost, body_cfg
    )
    return after, feedback


def observe_world(state, chem, config, filters=None, *, grid=False):
    """Read current sensor fields and the previous step's feedback without advancing the world."""
    camera = None
    if filters is not None:
        camera = camera_features(state.cells, state.bodies, chem, config.body, filters, grid=grid)
    return observations(environment.observe(state, chem, config.body), state.last_reward_delta, camera)


def resolve_step(
    state: WorldState,
    logits: Tensor,
    brain_carry,
    chem: Chemistry,
    config: WorldConfig,
    rate_tick=None,
    *,
    record_events=False,
    snapshot=True,
    record_bites=True,
    legacy_cells=False,
    heat=None,
) -> tuple[WorldState, Tensor, tuple]:
    """Run one step and return the state, food eaten and requested action data.

    The default snapshot holds cells, bodies and expected costs before physics. Set `snapshot=False` to
    avoid a second grid copy. When requested, action events always come last.
    """
    before = state.bodies
    actions = motor_actions(logits, before.alive, config.body, continuous=before.pose is not None)
    samples = None
    if record_bites and isinstance(brain_carry, dict) and "ret_input" in brain_carry:
        # Keep hypothetical actions independent when the same decision is replayed against different worlds.
        samples = brain_carry["ret_input"].clone(memory_format=torch.contiguous_format)
        brain_carry = {**brain_carry, "ret_input": samples}
    frame, food_eaten, expected_cost, resolved = environment.step_with_metrics(
        state,
        actions,
        chem,
        config,
        rate_tick,
        record_events=record_events,
        snapshot=snapshot,
        bite_samples=samples,
        legacy_cells=legacy_cells,
        heat=heat,
    )
    feedback = learning_signal(
        before.alive, frame.bodies.energy, frame.bodies.health, before.energy, before.health, expected_cost, config.body
    )
    brain_carry = record_action_cost(brain_carry, expected_cost, config.body, before.alive)
    after = state.replace(brain_carry=brain_carry, last_reward_delta=feedback, **frame._asdict())
    return after, food_eaten, resolved


def advance_world(
    state: WorldState,
    genomes,
    chem: Chemistry,
    brain,
    config: WorldConfig,
    rate_tick=None,
    *,
    record_events=False,
    can_act=None,
    snapshot=True,
    policy=brain_actions,
) -> tuple[WorldState, Tensor, Tensor, tuple]:
    """Resolve brain actions and return the next state, food eaten, logits and requested action data.

    A living agent masked by `can_act` still senses and updates its memory.
    """
    filters = camera_bank(genomes, state.brain_carry)
    obs = observe_world(state, chem, config, filters, grid=filters is not None and brain.config.camera_grid)
    logits, brain_carry = policy(brain, config.body, genomes, state.brain_carry, obs, state.bodies.alive, can_act)
    new_state, food_eaten, resolved = resolve_step(
        state, logits, brain_carry, chem, config, rate_tick, record_events=record_events, snapshot=snapshot
    )
    return new_state, food_eaten, logits, resolved


def step_world(
    state: WorldState,
    genomes,
    chem: Chemistry,
    brain,
    config: WorldConfig,
    rate_tick=None,
    *,
    record_events=False,
    policy=brain_actions,
) -> tuple[WorldState, dict]:
    """Run one agent step and return per-world and per-agent metrics."""
    after, food_eaten, _, resolved = advance_world(
        state, genomes, chem, brain, config, rate_tick, record_events=record_events, snapshot=False, policy=policy
    )
    count, energy, health = alive_means(after.bodies)
    metrics = {
        "alive_count": count,
        "energy_mean": energy,
        "health_mean": health,
        "reward_delta": after.last_reward_delta,
        "food_eaten": food_eaten,
        "food_energy_gain": food_energy_gain(state.bodies, after.bodies, food_eaten),
        "alive": after.bodies.alive,
    }
    if record_events:
        metrics["action_events"] = resolved[-1]
    return after, metrics
