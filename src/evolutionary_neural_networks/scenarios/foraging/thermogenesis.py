"""Choose voluntary heat production from an agent's own senses and recurrent state."""

from dataclasses import replace

import torch

from evolutionary_neural_networks.scenarios.foraging import wind
from evolutionary_neural_networks.scenarios.world.rollout import cuda_kernel

FIELDS = ("effort", "active_cost")
BODY = ("bias", "energy", "health", "temperature", "grounded", "inventory", "reward")


def width(nodes):
    return len(BODY) + len(wind.CHANNELS) + nodes


def senses(energy, health, temperature, grounded, inventory, reward, air, cfg):
    body = torch.stack(
        (
            torch.ones_like(energy),
            energy / cfg.max_energy,
            health / cfg.max_health,
            (temperature - cfg.initial_temp) / 20,
            grounded.float(),
            inventory.float().mean(-1),
            reward.tanh(),
        ),
        -1,
    )
    return torch.cat((body, air / wind.REFERENCE_SPEED), -1)


def _drive(weights, energy, health, temperature, grounded, inventory, reward, air, activity, cfg):
    # Scale the neural vector as a group so that growth does not amplify the command at fixed input strength.
    unit = activity / activity.square().sum(-1, keepdim=True).clamp_min(1).sqrt()
    inputs = senses(energy, health, temperature, grounded, inventory, reward, air, cfg)
    features = torch.cat((inputs, unit), -1)
    rows = weights if weights.ndim == 1 else weights.reshape_as(features)
    return (features * rows).sum(-1).clamp(0, 1)


def effort(state, weights, body_cfg):
    """Issue a fraction of heating capacity before the next physical exchange, even when the body is already warm."""
    body = state.bodies
    carry = state.brain_carry
    air = carry.get("wind")
    if air is None:
        air = body.energy.new_zeros((*body.energy.shape, len(wind.CHANNELS)))
    drive = cuda_kernel(_drive) if body.energy.is_cuda else _drive
    requested = drive(
        weights,
        body.energy,
        body.health,
        body.body_temp,
        body.grounded,
        body.inv_has,
        state.last_reward_delta,
        air,
        carry["state"],
        body_cfg,
    )
    return torch.where(body.alive, requested, 0.0)


def command(heat, state, weights, body_cfg):
    if heat is None or not heat.max_active:
        return heat
    request = torch.zeros_like(state.bodies.energy) if weights is None else effort(state, weights, body_cfg)
    return replace(heat, effort=request, active_cost=torch.empty_like(request))
