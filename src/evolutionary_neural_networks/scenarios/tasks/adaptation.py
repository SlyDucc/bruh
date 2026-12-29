"""Change the energy in familiar foods while an ordinary ecosystem and its agents keep running."""

from functools import partial

import numpy as np
import torch

from evolutionary_neural_networks.scenarios.runner.chunked_rollout import CHUNK_STEPS
from evolutionary_neural_networks.scenarios.stage_common import PLANT_ENERGY
from evolutionary_neural_networks.scenarios.world import advance_world, food_energy_gain, run_steps
from evolutionary_neural_networks.scenarios.world.rollout import rollout_actions
from evolutionary_neural_networks.tensors import tree_map

FOODS = ("seed", "plant", "fruit")


def food_ids(chem):
    return [chem.names.index(name) for name in FOODS]


def schedule(chem, seed, steps, interval, *, plant_energy=None):
    """Alternate seed and fruit values while leaving the cost of eating a plant fixed."""
    periods = (steps + interval - 1) // interval
    # Vary the first choice so that counting steps alone cannot reveal the better food.
    first_swap = 1 - int(np.random.default_rng([seed, 721]).integers(2))
    seed_id, plant_id, fruit_id = food_ids(chem)
    energy = chem.energy.expand(periods, -1).clone()
    energy[:, plant_id] = PLANT_ENERGY if plant_energy is None else plant_energy
    energy[first_swap::2, [seed_id, fruit_id]] = chem.energy[[fruit_id, seed_id]]
    return energy


def active_chemistry(chem, plan, step, interval):
    """Read the current world-specific values, keeping the final values for extended viewer playback."""
    period = (step // interval).long().clamp_max(plan.shape[-2] - 1)
    index = period[..., None, None].expand(*period.shape, 1, plan.shape[-1])
    return chem.replace(energy=plan.gather(-2, index).squeeze(-2))


def energy_feedback(before, after):
    """Count all expenditure and the terminal transition, with zero feedback for already dead slots."""
    reward = torch.where(before.alive, after.bodies.energy - before.energy, 0.0)
    carry = after.brain_carry
    if isinstance(carry, dict) and "td_cost" in carry:
        # The TD predictor otherwise subtracts voluntary costs that the reserve has already paid.
        carry = {**carry, "td_cost": torch.zeros_like(carry["td_cost"])}
    return after.replace(last_reward_delta=reward, brain_carry=carry)


def transition(state, genomes, chem, brain, config, *, plan, interval, rate_tick=None, policy=rollout_actions):
    """Apply the current food values before Sim resolves bites, costs, reserve limits and health."""
    active = active_chemistry(chem, plan, state.step, interval)
    nxt, food, _, _ = advance_world(
        state, genomes, active, brain, config, rate_tick=rate_tick, snapshot=False, policy=policy
    )
    nxt = energy_feedback(state.bodies, nxt)
    return nxt, {
        "alive": nxt.bodies.alive,
        "energy": nxt.bodies.energy,
        "reward_delta": nxt.last_reward_delta,
        "food_eaten": food,
        "food_energy_gain": food_energy_gain(state.bodies, nxt.bodies, food),
    }


def rollout(state, genomes, plan, *, chem, brain, config, steps, interval):
    """Reduce each life to one row per agent without dropping agents that died before the first change."""
    step = partial(transition, plan=plan, interval=interval)
    history = []
    for start in range(0, steps, CHUNK_STEPS):
        length = min(steps - start, CHUNK_STEPS)
        state, metrics = run_steps(state, genomes, chem, brain, config, length, transition=step)
        history.append(metrics)
        if start + length < steps and not state.bodies.alive.any():
            break
    metrics = tree_map(lambda *xs: torch.cat(xs, dim=-2), *history) if len(history) > 1 else history[0]
    after = slice(interval, None)
    alive = metrics["alive"]
    reserve = torch.where(alive, metrics["energy"], 0.0)
    food = metrics["food_eaten"][..., after, :]
    best = chem.energy[[chem.names.index("seed"), chem.names.index("fruit")]].max()
    return (
        reserve[..., after, :].sum(-2) / (steps - interval) / config.body.max_energy,
        alive.sum(-2),
        alive[..., min(interval, alive.shape[-2]) - 1, :],
        metrics["food_energy_gain"][..., after, :].sum(-2),
        (food > 0).sum(-2),
        (food == best).sum(-2),
        metrics["reward_delta"].sum(-2),
    )
