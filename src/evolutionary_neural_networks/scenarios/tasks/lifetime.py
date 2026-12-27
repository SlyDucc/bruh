"""Follow one living agent through changing food colors without resetting its world or brain."""

from dataclasses import replace

import numpy as np
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.scenarios.tasks.stage2 import select_rule, stage2_chems
from evolutionary_neural_networks.scenarios.world import WorldState, advance_world
from evolutionary_neural_networks.scenarios.world.rollout import rollout_actions
from evolutionary_neural_networks.sim_adapter.agents import is_passable
from evolutionary_neural_networks.tensors import tensor_record, updated


@tensor_record
class RestingState(WorldState):
    """A world state that also counts the steps each agent still has to rest, with shape `(..., agents)`."""

    rest: torch.Tensor


def schedule(seed, periods, steps):
    """Draw distinct colors and an independent safe cue for each variable-length interval."""
    draw = np.random.default_rng([seed, 723])
    minimum = max(2, steps // (2 * periods))
    lengths = minimum + draw.multinomial(steps - minimum * periods, np.full(periods, 1 / periods))
    starts = np.cumsum(lengths) - lengths
    rules = draw.integers(2, size=periods).astype(bool)
    first = draw.integers(32, 224, (periods, 3))
    second = (first + draw.integers(80, 176, (periods, 3))) % 256
    return starts.astype(np.int32), rules, np.stack([first, second], axis=1).astype(np.uint8)


def cue_ids(chem):
    return torch.tensor([chem.names.index("fruit"), chem.names.index("seed")], device=chem.color.device)


def chemistry(chem):
    """Match both cues' sensory and physical properties except for color."""
    fruit, seed = chem.names.index("fruit"), chem.names.index("seed")
    fields = ("state", "density", "mass", "hardness", "carryable", "odor", "transparency", "dig_steps", "dig_cost")
    fields += ("heat_capacity", "diffusivity", "burn_heat", "burn_ticks")
    shared = {k: updated(getattr(chem, k), seed, getattr(chem, k)[fruit]) for k in fields}
    ids = cue_ids(chem)
    return stage2_chems(
        chem.replace(**shared, max_age=updated(chem.max_age, ids, 0), emit_chance=updated(chem.emit_chance, ids, 0))
    )


def active_chemistry(pair, plan, step):
    """Select the current period separately for each world, including a single viewer world."""
    starts, rules, colors = plan
    index = (starts <= torch.as_tensor(step, device=starts.device)[..., None]).sum(-1, keepdim=True) - 1
    swapped = rules.gather(-1, index).squeeze(-1)
    active = select_rule(pair, swapped)
    rgb = colors.gather(-3, index[..., None, None].expand(*index.shape, 2, 3)).squeeze(-3)
    color = active.color.expand(*swapped.shape, -1, -1).clone()
    color[..., active.names.index("fruit"), :] = rgb[..., 0, :]
    color[..., active.names.index("seed"), :] = rgb[..., 1, :]
    return active.replace(color=color)


def meals_only(pair, cfg):
    """Return the chemistry pair and config of a world that agents can change only by eating.

    A carried cue or a hole in the floor could otherwise keep the answer for the agent.
    """
    fixed = replace(cfg.body, dig_strength=-1.0, push_strength=-1.0)
    return tuple(c.replace(carryable=torch.zeros_like(c.carryable)) for c in pair), replace(cfg, body=fixed)


def start_awake(state):
    """Return `state` as a `RestingState` in which no agent rests."""
    return RestingState(**vars(state), rest=torch.zeros_like(state.last_reward_delta, dtype=torch.int32))


def move_eaters(state, chem, ate):
    """Put each agent that ate on a random free floor cell with a random facing.

    The place and the facing of the meal could otherwise show which color it had.
    """
    row = state.cells.material[..., :, 3, :]
    pos = state.bodies.pos
    inside = torch.zeros_like(row, dtype=torch.bool)
    inside[..., 1:-1, 1:-1] = True
    free = (inside & is_passable(row, chem)).flatten(-2)
    free.scatter_(-1, (pos[..., 0] * row.size(-1) + pos[..., 2]).long(), False)
    place_key, facing_key = rng.split(rng.fold_in(state.key, 725)).unbind(-2)
    draw = rng.uniform(place_key, (free.size(-1),))
    score, cell = torch.where(free, draw, -1.0).topk(ate.size(-1))
    x, z = cell // row.size(-1), cell % row.size(-1)
    place = torch.stack((x, torch.full_like(x, 3), z), dim=-1).to(pos.dtype)
    facing = rng.randint(facing_key, ate.shape[-1:], 0, 4, state.bodies.facing.dtype)
    return state.bodies.replace(
        pos=torch.where((ate & (score >= 0))[..., None], place, pos),
        facing=torch.where(ate, facing, state.bodies.facing),
    )


def replenish(sites, state, chem):
    """Refill depleted food sites gradually without placing a solid in an agent."""
    row = state.cells.material[..., :, 3, :]
    pos = state.bodies.pos
    column = (pos[..., 0] * row.size(-1) + pos[..., 2]).long()
    occupied = torch.zeros_like(row, dtype=torch.int32)
    occupied.flatten(-2).scatter_reduce_(-1, column, (pos[..., 1] == 3).int(), "amax")
    draw = rng.uniform(rng.fold_in(state.key, 724), row.shape[-2:])
    refill = sites & (occupied == 0) & (row == chem.names.index("air")) & (draw < 1 / 32)
    cue = torch.where(draw < 1 / 64, chem.names.index("fruit"), chem.names.index("seed"))
    material = state.cells.material.clone()
    material[..., :, 3, :] = torch.where(refill, cue, row)
    return state.cells.replace(material=material)


def food_sites(cells, chem):
    row = cells.material[..., :, 3, :]
    return (row == chem.names.index("fruit")) | (row == chem.names.index("seed"))


def transition(sites, state, genomes, brain, cfg, pair, plan, rate_tick=None, meal_rest=0):
    """Give a distinct reward for every meal, and leave no other trace of it in the body.

    Health and energy stay constant. The agent senses both, so they would show for many steps whether the last
    meals were poison, and a fixed reflex could pick the safe color without any memory. This also prevents death.

    With `meal_rest`, `state` is a `RestingState` and an agent that eats moves to a random place. For the next
    `meal_rest` steps it senses, but it cannot act. The reward shows only in the first of these steps, so only the
    brain can carry the reward, and the color it belongs to, to the next choice.
    """
    chem = active_chemistry(pair, plan, state.step)
    nxt, food, _, resolved = advance_world(
        state,
        genomes,
        chem,
        brain,
        cfg,
        rate_tick=rate_tick,
        can_act=state.rest == 0 if meal_rest else None,
        policy=rollout_actions,
    )
    poisoned = resolved[1].health < state.bodies.health
    choice = torch.where(poisoned, -1, torch.where(food > 0, 1, 0))
    held = state.bodies
    bodies = nxt.bodies.replace(health=held.health, energy=held.energy, alive=held.alive)
    reward = torch.where(poisoned, resolved[1].health - state.bodies.health, food)
    nxt = nxt.replace(bodies=bodies, last_reward_delta=reward)
    if meal_rest:
        ate = choice != 0
        rest = torch.where(ate, meal_rest, (state.rest - 1).clamp_min(0))
        nxt = nxt.replace(bodies=move_eaters(nxt, chem, ate), rest=rest)
    return nxt.replace(cells=replenish(sites, nxt, chem)), choice


def make_world_run(chem, brain, cfg, steps, meal_rest=0):
    """Follow one or more worlds from tick 0, keeping each brain alive through every color change."""
    pair = chemistry(chem)
    if meal_rest:
        pair, cfg = meals_only(pair, cfg)

    def run(state, genomes, starts, rules, colors):
        sites = food_sites(state.cells, chem)
        if meal_rest:
            state = start_awake(state)
        plan = starts, rules, colors
        choices = []
        for offset in range(steps):
            tick = offset * cfg.physics_ticks
            state, choice = transition(sites, state, genomes, brain, cfg, pair, plan, tick, meal_rest)
            choices.append(choice)
        return state, torch.stack(choices, dim=-2)

    return run


def make_rollout(chem, brain, cfg, steps, meal_rest=0):
    """Return choices by world, step and agent, plus the final survival mask."""
    run = make_world_run(chem, brain, cfg, steps, meal_rest)

    def rollout(*inputs):
        final, choices = run(*inputs)
        return choices, final.bodies.alive

    return rollout
