"""Run the joint readout inside the standard ecosystem step with optional food value changes."""

from dataclasses import dataclass
from functools import partial

import torch
from torch import Tensor

from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import N_ACTIONS, camera_bank
from evolutionary_neural_networks.scenarios.foraging.policy import Policy
from evolutionary_neural_networks.scenarios.runner.chunked_rollout import CHUNK_STEPS
from evolutionary_neural_networks.scenarios.stage_common import single_grouped
from evolutionary_neural_networks.scenarios.tasks import adaptation
from evolutionary_neural_networks.scenarios.world import resolve_step, run_steps
from evolutionary_neural_networks.scenarios.world.step import observe_world
from evolutionary_neural_networks.tensors import tree_map

FIELDS = (
    "x y z facing energy health alive aim_x aim_y aim_z material food after_energy after_health survived "
    "end_x end_y end_z plant_bite reward"
).split()


@dataclass(frozen=True)
class Agent:
    brain: GrowingBrain
    genome: dict
    policy: Policy
    weights: Tensor


def decide(state, params, chem, agent, cfg, policy, epsilon):
    """Let plastic activation and the executed command both affect the next decision."""
    alive = state.bodies.alive
    carry = state.brain_carry.copy()
    previous = carry.pop("association")
    obs = observe_world(state, chem, cfg, camera_bank(params, carry))
    _, updated = policy(agent.brain, cfg.body, params, carry, obs, alive)
    # Use the same sensory sample as the plastic retina, without a food ID or a schedule input.
    sample = carry["ret_input"][..., :3]
    memory = 0.98 * previous + sample * (obs.reward_delta[..., None] / 40)
    cmd, inputs = agent.policy.choose(obs, carry, updated, memory, agent.weights, epsilon)
    issued = torch.where(alive[..., None], cmd, 0.0)
    last = torch.where(alive[..., None], cmd, carry["state"][..., -N_ACTIONS:])
    updated["state"] = torch.cat((updated["state"][..., :-N_ACTIONS], last), -1)
    updated["association"] = torch.where(alive[..., None], memory, previous)
    return issued, inputs, updated


def transition(state, params, chem, brain, config, *, agent, plan, interval, epsilon, training, rate_tick, policy):
    if plan is not None:
        chem = adaptation.active_chemistry(chem, plan, state.step, interval)
    cmd, inputs, carry = decide(state, params, chem, agent, config, policy, epsilon)
    after, food, events = resolve_step(
        state, cmd, carry, chem, config, rate_tick, record_events=not training, snapshot=not training
    )
    b, a = state.bodies, after.bodies
    after = adaptation.energy_feedback(b, after)
    reward = after.last_reward_delta
    if training:
        labels = torch.stack((reward, b.alive, a.alive), -1)
        return after, {"samples": torch.cat((inputs, labels), -1)}
    # The positive food marker omits negative consumption. Inspect reserve before settlement and add back action cost.
    plant = (events[1].energy - b.energy + events[2] < -0.5) & b.alive
    frame = torch.stack(
        (
            *b.pos.unbind(-1),
            b.facing,
            b.energy,
            b.health,
            b.alive,
            *events[-1][2:6],
            food,
            a.energy,
            a.health,
            a.alive,
            *a.pos.unbind(-1),
            plant,
            reward,
        ),
        -1,
    )
    return after, {"frames": frame, "actions": cmd}


def play(state, seeds, agent, chem, cfg, *, steps, interval, epsilon, training):
    """Carry each agent's full history across rollout chunks and reset it at the next birth."""
    plan = None
    if interval:
        plan = torch.stack([adaptation.schedule(chem, seed, steps, interval) for seed in seeds])
    association = state.bodies.energy.new_zeros((*state.bodies.energy.shape, 3))
    state = state.replace(brain_carry={**state.brain_carry, "association": association})
    params = tree_map(torch.Tensor.contiguous, single_grouped(agent.genome, cfg.max_agents, len(seeds)))
    advance = partial(transition, agent=agent, plan=plan, interval=interval, epsilon=epsilon, training=training)
    parts = []
    for first in range(0, steps, CHUNK_STEPS):
        count = min(steps - first, CHUNK_STEPS)
        state, data = run_steps(state, params, chem, agent.brain, cfg, count, transition=advance)
        parts.append(data)
        if not state.bodies.alive.any():
            break
    return tree_map(lambda *xs: torch.cat(xs, 1), *parts) if len(parts) > 1 else parts[0]
