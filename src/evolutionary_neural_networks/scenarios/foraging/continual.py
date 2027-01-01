"""Train joint action weights online and carry changes from every parallel life into the next batch."""

from dataclasses import dataclass, replace
from typing import NamedTuple

import torch
from torch import Tensor

from evolutionary_neural_networks.brains.io import CAMERA_INPUTS
from evolutionary_neural_networks.scenarios.foraging import credit, fit
from evolutionary_neural_networks.scenarios.foraging.policy import AUX, LOCAL, MOTOR, VERBS, Layout
from evolutionary_neural_networks.scenarios.world.rollout import cuda_kernel
from evolutionary_neural_networks.sim_adapter.agents import SCALAR_INPUTS

SENSES = CAMERA_INPUTS + SCALAR_INPUTS
COMMON = Layout(0, SENSES + AUX)


class History(NamedTuple):
    delta: Tensor
    eligibility: Tensor
    count: Tensor


def begin(state, agent):
    """Allocate private updates after replication so each map, candidate and body has its own history."""
    if agent.credit_rule is None or agent.credit_rule.shape[-1] != credit.ENERGY_WIDTH:
        raise ValueError("Continual updates require energy credit")
    energy = state.bodies.energy
    delta = energy.new_zeros((energy.numel(), COMMON.size))
    count = energy.new_zeros(energy.numel(), dtype=torch.int32)
    history = History(delta, torch.zeros_like(delta), count)
    return state.replace(brain_carry={**state.brain_carry, "continual": history})


def expand(delta, layout):
    """Only share columns with common meanings across genomes. Hidden node indices can change during mutation."""
    n = len(delta)
    motor, tool = delta.split((MOTOR * COMMON.shared, VERBS * COMMON.tool), -1)

    def insert(x, rows):
        matrix = x.view(n, rows, -1)
        blank = matrix.new_zeros((n, rows, layout.shared - COMMON.shared))
        return torch.cat((matrix[..., :SENSES], blank, matrix[..., SENSES:]), -1).flatten(1)

    return torch.cat((delta.new_zeros((n, layout.projected)), insert(motor, MOTOR), insert(tool, VERBS)), -1)


def _learn(history, inputs, layout, rule, reward, alive, capacity):
    # Use the actual chosen motion, verb and target, including exploration. Normalization bounds the
    # score change on the current observation even when a nearby cell has many active features.
    raw = inputs.reshape(reward.numel(), -1)
    senses = raw[:, layout.projected : layout.projected + SENSES]
    tail = raw[:, -(AUX + LOCAL + 3) :]
    x = fit.design(torch.cat((senses, tail), -1), COMMON)
    scaled = x / x.square().sum(-1, keepdim=True).clamp_min(1)
    rate, retention = rule[..., :2].sigmoid().unbind(-1)
    # When a feature is active again, replace its trace. Accumulating it would give later repeats
    # of the same action more influence than earlier ones (test_repeated_costs_and_gains).
    faded = credit.DISCOUNT * retention[..., None] * history.eligibility
    trace = torch.where(x != 0, scaled, faded)
    live = alive.flatten()
    trace = torch.where(live[:, None], trace, history.eligibility)
    # A better-than-expected loss still costs energy. The forecast stays private to action credit.
    change = torch.where(live, rate * (reward.flatten() / capacity), 0.0)
    return History(history.delta + change[:, None] * trace, trace, history.count + live)


def learn(previous, current, inputs, agent, capacity):
    # Switching from a fixed to a variable batch can change the reduction order of the first update.
    # See test_independent_batches_keep_private_updates_and_finish_on_their_own_clock.
    update = cuda_kernel(_learn, dynamic=True) if inputs.is_cuda else _learn
    result = update(
        previous.brain_carry["continual"],
        inputs,
        agent.policy.layout,
        agent.credit_rule,
        current.last_reward_delta,
        previous.bodies.alive,
        capacity,
    )
    return current.replace(brain_carry={**current.brain_carry, "continual": result})


@dataclass
class Change:
    """The shared offset and, when requested, the matching update for each participating policy."""

    action: Tensor
    steering: Tensor | None
    steps: int
    bodies: int
    members: tuple["Change", ...] = ()

    def for_policy(self, index):
        return self.members[index] if self.members else self

    def agent(self, agent):
        action = expand(self.action[None], agent.policy.layout)[0]
        motor = agent.steering if self.steering is None else agent.steering + self.steering
        return replace(agent, weights=agent.weights + action, steering=motor)

    def family(self, family):
        if self.members and len(family.action) != len(self.members):
            raise ValueError("The learning batch and family need the same policies")
        changes = self.members or (self,)
        action = expand(torch.stack([c.action for c in changes]), family.policy.layout)
        motors = family.motors
        if self.steering is not None:
            steering = [c.steering for c in changes if c.steering is not None]
            if len(steering) != len(changes):
                raise ValueError("Inconsistent steering layouts")
            motors = motors + torch.stack(steering)
        return replace(family, action=family.action + action, motors=motors)

    def archive(self, archive, generation=None, source=None):
        """Use the shared contribution for absent elites and the correct slot for a rechecked donor."""
        for key, entry in archive.entries.items():
            update = self
            if generation == entry.generation:
                update = self.for_policy(entry.index)
            elif source and (entry.generation, entry.index) == (source["generation"], source["index"]):
                update = self.for_policy(1)
            archive.entries[key] = replace(entry, agent=update.agent(entry.agent))

    def report(self):
        return dict(
            steps=self.steps,
            bodies=self.bodies,
            action_norm=float(self.action.norm()),
            steering_norm=float(self.steering.norm()) if self.steering is not None else None,
        )


class Batch:
    """Combine independent updates once per parallel batch, without retaining or replaying trajectories."""

    def __init__(self, personal_share=0.0):
        if not 0 <= personal_share < 1:
            raise ValueError("Personal share must leave a positive contribution from all lives")
        self.personal_share = personal_share
        self.parts = []

    def add(self, end, *, policies=1):
        history = end.brain_carry["continual"]
        motor = end.brain_carry.get("motor")
        n = len(history.count)

        def totals(rows):
            if not self.personal_share or policies == 1:
                return rows.reshape(n, -1).sum(0, keepdim=True)
            # Family.broadcast orders bodies by world, policy, then partner. Keep both partners together.
            slots = end.bodies.energy.shape[-1]
            return rows.reshape(n // (policies * slots), policies, slots, -1).sum((0, 2))

        steering = None if motor is None else totals(motor.weights)
        self.parts.append((totals(history.delta), steering, history.count.sum(), n))

    def _mix(self, sums, bodies):
        # Each life has a positive weight. A policy's own trajectories carry more information about
        # how its particular inherited controller responds to the common sensory features.
        pooled = sums.sum(0) / bodies
        individual = sums / (bodies // len(sums))
        return pooled, torch.lerp(pooled, individual, self.personal_share)

    def finish(self):
        if not self.parts:
            raise ValueError("No lives to combine")
        action, steering, steps, bodies = zip(*self.parts, strict=True)
        n = sum(bodies)
        if any(s is None for s in steering) != all(s is None for s in steering):
            raise ValueError("Inconsistent steering layouts")
        if any(len(a) != len(action[0]) for a in action):
            raise ValueError("Inconsistent policy counts")
        # Average the sums of per-step changes over all starting bodies, retaining the terminal transition
        # even if no member of that candidate survives selection.
        weights = torch.stack(action).sum(0)
        motor = None if steering[0] is None else torch.stack(steering).sum(0)
        count = int(torch.stack(steps).sum())
        self.parts.clear()
        if len(weights) == 1:
            return Change(weights[0] / n, None if motor is None else motor[0] / n, count, n)
        shared, personal = self._mix(weights, n)
        common, motors = (None, [None] * len(weights)) if motor is None else self._mix(motor, n)
        members = tuple(Change(a, m, count, n) for a, m in zip(personal, motors, strict=True))
        return Change(shared, common, count, n, members)
