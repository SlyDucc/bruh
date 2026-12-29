"""Compare agents from the same physical state, private memories, food schedule and random streams."""

from dataclasses import dataclass, replace
from functools import partial
from typing import NamedTuple

import torch
from torch import Tensor

from evolutionary_neural_networks.scenarios.foraging.rollout import advance, begin
from evolutionary_neural_networks.scenarios.stage_common import single_grouped
from evolutionary_neural_networks.scenarios.world import WorldConfig, WorldState, run_steps
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry
from evolutionary_neural_networks.tensors import tree_map


class Window(NamedTuple):
    """Carry a snapshot through the same rollout and CUDA graph as the uninterrupted lives."""

    current: dict
    first: WorldState
    found: Tensor


def _receipt_step(state, *args, **kwargs):
    carry, first, found = state.brain_carry
    before = state.replace(brain_carry=carry)
    after, stats = _step(before, *args, **kwargs)
    heard = stats["heard"].ne(0).any(-1)
    select = heard & ~found

    def capture(current, saved):
        # The agent tables pack both bodies together on the leading world axis.
        mask = select.repeat_interleave(len(current) // len(select))
        return torch.where(mask.view(-1, *([1] * (current.ndim - 1))), current, saved)

    # Replaying the listener's decision requires the state before either command takes effect.
    window = Window(after.brain_carry, tree_map(capture, before, first), found | heard)
    return after.replace(brain_carry=window), stats


def _step(state, genomes, chem, brain, cfg, *, agent, plan, interval, epsilon, rate_tick, policy):
    after, food, _, cmd, _, _ = advance(
        state,
        genomes,
        chem,
        agent,
        cfg,
        plan=plan,
        interval=interval,
        epsilon=epsilon,
        training=True,
        rate_tick=rate_tick,
        policy=policy,
    )
    return after, dict(
        reward=after.last_reward_delta,
        reserve=torch.where(after.bodies.alive, after.bodies.energy, 0.0),
        alive=state.bodies.alive,
        meal=food > 0,
        call=cmd[..., 6],
        heard=after.brain_carry["hearing"][..., -3],
    )


@dataclass(frozen=True)
class Lives:
    state: WorldState
    plan: Tensor | None
    interval: int
    chem: Chemistry
    cfg: WorldConfig

    def take(self, indices):
        """Copy all parts of a life together, including its current clocks."""

        def copy(t):
            # The learning tables pack world and agent on the first axis. Preserve all rows of each world.
            worlds = len(self.state.step)
            return t.unflatten(0, (worlds, -1)).index_select(0, indices).flatten(0, 1)

        return replace(self, state=tree_map(copy, self.state), plan=copy(self.plan) if self.plan is not None else None)

    def run(self, agent, steps, epsilon, *, receipts=None):
        state, step = self.state, _step
        if receipts is not None:
            window = Window(state.brain_carry, state, torch.zeros_like(state.step, dtype=torch.bool))
            state, step = state.replace(brain_carry=window), _receipt_step
        transition = partial(step, agent=agent, plan=self.plan, interval=self.interval, epsilon=epsilon)
        params = single_grouped(agent.genome, self.cfg.max_agents, len(self.state.step))
        end, stats = run_steps(state, params, self.chem, agent.brain, self.cfg, steps, transition=transition)
        if receipts is not None:
            carry, first, found = end.brain_carry
            end = end.replace(brain_carry=carry)
            # The start of this window already belongs to the regular pool.
            ids = (found & (first.step != self.state.step)).nonzero().flatten()
            if len(ids):
                receipts.append(replace(self, state=first).take(ids))
        return replace(self, state=end), stats

    def compare(
        self, agent, population, steps, epsilon, *, feedback=None, responses=None, exploration=None, place_weights=None
    ):
        """Run every candidate on every selected world. Both bodies share weights, never history."""
        count = len(self.state.step)
        n = len(population)
        indices = torch.arange(count, device=population.device).repeat_interleave(n)
        branches = self.take(indices)

        def expand(rows):
            return rows.repeat(count, 1).repeat_interleave(self.cfg.max_agents, 0)

        speaking = replace(agent.voice, weights=expand(population))
        motor = agent.feedback if feedback is None else expand(feedback)
        extra = agent.responses if responses is None else expand(responses)
        rates = agent.exploration if exploration is None else expand(exploration)
        locations = agent.place_weights if place_weights is None else expand(place_weights)
        selected = replace(
            agent, voice=speaking, feedback=motor, responses=extra, exploration=rates, place_weights=locations
        )
        _, results = branches.run(selected, steps, epsilon)
        return {k: value.unflatten(0, (count, n)) for k, value in results.items()}


def starts(env, agent, pairs):
    for state, seeds, chem, cfg in env.worlds(agent, pairs):
        state, plan = begin(state, seeds, agent, chem, env.steps, env.interval)
        yield Lives(state, plan, env.interval, chem, cfg)


def combine(parts):
    """Merge batches from one ecosystem before sampling, so the last partial batch has no extra weight."""
    first, *rest = parts
    if not rest:
        return first
    states = tree_map(lambda *xs: torch.cat(xs), first.state, *(part.state for part in rest))
    plan = None if first.plan is None else torch.cat([first.plan, *(part.plan for part in rest)])
    return replace(first, state=states, plan=plan)


def experience(lives, agent, duration, stride, epsilon, *, receipts=None):
    """Collect regular starts, optionally retaining the first audible observation in each interval too."""
    samples = []
    indices = []
    for step in range(0, duration, stride):
        bodies = lives.state.bodies
        live = bodies.alive.any(1).nonzero().flatten()
        if not len(live):
            break
        samples.append(lives.take(live).state)
        indices.append(live)
        if step + stride < duration or receipts is not None:
            lives, _ = lives.run(agent, min(stride, duration - step), epsilon, receipts=receipts)
    plan = lives.plan
    if plan is not None:
        plan = plan.index_select(0, torch.cat(indices))
    return replace(lives, state=tree_map(lambda *xs: torch.cat(xs), *samples), plan=plan)
