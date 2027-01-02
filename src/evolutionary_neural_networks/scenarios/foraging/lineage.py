"""Batch ordinary growing-brain mutations and the corresponding inherited foraging action matrices."""

from dataclasses import dataclass, replace
from functools import partial
from itertools import batched

import numpy as np
import torch
from torch import Tensor

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.growing.shared import SharedProjection
from evolutionary_neural_networks.brains.io import CAMERA_INPUTS
from evolutionary_neural_networks.brains.mutate import growing_mutator
from evolutionary_neural_networks.scenarios.foraging import climate, continual, mobility, rollout, search, variation
from evolutionary_neural_networks.scenarios.foraging.policy import Policy
from evolutionary_neural_networks.scenarios.foraging.weather import Weather
from evolutionary_neural_networks.scenarios.stage_common import init_population_from_genome, world_sequence
from evolutionary_neural_networks.scenarios.world.rollout import Rollout, can_share_projection, run_batches
from evolutionary_neural_networks.tensors import tree_map


def _columns(matrix, before, after, offset, size):
    """Keep a neuron's motor and interaction columns attached to its inherited index after structural edits."""
    prefix, state, tail = matrix.split((offset, len(before), matrix.shape[-1] - offset - len(before)), -1)
    full = matrix.new_zeros(len(matrix), size)
    full[:, before] = state
    return torch.cat((prefix, full[:, after], tail), -1)


def align(agent, policy):
    source = agent.policy
    parts = source.layout.split(agent.weights)
    offset = agent.brain.config.scalar_inputs + CAMERA_INPUTS
    matrices = [
        _columns(matrix, source.active, policy.active, offset, agent.brain.m).flatten()
        for matrix in (parts.motor, parts.tool)
    ]
    return torch.cat((parts.value, *matrices))


def _dense(agent):
    policy = agent.policy
    size = agent.brain.m
    all_nodes = torch.arange(size, device=agent.weights.device)
    layout = replace(policy.layout, shared=policy.layout.shared + size - len(policy.active))
    return replace(policy, active=all_nodes, layout=layout)


def _mutate_brains(agent, seed, count, sigma, mut_add_neuron, mut_del_neuron):
    config = agent.brain.config
    if mut_add_neuron is not None:
        config = replace(config, mut_add_neuron=mut_add_neuron)
    if mut_del_neuron is not None:
        config = replace(config, mut_del_neuron=mut_del_neuron)
    key = randomness.key(seed, device=agent.weights.device)
    return init_population_from_genome(agent.genome, count, key, growing_mutator(config), sigma)


def _newborns(center, scale, count, rng):
    noise = rng.normal(size=(count, len(center)))
    noise[0] = 0
    return center + scale[:, None] * noise


def _movement(weights, draw):
    if weights is None:
        return None
    # Inherit the extra row until input samples are available. Keep the original random stream for every sibling.
    first = draw(weights[: mobility.WIDTH].cpu().numpy())
    if len(weights) == mobility.WIDTH:
        return first
    return torch.cat((first, weights[mobility.WIDTH :].expand_as(first)), -1)


@dataclass(frozen=True)
class Family:
    parent: rollout.Agent
    brains: dict[str, Tensor]
    policy: Policy
    action: Tensor
    values: Tensor
    rates: Tensor
    rules: Tensor | None
    credit_rules: Tensor | None = None
    motors: Tensor | None = None
    wind: Tensor | None = None
    heating: Tensor | None = None
    mobility: Tensor | None = None
    handling: Tensor | None = None
    conditional: Tensor | None = None
    alignment: Tensor | None = None

    @classmethod
    def sample(
        cls,
        agent,
        seed,
        count,
        *,
        sigma=0.02,
        readout=0.08,
        context_mutation=0.0,
        observations=None,
        mut_add_neuron=None,
        mut_del_neuron=None,
    ):
        """Keep the parent in slot zero and optionally interleave focused changes with ordinary mutations."""
        if agent.lifetime_rate is None or agent.voice is None:
            raise ValueError("Expected a foraging policy with personal learning")
        rng = np.random.default_rng(seed)
        device = agent.weights.device
        brains = _mutate_brains(agent, seed, count, sigma, mut_add_neuron, mut_del_neuron)
        policy = _dense(agent)
        scale = readout * np.exp(rng.uniform(-1, 1, count))

        def draw(x):
            return torch.as_tensor(_newborns(x, scale, count, rng), dtype=agent.weights.dtype, device=device)

        action = draw(align(agent, policy).cpu().numpy())
        values = draw(search.parameters(agent))
        rate = float(agent.lifetime_rate)
        logit = np.log(rate / max(1 - rate, 1e-8))
        rates = draw(np.asarray([logit])).flatten().sigmoid()
        rates[0] = rate
        rules = None if agent.local_rule is None else draw(agent.local_rule.cpu().numpy())
        credit_rules = None if agent.credit_rule is None else draw(agent.credit_rule.cpu().numpy())
        motors = None if agent.steering is None else draw(agent.steering.cpu().numpy())
        wind = None if agent.wind_weights is None else draw(agent.wind_weights.cpu().numpy())
        heating = None if agent.heat_weights is None else draw(agent.heat_weights.cpu().numpy())
        movement = _movement(agent.mobility_weights, draw)
        handling = None if agent.handling_weights is None else draw(agent.handling_weights.cpu().numpy())
        conditional = None if agent.conditional_weights is None else draw(agent.conditional_weights.cpu().numpy())
        family = cls(
            agent,
            brains,
            policy,
            action,
            values,
            rates,
            rules,
            credit_rules,
            motors,
            wind,
            heating,
            movement,
            handling,
            conditional,
            None if agent.hand_alignment is None else draw(agent.hand_alignment.cpu().numpy()).clamp_(0, 1),
        )
        if count > 1 and (context_mutation or observations is not None):
            variation.interleave(family, rng, context_mutation, observations)
        return family

    def member(self, index):
        genome = tree_map(lambda x: x[index].clone(), self.brains)
        child = search.policy(self.parent, self.values[index].clone())
        child = replace(child, genome=genome, policy=self.policy, weights=self.action[index])
        policy = Policy.create(child.brain.config, genome)
        rate = self.parent.lifetime_rate if index == 0 else float(self.rates[index])
        rule = None if self.rules is None else self.rules[index].clone()
        credit = None if self.credit_rules is None else self.credit_rules[index].clone()
        return replace(
            child,
            policy=policy,
            weights=align(child, policy),
            lifetime_rate=rate,
            local_rule=rule,
            credit_rule=credit,
            steering=None if self.motors is None else self.motors[index].clone(),
            wind_weights=None if self.wind is None else self.wind[index].clone(),
            heat_weights=None if self.heating is None else self.heating[index].clone(),
            mobility_weights=None if self.mobility is None else self.mobility[index].clone(),
            handling_weights=None if self.handling is None else self.handling[index].clone(),
            conditional_weights=None if self.conditional is None else self.conditional[index].clone(),
            hand_alignment=None if self.alignment is None else self.alignment[index].clone(),
        )

    def with_reference(self, agent, *, keep_parent=False, slot=0):
        """Insert the incumbent at zero or replace one mutation with a continuing challenger."""
        if not 0 <= slot < len(self.action) or (slot and keep_parent):
            raise ValueError("A reference needs an existing slot. Only slot zero can shift the parent.")
        if self.parent.inventory_mask != agent.inventory_mask:
            raise ValueError("A reference policy must have the same inventory mask")
        if self.parent.reach_memory != agent.reach_memory:
            raise ValueError("A reference policy must have the same reach memory setting")
        if self.parent.brain.config != agent.brain.config:
            raise ValueError("A reference policy must have the same brain configuration")

        def insert(rows, one):
            # Spend a mutation slot on the unmodified donor when its earlier score needs a fresh check.
            if keep_parent:
                return torch.cat((one[None], rows[:-1]))
            return torch.cat((rows[:slot], one[None], rows[slot + 1 :]))

        def optional(rows, one):
            if (rows is None) != (one is None):
                raise ValueError("The reference policy and its challengers need matching learning rules")
            return None if rows is None else insert(rows, one)

        movement, reference = mobility.match(self.mobility, agent.mobility_weights)
        return replace(
            self,
            parent=self.parent if slot else agent,
            brains=tree_map(insert, self.brains, agent.genome),
            action=insert(self.action, align(agent, self.policy)),
            values=insert(self.values, self.values.new_tensor(search.parameters(agent))),
            rates=insert(self.rates, self.rates.new_tensor(agent.lifetime_rate)),
            rules=optional(self.rules, agent.local_rule),
            credit_rules=optional(self.credit_rules, agent.credit_rule),
            motors=optional(self.motors, agent.steering),
            wind=optional(self.wind, agent.wind_weights),
            heating=optional(self.heating, agent.heat_weights),
            mobility=optional(movement, reference),
            handling=optional(self.handling, agent.handling_weights),
            conditional=optional(self.conditional, agent.conditional_weights),
            alignment=optional(self.alignment, agent.hand_alignment),
        )

    def compact(self):
        """Use a separate rollout representation so selection always inherits the original dense genome."""
        brain, genomes = rollout.compact(self.parent.brain, self.brains)
        return replace(self, parent=replace(self.parent, brain=brain), brains=genomes)

    def broadcast(self, worlds, slots, *, share_projection=False):
        """Assign both partners the same inherited parameters and independent private state."""
        count = len(self.action)
        index = torch.arange(count, device=self.action.device).repeat(worlds)
        bodies = index.repeat_interleave(slots)
        shared, brains = (
            SharedProjection.separate(self.brains, worlds * slots) if share_projection else (None, self.brains)
        )
        params = tree_map(lambda x: x.index_select(0, bodies).unflatten(0, (-1, slots)), brains)
        if shared is not None:
            params["shared_projection"] = shared
        agent = search.policy(self.parent, self.values[bodies])
        rule = None if self.rules is None else self.rules[bodies]
        credit = None if self.credit_rules is None else self.credit_rules[bodies]
        agent = replace(
            agent,
            policy=self.policy,
            weights=self.action[bodies],
            lifetime_rate=self.rates[bodies],
            local_rule=rule,
            credit_rule=credit,
            steering=None if self.motors is None else self.motors[bodies],
            wind_weights=None if self.wind is None else self.wind[bodies],
            heat_weights=None if self.heating is None else self.heating[bodies],
            mobility_weights=None if self.mobility is None else self.mobility[bodies],
            handling_weights=None if self.handling is None else self.handling[bodies],
            conditional_weights=None if self.conditional is None else self.conditional[bodies],
            hand_alignment=None if self.alignment is None else self.alignment[bodies],
        )
        return agent, params


def _history(values, worlds, count, steps):
    rows = values.unflatten(0, (worlds, count)).cpu().numpy()
    if rows.shape[2] == steps:
        return rows
    # Zero credit and no edits after death. Keep the time axis for the same reduction order and denominator.
    full = np.zeros((worlds, count, steps, *rows.shape[3:]), dtype=rows.dtype)
    full[:, :, : rows.shape[2]] = rows
    return full


@dataclass(frozen=True)
class TrialBatch:
    """Pair a trial with fresh map seeds and an optional comparison panel."""

    trial: climate.Trial
    start: int
    worlds: int
    panel: tuple[int, int] | None = None


def _requests(family, trials, *, detail, record, capture_inputs, capture_edits, stop_on_extinction, learning):
    count = len(family.action)
    for index, batch in enumerate(trials):
        trial = batch.trial
        env = trial.ecosystem()
        pairs = world_sequence(batch.start, batch.worlds)
        if batch.panel is not None:
            pairs.extend(world_sequence(*batch.panel))
        order = None
        if isinstance(env, climate.MixedTerrain):
            order = [seed for seed, _ in pairs]
            pairs = env.grouped(pairs)
        for initial, seeds, chem, cfg in env.worlds(family.parent, pairs):
            state, _ = rollout.begin(initial, seeds, family.parent, chem, env.steps, 0)
            state = climate._replicate(state, count)
            share = can_share_projection(family.parent.brain, family.action.device)
            current, params = family.broadcast(len(seeds), cfg.max_agents, share_projection=share)
            if learning is not None:
                state = continual.begin(state, current)
            ids = np.repeat(seeds, count)
            step = partial(
                climate._step,
                agent=current,
                upkeep=trial.upkeep(params),
                weather=Weather.prepare(trial.climate, state.cells, chem, ids),
                harvest=trial.harvest(env, state.cells, chem, ids),
                epsilon=trial.explore,
                detail=detail,
                record=record,
                capture_edits=capture_edits,
                capture_mobility=capture_inputs or current.mobility_weights is not None,
                **trial.nutrition(chem, ids),
            )
            request = Rollout(
                state,
                params,
                chem,
                current.brain,
                cfg,
                env.steps,
                transition=step,
                stop_on_extinction=stop_on_extinction,
            )
            yield index, order, seeds, request


def simulate_many(
    family,
    trials,
    *,
    streams=1,
    detail=False,
    record=False,
    stop_on_extinction=False,
    capture_inputs=False,
    capture_edits=False,
    learning=None,
):
    """Run TrialBatch entries from one inherited family, combining learning in request order.

    Each active body learns within its life. CUDA can process up to `streams` independent groups
    together, including groups with different clocks or terrain. Each gets its own graph pool.
    """
    if streams < 1:
        raise ValueError("Use at least one world stream")
    if family.action.is_cuda:
        family = family.compact()
    else:
        streams = 1
    trials = list(trials)
    results = [[] for _ in trials]
    orders = [None] * len(trials)
    requests = _requests(
        family,
        trials,
        detail=detail,
        record=record,
        stop_on_extinction=stop_on_extinction,
        capture_inputs=capture_inputs,
        capture_edits=capture_edits,
        learning=learning,
    )
    for group in batched(requests, streams):
        outcomes = run_batches([item[-1] for item in group])
        for (i, order, seeds, request), (end, data) in zip(group, outcomes, strict=True):
            if learning is not None:
                learning.add(end)
            history = {k: _history(t, len(seeds), len(family.action), request.n_steps) for k, t in data.items()}
            results[i].append(dict(history, seeds=np.asarray(seeds)))
            orders[i] = order
    return [climate.merge_batches(parts, order) for parts, order in zip(results, orders, strict=True)]


def simulate(
    family,
    trial,
    start,
    worlds,
    *,
    detail=False,
    record=False,
    panel=None,
    stop_on_extinction=False,
    capture_inputs=False,
    capture_edits=False,
    learning=None,
    streams=1,
):
    """Evaluate all siblings on each map. Selection may zero-fill the suffix after the last death."""
    return simulate_many(
        family,
        [TrialBatch(trial, start, worlds, panel)],
        streams=streams,
        detail=detail,
        record=record,
        stop_on_extinction=stop_on_extinction,
        capture_inputs=capture_inputs,
        capture_edits=capture_edits,
        learning=learning,
    )[0]
