"""Run the joint readout inside the standard ecosystem step with optional food value changes."""

from dataclasses import dataclass, replace
from functools import partial

import torch
from torch import Tensor

from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.growing.synapses_list import list_size
from evolutionary_neural_networks.brains.io import N_ACTIONS, camera_bank
from evolutionary_neural_networks.scenarios.foraging import (
    context,
    continual,
    credit,
    handling,
    memory,
    mobility,
    partners,
    places,
    plastic_readout,
    reach,
    sight,
    steering,
    templates,
    wind,
)
from evolutionary_neural_networks.scenarios.foraging.policy import Policy
from evolutionary_neural_networks.scenarios.foraging.voice import Voice
from evolutionary_neural_networks.scenarios.foraging.voice import start as start_hearing
from evolutionary_neural_networks.scenarios.runner.chunked_rollout import CHUNK_STEPS
from evolutionary_neural_networks.scenarios.stage_common import single_grouped
from evolutionary_neural_networks.scenarios.tasks import adaptation
from evolutionary_neural_networks.scenarios.world import resolve_step, run_steps
from evolutionary_neural_networks.scenarios.world.rollout import kernel_for
from evolutionary_neural_networks.scenarios.world.step import observe_world
from evolutionary_neural_networks.sim_adapter.agents.camera import camera_query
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
    lifetime_rate: float | None = None
    voice: Voice | None = None
    feedback: Tensor | None = None
    responses: Tensor | None = None
    exploration: Tensor | None = None
    camera_prior: Tensor | None = None
    place_weights: Tensor | None = None
    local_rule: Tensor | None = None
    credit_rule: Tensor | None = None
    steering: Tensor | None = None
    wind_weights: Tensor | None = None
    inventory_mask: bool = False
    heat_weights: Tensor | None = None
    mobility_weights: Tensor | None = None
    handling_weights: Tensor | None = None
    conditional_weights: Tensor | None = None
    reach_memory: bool = False
    hand_alignment: Tensor | None = None


def compact(brain, genomes):
    """Pack fixed projected wiring for one life, leaving the inherited genomes available for mutation."""
    if brain.slots or brain.levels or brain.lifetime_rigl or brain.predictive or not brain.config.projection_width:
        return brain, genomes
    counts, _ = list_size(genomes["node_mask"], genomes["conn_mask"], brain.n_out, projected=True)
    slots = 1 << (max(1, int(counts.max())) - 1).bit_length()
    if slots >= brain.m * brain.n_nodes:
        return brain, genomes
    packed = GrowingBrain(brain.config, float_slots=slots)
    prepare = partial(packed.prepare, dense_drive=True)
    return packed, torch.vmap(prepare)(genomes) if counts.ndim else prepare(genomes)


def _observe(state, chem, cfg, agent, filters, experience):
    grid = agent.brain.config.camera_grid
    if agent.responses is None or agent.responses.shape[-1] not in context.CAMERA:
        return observe_world(state, chem, cfg, filters, grid=grid), None
    colors, effects = kernel_for(filters, templates.retrieve)(experience, agent.camera_prior)
    cues = colors.view(*state.bodies.alive.shape, *colors.shape[1:])
    features, hits = camera_query(state.cells, state.bodies, chem, cfg.body, filters, cues, grid=grid)
    obs = observe_world(state, chem, cfg).with_camera(features)
    return obs, sight.View(hits.flatten(0, -4), effects)


def _scores(carry, bodies, agent, config, params):
    trace = carry.pop("action_credit", None)
    sample_wind = carry.pop("wind", None)
    last_release = carry.pop("handling", None)
    score = kernel_for(bodies.energy, credit.scores)
    delayed = None if trace is None else score(trace, bodies, config, sample_wind)
    if sample_wind is not None:
        params, delayed = wind.project(agent.wind_weights, sample_wind, params, delayed)
    if last_release is not None:
        params, delayed = handling.project(
            agent.handling_weights, last_release, bodies.facing, bodies.pose, params, delayed
        )
    return params, delayed


def decide(state, params, chem, agent, cfg, policy, epsilon, *, gain=None):
    """Let plastic activation and the executed command both affect the next decision."""
    alive = state.bodies.alive
    carry = state.brain_carry.copy()
    experience = carry.pop("experience", None)
    previous, past = carry.pop("association", None), carry.pop("places", None)
    history = carry.pop("hearing", None)
    links = carry.pop("local_links", None)
    motor = carry.pop("motor", None)
    learning = carry.pop("continual", None)
    params, delayed = _scores(carry, state.bodies, agent, cfg.body, params)
    obs, view = _observe(state, chem, cfg, agent, camera_bank(params, carry), experience)
    body, hearing = cfg.body, None
    if history is not None:
        # Keep transferred weights and scalar offsets intact. Only the added projection reads the three new inputs.
        history, vectors = agent.voice.observe(obs, history, carry["state"][..., -N_ACTIONS:], alive, step=state.step)
        hearing = agent.voice, history, vectors
        obs = obs.replace(scalar=obs.scalar[..., :-3])
        body = replace(body, signal_channels=0)
    _, updated = policy(agent.brain, body, params, carry, obs, alive)
    # Older readouts learned coefficients for a single decaying color vector.
    sample = carry["ret_input"][..., :3]
    association = torch.zeros_like(sample)
    if previous is not None:
        association = 0.98 * previous + sample * (obs.reward_delta[..., None] / 40)
        updated["association"] = torch.where(alive[..., None], association, previous)
    responses = agent.responses
    if links is not None:
        learned = plastic_readout.sense(links, agent.local_rule, obs, alive)
        updated["local_links"] = learned
        responses = plastic_readout.combine(responses, plastic_readout.project(learned, agent.local_rule))
    cmd, inputs, decision = agent.policy.choose(
        obs,
        carry,
        updated,
        association,
        agent.weights if learning is None else continual.apply(agent.weights, learning.delta, agent.policy.layout),
        epsilon,
        experience,
        state.bodies.energy,
        cfg.body.max_energy,
        hearing=hearing,
        feedback=agent.feedback,
        responses=responses,
        view=view,
        exploration_weights=agent.exploration,
        inventory_mask=agent.inventory_mask,
        conditional_weights=agent.conditional_weights,
        recall=None if past is None else (agent.place_weights, past),
        delayed=delayed,
    )
    if agent.reach_memory and decision is not None:
        decision = decision._replace(patch=obs.spatial[..., 9:27, : memory.CUE].flatten(0, -3))
    if history is not None:
        updated["hearing"] = history
        if agent.voice.mode == "mute":
            cmd = torch.cat((cmd[..., :6], torch.zeros_like(cmd[..., 6:7]), cmd[..., 7:]), -1)
    if motor is not None:
        if gain is None and agent.mobility_weights is not None:
            gain, _ = mobility.read(state, agent.mobility_weights, cfg.body)
        cmd, updated["motor"] = steering.correct(
            agent.steering,
            motor,
            obs,
            state.bodies.pose,
            cmd,
            carry["rng"],
            epsilon,
            alive,
            gain=gain,
            alignment=agent.hand_alignment,
        )
    issued = torch.where(alive[..., None], cmd, 0.0)
    last = torch.where(alive[..., None], cmd[..., :N_ACTIONS], carry["state"][..., -N_ACTIONS:])
    updated["state"] = torch.cat((updated["state"][..., :-N_ACTIONS], last), -1)
    return issued, inputs, updated, decision


def pay_upkeep(state, upkeep):
    """Charge living bodies after deciding, before Sim settles meals, heating and starvation."""
    if upkeep is None:
        return state
    body = state.bodies
    energy = torch.where(body.alive, body.energy - upkeep, body.energy)
    return state.replace(bodies=body.replace(energy=energy))


def _resolve(state, cmd, carry, decision, chem, config, rate_tick, training, rate, record_events, heat, upkeep=None):
    # Sim overwrites this buffer only on consumption. Keep an unambiguous miss even for a bite straight ahead.
    forward = carry["ret_input"]
    if decision is not None:
        carry = {**carry, "ret_input": torch.full_like(forward, -1)}
    locate = decision is not None and decision.patch is not None
    after, food, events = resolve_step(
        pay_upkeep(state, upkeep),
        cmd,
        carry,
        chem,
        config,
        rate_tick,
        record_events=record_events or not training or locate or "handling" in state.brain_carry,
        snapshot=not training,
        heat=heat,
    )
    before, body = state.bodies, after.bodies
    after = adaptation.energy_feedback(before, after)
    if "wind" in state.brain_carry:
        observe = kernel_for(body.energy, wind.observe)
        current = observe(body, heat) if heat is not None else torch.zeros_like(state.brain_carry["wind"])
        after = after.replace(brain_carry={**after.brain_carry, "wind": current})
    if "motor" in carry:
        motor = kernel_for(body.energy, steering.learn)(carry["motor"], after.last_reward_delta, before.alive)
        after = after.replace(brain_carry={**after.brain_carry, "motor": motor})
    if "handling" in state.brain_carry:
        # Convert the body's own release to a displacement before it reaches memory.
        event = events[-1]
        offset = torch.stack(event[2:5], -1) - body.pos
        history = handling.learn(state.brain_carry["handling"], body.pos - before.pos, event[1], offset, before.alive)
        after = after.replace(brain_carry={**after.brain_carry, "handling": history})
    if "places" in state.brain_carry:
        past = state.brain_carry["places"]
        moved = kernel_for(past, places.learn)(past, body.pos - before.pos, after.last_reward_delta, before.alive)
        after = after.replace(brain_carry={**after.brain_carry, "places": moved})
    if decision is not None:
        bite = after.brain_carry["ret_input"]
        sample = None
        if locate:
            # The hand can cross a different cell from the nominal move. Retain the pre-action reference frame.
            sample = reach.contact(decision.patch, before.pos, before.facing, events[-1][2:5])
        experience = kernel_for(bite, memory.learn)(
            state.brain_carry["experience"],
            decision,
            cmd[..., :N_ACTIONS],
            body.pos - before.pos,
            bite,
            after.last_reward_delta,
            body.energy,
            config.body.max_energy,
            before.alive,
            rate,
            observed=sample,
        )
        retinal = torch.where(bite[..., :1] >= 0, bite, forward)
        after = after.replace(brain_carry={**after.brain_carry, "ret_input": retinal, "experience": experience})
    return after, food, events


def advance(
    state,
    params,
    chem,
    agent,
    config,
    *,
    plan,
    interval,
    epsilon,
    training,
    rate_tick,
    policy,
    record_events=False,
    heat=None,
    gain=None,
    upkeep=None,
):
    """Use the same physical transition when collecting features, recording and comparing continuations."""
    if plan is not None:
        chem = adaptation.active_chemistry(chem, plan, state.step, interval)
    cmd, inputs, carry, decision = decide(state, params, chem, agent, config, policy, epsilon, gain=gain)
    after, food, events = _resolve(
        state, cmd, carry, decision, chem, config, rate_tick, training, agent.lifetime_rate, record_events, heat, upkeep
    )
    if agent.credit_rule is not None:
        learned = credit.learn(
            state.brain_carry["action_credit"],
            agent.credit_rule,
            inputs[..., -3:],
            state.bodies,
            after.bodies,
            after.last_reward_delta,
            config.body,
            state.brain_carry.get("wind"),
            after.brain_carry.get("wind"),
        )
        after = after.replace(brain_carry={**after.brain_carry, "action_credit": learned})
    if "continual" in state.brain_carry:
        after = continual.learn(state, after, inputs, agent, config.body.max_energy)
    return after, food, events, cmd, inputs, decision


def transition(state, params, chem, brain, config, *, agent, plan, interval, epsilon, training, rate_tick, policy):
    after, food, events, cmd, inputs, decision = advance(
        state,
        params,
        chem,
        agent,
        config,
        plan=plan,
        interval=interval,
        epsilon=epsilon,
        training=training,
        rate_tick=rate_tick,
        policy=policy,
    )
    b, a = state.bodies, after.bodies
    reward = after.last_reward_delta
    if training:
        if decision is not None:
            inputs = torch.cat((decision.prediction.view(*reward.shape, 1), inputs), -1)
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
    data = {"frames": frame, "actions": cmd, "after_material": events[-1][6]}
    if agent.voice is not None:
        data["heard"] = after.brain_carry["hearing"][..., -3:]
    return after, data


def begin(state, seeds, agent, chem, steps, interval):
    """Initialize private experience once at birth, including in worlds that will later branch."""
    plan = None
    if interval:
        plan = torch.stack([adaptation.schedule(chem, seed, steps, interval) for seed in seeds])
    energy = state.bodies.energy
    if agent.lifetime_rate is None:
        initial = {"association": energy.new_zeros((*energy.shape, 3))}
    else:
        initial = {"experience": memory.start(energy, context=agent.responses is not None)}
    if agent.wind_weights is not None:
        initial["wind"] = energy.new_zeros((*energy.shape, len(wind.CHANNELS)))
    if agent.steering is not None:
        state = state.replace(bodies=state.bodies.continuous())
        initial["motor"] = steering.start(energy)
    if agent.local_rule is not None:
        initial["local_links"] = plastic_readout.start(energy, agent.local_rule)
    if agent.credit_rule is not None:
        initial["action_credit"] = credit.start(energy, agent.credit_rule)
    if agent.handling_weights is not None:
        initial["handling"] = handling.start(energy)
    if agent.place_weights is not None:
        initial["places"] = places.start(energy)
    if agent.voice is not None:
        remember = agent.responses is not None and agent.responses.shape[-1] in context.VALUED
        initial["hearing"] = start_hearing(energy, remember=remember)
    return state.replace(brain_carry={**state.brain_carry, **initial}), plan


def play(state, seeds, agent, chem, cfg, *, steps, interval, epsilon, training):
    """Carry each agent's full history across rollout chunks and reset it at the next birth."""
    agent = partners.expand(agent, len(seeds))
    state, plan = begin(state, seeds, agent, chem, steps, interval)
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
