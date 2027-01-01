"""Score one joint action from the plastic brain, previous experience and visible targets."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor

from evolutionary_neural_networks.brains.io import CAMERA_INPUTS, N_ACTIONS
from evolutionary_neural_networks.scenarios.foraging import conditional, context, exploration, places, refinement, sight
from evolutionary_neural_networks.scenarios.foraging import memory as associations
from evolutionary_neural_networks.scenarios.foraging.actions import (
    AIMS,
    KINDS,
    MOVES,
    NEAR,
    POSES,
    SIGNALS,
    Actions,
    select,
)
from evolutionary_neural_networks.scenarios.world.rollout import cuda_kernel

# Three spatial color products and their squares supplement six sensed channels at each possible target.
TILE = 12 * 4 + 3
MOTOR = len(MOVES) + 1 + len(SIGNALS) - 1
VERBS = KINDS - 1
LOCAL = POSES * TILE
AUX = N_ACTIONS + 1 + 3 + 1


class Scores(NamedTuple):
    motion: Tensor
    interaction: Tensor
    signal: Tensor


class Weights(NamedTuple):
    value: Tensor
    motor: Tensor
    tool: Tensor


class Readouts(NamedTuple):
    feedback: Tensor | None
    responses: Tensor | None
    hearing: tuple | None
    view: sight.View | None
    exploration: Tensor | None
    recall: tuple | None
    delayed: tuple | None
    inventory: Tensor | None
    response: tuple | None


@dataclass(frozen=True)
class Layout:
    projected: int
    shared: int

    @property
    def tool(self):
        return self.shared + len(AIMS) + LOCAL

    @property
    def size(self):
        return self.projected + MOTOR * self.shared + VERBS * self.tool

    def split(self, weights):
        value, motor, tool = weights.split([self.projected, MOTOR * self.shared, VERBS * self.tool], dim=-1)
        return Weights(value, motor.unflatten(-1, (MOTOR, self.shared)), tool.unflatten(-1, (VERBS, self.tool)))


def tiles(spatial, energy, memory):
    """Keep the local view distinct for a blocked move, a translation and a step up."""
    near = spatial[..., 9:27, :]
    rgb = near[..., :3]
    raw = torch.cat((near[..., :5], near[..., 9:10], rgb.square(), rgb * rgb.roll(1, -1)), -1)
    e = energy[..., None, None]
    features = torch.cat((raw, raw * e, raw * e.pow(4), raw * e.pow(16), rgb * memory[..., None, :]), -1)
    return torch.cat((features, torch.zeros_like(features[..., :1, :])), -2)


def _target_scores(weights, cells, indices):
    # Project each sensed cell once. Each motion and direction can then look up its candidate cells.
    matrix = weights.unflatten(-1, (POSES, TILE)).transpose(-3, -2).flatten(-3, -2)
    scores = cells @ matrix.transpose(-1, -2)
    scores = scores.view(-1, NEAR + 1, POSES, VERBS)
    lookup = indices.reshape(len(scores), -1, POSES, 1).expand(-1, -1, -1, VERBS)
    return scores.gather(1, lookup).sum(2).view(len(scores), 2 * len(MOVES), len(AIMS), VERBS)


def _project_rows(shared, matrix):
    """Apply a shared readout or each body's own readout without specializing on the population size."""
    if matrix.ndim == 2:
        return shared @ matrix.T
    return torch.bmm(shared[:, None, :], matrix.transpose(-1, -2)).squeeze(1)


def scores(shared, cells, indices, weights):
    """Factor the action values without dropping the dependence of interaction on motion."""
    motor = _project_rows(shared, weights.motor)
    move, jump, vocal = motor.split((len(MOVES), 1, len(SIGNALS) - 1), -1)
    motion = torch.cat((move, move + jump), -1)
    signal = torch.cat((torch.zeros_like(jump), vocal), -1)
    context, direction, local = weights.tool.split((shared.shape[-1], len(AIMS), LOCAL), -1)
    target = _target_scores(local, cells, indices).transpose(-2, -1)
    aimed = target + direction.unsqueeze(-3) + _project_rows(shared, context)[:, None, :, None]
    interaction = torch.cat((torch.zeros_like(motion[..., None]), aimed.flatten(-2)), -1)
    return Scores(motion, interaction, signal)


def selected_cells(cells, indices, choice):
    move, tool, _ = choice.unbind(-1)
    direction = (tool - 1).clamp_min(0) % len(AIMS)
    key = (move * len(AIMS) + direction)[:, None, None].expand(-1, 1, POSES)
    ids = indices.flatten(1, 2).gather(1, key).squeeze(1)
    return cells.gather(1, ids[..., None].expand(-1, -1, TILE)).flatten(1)


def _forecast(obs, geometry, experience, energy, capacity, readouts):
    if experience is None:
        return None, None
    cells, indices, routes, _ = geometry
    responses, hearing = readouts.responses, readouts.hearing
    held = obs.scalar[..., 9:14] if responses is not None else None
    prices = context.prices(responses, obs.scalar, experience.activity, hearing)
    prediction = associations.predict(
        experience, cells, indices, routes, energy, capacity, inventory=held, valuation=prices
    )
    return prediction, prices


def _adjust(values, obs, previous, geometry, activity, readouts, prediction, prices):
    """Combine lifetime estimates with inherited action scores before choosing any part of the command."""
    feedback, responses = readouts.feedback, readouts.responses
    hearing, view = readouts.hearing, readouts.view
    movement = values.motion
    interactions = values.interaction + prediction.effect
    if feedback is not None:
        correction, tools = refinement.scores(
            feedback, obs.scalar, previous, geometry.motion, prediction.poses, activity[:, :3]
        )
        movement = movement + correction
        interactions = interactions + tools
    changes = None
    if responses is not None and hearing is not None:
        heard = hearing[1][..., -3]
        changes = context.scores(responses, obs, activity, prediction, geometry, heard, view, prices)
        movement = movement + changes.movement
        interactions = interactions + changes.interaction
    return Scores(movement, interactions, values.signal), changes


@dataclass(frozen=True)
class Policy:
    """Keep the recurrent activation layout and action geometry consistent between inference and fitting."""

    actions: Actions
    active: Tensor
    layout: Layout

    @classmethod
    def create(cls, config, genome):
        if not config.camera or not config.retina or not config.projection_width or config.n_outputs != N_ACTIONS:
            raise ValueError(
                "Joint learning requires a projected growing brain with a camera, retina and standard body"
            )
        nodes = genome["node_mask"]
        mask = torch.ones_like(nodes) if config.lifetime_rigl else nodes
        active = torch.nonzero(mask).flatten()
        shared = config.scalar_inputs + CAMERA_INPUTS + active.numel() + AUX
        return cls(Actions.create(nodes.device), active, Layout(config.projection_width, shared))

    def choose(
        self,
        obs,
        old,
        updated,
        memory,
        weights,
        epsilon,
        experience,
        energy,
        capacity,
        *,
        hearing=None,
        feedback=None,
        responses=None,
        view=None,
        exploration_weights=None,
        recall=None,
        delayed=None,
        inventory_mask=False,
        conditional_weights=None,
    ):
        """Consult the same recurrent features for steering, jumping, signaling and each interaction."""
        # The target features and predicted effect feed the next learning step. Fusing them with scoring
        # can change their rounding even when the chosen command stays the same.
        cells = tiles(obs.spatial, obs.scalar[..., 0], memory).flatten(0, -3)
        grounded = (obs.scalar[..., 3] > 0.5).long().flatten()
        indices = self.actions.targets[grounded]
        geometry = context.Geometry(cells, indices, self.actions.routes[grounded], self.actions.motion)
        inventory = obs.scalar[..., 8].flatten() if inventory_mask else None
        response = conditional.project(conditional_weights, obs)
        readouts = Readouts(
            feedback, responses, hearing, view, exploration_weights, recall, delayed, inventory, response
        )
        prediction, prices = _forecast(obs, geometry, experience, energy, capacity, readouts)
        activity = None if experience is None else experience.activity
        batched = weights.is_cuda and weights.ndim == 2 and not torch.compiler.is_compiling()
        # New layouts can exhaust the compiler cache. Allow eager decisions in that case.
        pick = cuda_kernel(Policy._pick, fullgraph=False) if batched else Policy._pick
        return pick(self, obs, old, updated, memory, weights, epsilon, geometry, readouts, activity, prediction, prices)

    def _pick(self, obs, old, updated, memory, weights, epsilon, geometry, readouts, activity, prediction, prices):
        cells, indices, _, _ = geometry
        hearing = readouts.hearing
        previous = old["state"][..., -N_ACTIONS:]
        state = updated["state"].index_select(-1, self.active)
        reward = obs.reward_delta[..., None] / 40
        bias = torch.ones_like(reward)
        inputs = torch.cat((obs.camera, obs.scalar, state, previous, reward, memory, bias), -1)
        values = scores(inputs.flatten(0, -2), cells, indices, self.layout.split(weights))
        keys = old["rng"].reshape(-1, 2)
        changes = rates = None
        if prediction is not None:
            values, changes = _adjust(values, obs, previous, geometry, activity, readouts, prediction, prices)
        if hearing is not None:
            voice, history, vectors = hearing
            correction, signal = voice.scores(
                obs, previous, history, vectors, self.actions.motion, values.signal, changes=changes
            )
            values = Scores(values.motion + correction, values.interaction, signal)
            if readouts.exploration is not None:
                rates = exploration.project(readouts.exploration, obs.scalar, activity, history[..., -3])
        if readouts.recall is not None:
            adjustment = places.project(*readouts.recall, obs.scalar, self.actions.motion)
            values = Scores(values.motion + adjustment, values.interaction, values.signal)
        if readouts.delayed is not None:
            travel, tool = readouts.delayed
            values = Scores(values.motion + travel, values.interaction + tool[:, None], values.signal)
        # A population explores calls through weight changes. Random calls would also give away the sender's location.
        chosen = select(
            *values,
            keys,
            epsilon,
            explore_signal=hearing is None,
            rates=rates,
            inventory=readouts.inventory,
            response=readouts.response,
        )
        local = selected_cells(cells, indices, chosen)
        decision = associations.selected(prediction, local, chosen) if prediction is not None else None
        batch = inputs.shape[:-1]
        command = self.actions.commands(chosen).view(*batch, N_ACTIONS)
        raw = torch.cat((updated["last_pre"], inputs, local.view(*batch, LOCAL), chosen.view(*batch, 3)), -1)
        return command, raw, decision
