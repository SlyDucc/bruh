"""Compare the health mutation group with direct sensitivity to the body's health in every supported layout."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import (
    checkpoint,
    context,
    evolve,
    exploration,
    places,
    refinement,
    search,
    valuation,
    voice,
)
from evolutionary_neural_networks.scenarios.foraging.actions import NEAR, Actions


def _responses(health):
    """Evaluate one active coefficient per row, holding every input except health fixed."""
    local = context.LOCAL_WIDTH - context.WIDTH
    n = max(refinement.WIDTH, local, valuation.WIDTH, exploration.WIDTH)
    unit = torch.eye(n)
    body = torch.ones(1, n, 16)
    body[..., 1] = health
    actions = Actions.create("cpu")
    poses = torch.ones(n, len(actions.motion), 3)
    history = torch.zeros(1, n, 8)
    activity = torch.zeros(n, 5)
    motion, tools = refinement.scores(
        unit[:, : refinement.WIDTH], body, torch.ones(1, n, 13), actions.motion, poses, activity[:, :3]
    )
    patch = torch.ones(1, n, 54, 10)
    patch[..., 13, :] = 0
    nearby = torch.ones(n, NEAR + 1)
    nearby[:, 4] = 0
    routes = actions.routes[1:].expand(n, -1, -1)
    landing = context.displacement(unit[:, :local], patch, body[0], nearby, routes, poses)
    prices = valuation.project(unit[:, : valuation.WIDTH], body, activity, history)
    rates = exploration.project(unit[:, : exploration.WIDTH], body, activity, history[..., -3])
    return (
        torch.cat((motion, tools.flatten(1)), 1)[: refinement.WIDTH],
        landing[:local],
        torch.cat(prices, 1)[: valuation.WIDTH],
        torch.cat(rates, 1)[: exploration.WIDTH],
    )


@pytest.fixture(scope="module")
def affected():
    return tuple((full != hurt).any(1).numpy() for full, hurt in zip(_responses(1.0), _responses(0.5), strict=True))


@pytest.mark.parametrize("responses", (0, *context.WIDTHS))
@pytest.mark.parametrize("adaptive", (False, True))
@pytest.mark.parametrize("with_places", (False, True))
def test_only_direct_health_inputs_are_selected(affected, responses, adaptive, with_places):
    feedback, local, personal, exploration_mask = affected
    assert [int(array.sum()) for array in affected] == [12, 12, 2, 2]
    extra = np.zeros(responses, dtype=bool)
    if responses >= context.LOCAL_WIDTH:
        extra[context.WIDTH : context.LOCAL_WIDTH] = local
    if responses in context.VALUED:
        extra[-valuation.WIDTH :] = personal
    parts = [np.zeros(voice.WIDTH, dtype=bool), feedback, extra]
    if adaptive:
        parts.append(exploration_mask)
    if with_places:
        parts.append(np.zeros(places.WIDTH, dtype=bool))
    expected = np.concatenate(parts)
    mask = search.mask(len(expected), "health", adaptive=adaptive, with_places=with_places)
    np.testing.assert_array_equal(mask, expected)


def test_health_cli_keeps_optional_readouts_and_uses_the_existing_mutation_scales(tmp_path):
    args = evolve.parse_args(["--start", str(tmp_path), "--out", "unused", "--blocks", "health"])
    bare = evolve.prepare(checkpoint.initialize(27), args)
    assert bare.responses is None and bare.exploration is None and bare.place_weights is None
    agent = replace(
        bare,
        responses=torch.zeros(context.VALUED[-1]),
        exploration=torch.zeros(exploration.WIDTH),
        place_weights=torch.ones(places.WIDTH),
    )
    pool = search.Population.create(evolve.prepare(agent, args))
    active = pool.active("health")
    assert active.sum() == 28
    full = pool.sample(np.random.default_rng(83), 3, "all")
    health = pool.sample(np.random.default_rng(83), 3, "health")
    np.testing.assert_array_equal(health[:, active], full[:, active])
    assert (health[:, ~active] == pool.center[~active]).all()
    updated = pool.update(health, np.array([0.0, 1.0, -1.0]), "health")
    np.testing.assert_array_equal(updated.center != pool.center, active)
    np.testing.assert_array_equal(updated.variance[~active], pool.variance[~active])
