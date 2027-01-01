"""Check that inference maximizes the same joint action value that training fits."""

import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.scenarios.foraging.actions import AIMS, KINDS, MOVES, SIGNALS, Actions, select
from evolutionary_neural_networks.scenarios.foraging.fit import design
from evolutionary_neural_networks.scenarios.foraging.policy import (
    LOCAL,
    TILE,
    Layout,
    scores,
    selected_cells,
    tiles,
)
from evolutionary_neural_networks.scenarios.world.brain_io import decode_actions


def test_every_command_round_trips_through_native_fields():
    table = Actions.create("cpu")
    choices = torch.cartesian_prod(
        torch.arange(2 * len(MOVES)), torch.arange(1 + (KINDS - 1) * len(AIMS)), torch.arange(len(SIGNALS))
    )
    commands = table.commands(choices)
    motion, verb, voice = decode_actions(commands)
    assert len(torch.unique(commands, dim=0)) == len(choices)
    torch.testing.assert_close(motion[:, :4], table.motion[choices[:, 0]])
    torch.testing.assert_close(voice[:, 0], table.signal[choices[:, 2]])
    assert torch.equal(verb.long(), (choices[:, 1] + len(AIMS) - 1) // len(AIMS))
    assert set(verb.tolist()) == set(range(KINDS))


def test_greedy_and_explored_actions_agree_with_training_features():
    table = Actions.create("cpu")
    layout = Layout(3, 9)
    keys = randomness.split(randomness.key(239), 23)
    rand = torch.Generator().manual_seed(28)
    weights = torch.randn(layout.size, generator=rand)
    context = torch.randn(len(keys), layout.shared, generator=rand)
    projected = torch.randn(len(keys), layout.projected, generator=rand)
    spatial = torch.randn(len(keys), 54, 10, generator=rand)
    cells = tiles(spatial, context[:, 0].sigmoid(), context[:, 1:4])
    indices = table.targets[torch.arange(len(keys)) % 2]
    parts = layout.split(weights)
    values = scores(context, cells, indices, parts)
    total = values.motion[:, :, None, None] + values.interaction[:, :, :, None] + values.signal[:, None, None, :]
    for epsilon in (0.0, 1.0):
        choice = select(*values, keys, epsilon)
        deliberate = select(*values, keys, epsilon, explore_signal=False)
        torch.testing.assert_close(deliberate[:, :2], choice[:, :2])
        torch.testing.assert_close(deliberate[:, 2], values.signal.argmax(-1))
        local = selected_cells(cells, indices, choice)
        raw = torch.cat((projected, context, local, choice), 1)
        estimated = design(raw, layout) @ weights
        actual = total[torch.arange(len(keys)), *choice.T]
        torch.testing.assert_close(estimated, actual + projected @ parts.value, atol=1e-5, rtol=1e-5)
        if epsilon == 0:
            torch.testing.assert_close(actual, total.flatten(1).amax(1))


def test_per_body_readouts_match_scoring_each_agent_alone():
    layout = Layout(3, 9)
    rand = torch.Generator().manual_seed(31)
    table = Actions.create("cpu")
    for count in (1, 7):
        weights = torch.randn(count, layout.size, generator=rand)
        shared = torch.randn(count, layout.shared, generator=rand)
        spatial = torch.randn(count, 54, 10, generator=rand)
        cells = tiles(spatial, shared[:, 0].sigmoid(), shared[:, 1:4])
        indices = table.targets[torch.arange(count) % 2]
        together = scores(shared, cells, indices, layout.split(weights))
        for i in range(count):
            row = slice(i, i + 1)
            alone = scores(shared[row], cells[row], indices[row], layout.split(weights[i]))
            for batch, single in zip(together, alone, strict=True):
                torch.testing.assert_close(batch[row], single, rtol=1e-5, atol=1e-5)


def test_target_can_change_move_and_interaction_together():
    layout = Layout(1, 1)
    table = Actions.create("cpu")
    keys = randomness.split(randomness.key(11), 2)
    parts = layout.split(torch.zeros(layout.size))
    parts.motor[0, 0] = 1
    parts.tool[0, -LOCAL + TILE] = 3
    cells = torch.zeros(2, 19, TILE)
    # A translated aim can reach the front-right cell after a forward step and a rightward bite.
    cells[1, 14, 0] = 1
    values = scores(torch.ones(2, 1), cells, table.targets[1:].expand(2, -1, -1, -1), parts)
    chosen = select(*values, keys, 0.0)
    assert chosen[0].tolist() == [0, 0, 0]
    assert chosen[1].tolist() == [1, 2, 0]
    torch.testing.assert_close(table.commands(chosen)[1, :6], torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 1.0]))
