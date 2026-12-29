"""Check that private visual queries reflect distinct cues and their signed energy estimates."""

import torch

from evolutionary_neural_networks.scenarios.foraging import memory, templates


def test_unused_slots_black_and_zero_effects_leave_camera_queries_disabled():
    table = memory.start(torch.zeros(2, 2))
    table.cues[[0, 2], 1, :3] = torch.tensor([0.25, 0.5, 0.125])
    table.last[1:, 1] = 1
    table.outcomes[:3, 1, 0] = torch.tensor([1.0, -3.0, 0.0])
    table.cues[3, 1, :3] = 1

    colors, effects = templates.retrieve(table)
    assert colors.is_contiguous() and effects.is_contiguous()
    expected = torch.zeros(4, 2, 3)
    expected[2, 0] = torch.tensor([0.5, 1.0, 0.25])
    torch.testing.assert_close(colors, expected)
    torch.testing.assert_close(effects, torch.tensor([[0, 0], [0, 0], [-3, 0], [0, 0]], dtype=torch.float32))


def test_rank_by_expected_magnitude_across_verbs_and_keep_raw_signed_values_private():
    table = memory.start(torch.zeros(1, 2))
    table.cues[:, :3, :3] = torch.eye(3)
    table.last[:, :3] = torch.tensor([1, 2, 3])
    table.outcomes[:, 0, 0] = torch.tensor([0.25, 100.0, -4.0])
    table.outcomes[0, 0, -1] = torch.tensor([0.75, -40.0, -8.0])
    table.outcomes[:, 1, 1] = torch.tensor([1.0, 23.0, 0.0])
    table.outcomes[:, 2, 2] = torch.tensor([0.0, 0.0, -1.0])

    colors, effects = templates.retrieve(table)
    torch.testing.assert_close(colors, torch.eye(3)[torch.tensor([[0, 1], [1, 0]])])
    torch.testing.assert_close(effects, torch.tensor([[-32.0, 23.0], [23.0, 22.0]]))


def test_camera_tolerance_excludes_duplicate_hues_even_across_physical_states():
    table = memory.start(torch.zeros(1))
    table.cues[0, :4] = torch.tensor(
        [
            [1.0, 0.0, 0.5, 0.1, 0.4],
            [0.5, 0.0, 0.25, 0.8, 0.1],
            [1.0, 0.039, 0.5, 0.7, 0.2],
            [1.0, 0.04, 0.5, 0.1, 0.4],
        ]
    )
    table.last[0, :4] = torch.arange(1, 5)
    table.outcomes[0, :4, 0, 0] = 1
    table.outcomes[0, :4, 0, 1] = torch.tensor([9.0, -8.0, 7.0, -6.0])
    colors, effects = templates.retrieve(table)
    torch.testing.assert_close(colors, table.cues[:, [0, 3], :3])
    torch.testing.assert_close(effects, torch.tensor([[9.0, -6.0]]))

    table.last[0, 3] = 0
    colors, effects = templates.retrieve(table)
    assert not colors[:, 1].any()
    torch.testing.assert_close(effects, torch.tensor([[9.0, 0.0]]))


def test_recent_write_breaks_equal_magnitude_ties_and_reversal_is_immediate():
    table = memory.start(torch.zeros(1))
    table.cues[0, :3, :3] = torch.eye(3)
    table.last[0, :3] = torch.tensor([2, 1, 3])
    table.outcomes[0, :3, 0, 0] = 1
    table.outcomes[0, :3, 0, 1] = torch.tensor([-4.0, 4.0, 4.0])
    colors, effects = templates.retrieve(table)
    torch.testing.assert_close(colors, table.cues[:, [2, 0], :3])
    torch.testing.assert_close(effects, torch.tensor([[4.0, -4.0]]))

    table.outcomes[0, 1, 0, 1] = -5.0
    table.last[0, 1] = 4
    colors, effects = templates.retrieve(table)
    torch.testing.assert_close(colors, table.cues[:, [1, 2], :3])
    torch.testing.assert_close(effects, torch.tensor([[-5.0, 4.0]]))
