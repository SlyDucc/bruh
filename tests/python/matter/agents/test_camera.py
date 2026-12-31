"""Check what a forward camera sees and how its features reach the growing brain."""

import math

import pytest
import torch
from _bodies_helpers import _bodies

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.genome_io import tile_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.scenarios.world import WorldConfig, advance_world, init_world
from evolutionary_neural_networks.sim_adapter.agents import BodyConfig
from evolutionary_neural_networks.sim_adapter.agents.camera import camera_features, camera_query
from evolutionary_neural_networks.sim_adapter.cells import Config, initial_cells
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.sim_adapter.native import cuda_available
from evolutionary_neural_networks.tensors import tree_map, tree_stack

GRID = Config(48, 12, 32)
EYE = (4, 5, 16)
FRUIT = (42, 5, 16)


def _scene(chem):
    cells = initial_cells(GRID, chem)
    cells.material.fill_(chem.names.index("air"))
    cells.moisture.zero_()
    cells.material[FRUIT] = chem.names.index("fruit")
    colors = chem.color.clone()
    colors[chem.names.index("fruit")] = torch.tensor([255, 0, 0])
    colors[chem.names.index("rock")] = torch.tensor([0, 0, 255])
    return cells, chem.replace(color=colors)


def _bank(count):
    filters = torch.zeros(count, 8, 5)
    filters[:, :5, :] = torch.eye(5)
    return filters


def _view(cells, bodies, chem):
    features = camera_features(cells, bodies, chem, BodyConfig(), _bank(len(bodies.alive)))
    return features.reshape(-1, 3, 8, 4)


def test_camera_keeps_a_single_pixel_and_stops_at_the_first_hit(chem):
    cells, chem = _scene(chem)
    bodies = _bodies([EYE, EYE], alive=[True, False])
    view = _view(cells, bodies, chem)
    assert not view[1].any() and not view[0, [0, 2]].any()
    strength = math.tanh(1)
    forward = view[0, 1]
    torch.testing.assert_close(forward[0], torch.tensor([strength, 0, 0, strength / 38]))
    assert not forward[1:3].any()
    assert forward[3, 0].item() == pytest.approx(math.tanh(1 / 38))
    cells.material[8, 5, 16] = chem.names.index("rock")
    blocked = _view(cells, bodies, chem)[0, 1]
    assert not blocked[0].any()
    torch.testing.assert_close(blocked[2], torch.tensor([strength, 0, 0, strength / 4]))
    cells.material.fill_(chem.names.index("air"))
    assert not _view(cells, bodies, chem).any()


@pytest.mark.parametrize(("side", "sector"), [(-1, 0), (1, 2)])
def test_camera_uses_body_coordinates_and_signed_elevation(chem, side, sector):
    cells, chem = _scene(chem)
    cells.material[FRUIT] = chem.names.index("air")
    # Facing +z, the agent's right points along -x.
    cells.material[20 - 10 * side, 8, 10] = chem.names.index("fruit")
    bodies = _bodies([(20, 5, 4)], facing=[1])
    view = _view(cells, bodies, chem)[0, :, 0]
    assert view[:, 0].count_nonzero() == 1
    strength, yaw, pitch, depth = view[sector].tolist()
    assert strength == pytest.approx(math.tanh(1)) and yaw * side > 0 and pitch > 0
    assert depth / strength == pytest.approx(1 / math.sqrt(145))
    cues = torch.tensor([[[1.0, 0, 0], [0, 0, 0]]])
    _, matches = camera_query(cells, bodies, chem, BodyConfig(), _bank(1), cues)
    assert matches[0, sector, 0].tolist() == [1, 6, 3, 10 * side]
    assert matches[..., 0].count_nonzero() == 1
    bodies.facing[0] = 3
    assert not _view(cells, bodies, chem).any()
    assert not camera_query(cells, bodies, chem, BodyConfig(), _bank(1), cues)[1].any()


def test_agents_occlude_material_and_each_agent_has_its_own_filters(chem):
    cells, chem = _scene(chem)
    bodies = _bodies([EYE, (14, 5, 16)], facing=[0, 2])
    filters = _bank(2)
    filters[1, [0, 1]] = filters[1, [1, 0]]
    features = camera_features(cells, bodies, chem, BodyConfig(), filters).view(2, 3, 8, 4)
    forward = features[:, 1]
    assert forward[0, 0, 0] > 0 and forward[1, 0, 0] == 0
    assert torch.equal(forward[0, 0], forward[1, 1])
    assert torch.equal(forward[0, 2], forward[1, 2])
    assert (forward[:, 2, 3] / forward[:, 2, 0]).tolist() == pytest.approx([0.1, 0.1])


def test_continuous_camera_sees_around_partner_and_reports_its_actual_center(chem):
    cells, chem = _scene(chem)
    bodies = _bodies([EYE, (14, 5, 16)], facing=[0, 2]).continuous()
    cues = torch.tensor([[[1.0, 0, 0], [1.0, 0, 1]]]).expand(2, -1, -1)
    args = cells, bodies, chem, BodyConfig(), _bank(2), cues
    _, blocked = camera_query(*args)
    assert not blocked[0, :, 0].any()
    torch.testing.assert_close(blocked[0, 1, 1], torch.tensor([1.0, 10, -0.05, 0]))

    bodies.pose[1, 2] = 0.4
    _, visible = camera_query(*args)
    torch.testing.assert_close(visible[0, 1, 0], torch.tensor([1.0, 38, 0, 0]))
    torch.testing.assert_close(visible[0, 1, 1], torch.tensor([1.0, 10, -0.05, 0.4]))
    cells.material[8, 5, 16] = chem.names.index("rock")
    assert not camera_query(*args)[1][0].any()


@pytest.mark.parametrize("height", [-0.325, 0.425])
def test_forward_ray_passes_the_rounded_end_but_hits_nearer_the_axis(chem, height):
    cells, chem = _scene(chem)
    bodies = _bodies([EYE, (14, 5, 16)], facing=[0, 2]).continuous()
    bodies.pose[1, 1] = height
    cues = torch.tensor([[[1.0, 0, 0], [1.0, 0, 1]]]).expand(2, -1, -1)
    args = cells, bodies, chem, BodyConfig(), _bank(2), cues
    # The ray is 0.275 cells from the hemisphere center vertically. Its horizontal reach is about 0.217.
    bodies.pose[1, 2] = 0.30
    torch.testing.assert_close(camera_query(*args)[1][0, 1, 0], torch.tensor([1.0, 38, 0, 0]))
    bodies.pose[1, 2] = 0.15
    _, blocked = camera_query(*args)
    assert not blocked[0, :, 0].any()
    torch.testing.assert_close(blocked[0, 1, 1], torch.tensor([1.0, 10, height - 0.05, 0.15]))


def test_camera_respects_world_colors_moisture_and_filter_shapes(chem):
    cells, chem = _scene(chem)
    cells.moisture[FRUIT] = 255
    colors = chem.color.repeat(2, 1, 1)
    colors[1, chem.names.index("fruit")] = torch.tensor([0, 255, 0])
    chem = chem.replace(color=colors)
    bodies = _bodies([EYE])
    cells, bodies = tree_stack([(cells, bodies)] * 2)
    filters = _bank(1).expand(2, 1, 8, 5)
    features = camera_features(cells, bodies, chem, BodyConfig(), filters)
    assert features.shape == (2, 1, 96)
    forward = features.reshape(2, 3, 8, 4)[:, 1]
    torch.testing.assert_close(forward[:, :2, 0], torch.eye(2) * math.tanh(0.3))
    with pytest.raises(ValueError, match="camera filters"):
        camera_features(cells, bodies, chem, BodyConfig(), filters[:, 0])


def test_camera_query_preserves_features_and_uses_each_bodys_cues(chem):
    cells, chem = _scene(chem)
    bodies = _bodies([EYE, (43, 5, 16), EYE], facing=[0, 2, 0], alive=[True, True, False])
    cells, bodies = tree_stack([(cells, bodies)] * 2)
    cells.moisture[(1, *FRUIT)] = 255
    colors = chem.color.repeat(2, 1, 1)
    colors[1, chem.names.index("fruit")] = torch.tensor([4, 32, 64])
    chem = chem.replace(color=colors)
    pair = torch.tensor([[1.0, 0, 0], [0.0625, 0.5, 1]])
    cues = torch.stack([pair, pair.flip(0), pair]).expand(2, -1, -1, -1)
    filters = rng.normal(rng.key(98), (2, 3, 8, 5))
    filters[1].zero_()
    features, matches = camera_query(cells, bodies, chem, BodyConfig(), filters, cues)
    assert torch.equal(features, camera_features(cells, bodies, chem, BodyConfig(), filters))
    assert not features[1].any()
    assert matches.shape == (2, 3, 3, 2, 4) and matches.dtype == torch.float32
    assert not matches[:, 2].any()
    expected = torch.zeros(2, 2, 2, 4)
    expected[0, 0, 0] = expected[1, 0, 1] = torch.tensor([1, 38, 0, 0])
    expected[0, 1, 1] = expected[1, 1, 0] = torch.tensor([1, 1, 0, 0])
    assert torch.equal(matches[:, :2, 1], expected)


def test_camera_query_stops_at_occupied_and_nonempty_cells(chem):
    cells, chem = _scene(chem)
    cells.material[14, 5, 16] = chem.names.index("rock")
    bodies = _bodies([EYE, (14, 5, 16)])
    cues = torch.tensor([[[1.0, 0, 0], [0, 0, 1]], [[0, 0, 0], [0, 0, 0]]])
    args = cells, bodies, chem, BodyConfig(), _bank(2), cues
    assert not camera_query(*args)[1].any()
    cues[0, 1, 0] = 1
    assert camera_query(*args)[1][0, 1, 1].tolist() == [1, 10, 0, 0]
    cues[0, 1, 0] = 0
    bodies.alive[1] = False
    _, matches = camera_query(*args)
    assert not matches[..., 0, :].any()
    assert matches[0, 1, 1].tolist() == [1, 10, 0, 0]


def test_camera_query_uses_nearest_cell_then_center_then_row_order(chem):
    cells, chem = _scene(chem)
    bodies = _bodies([EYE])
    cues = torch.tensor([[[1.0, 0, 0], [0, 0, 0]]])
    args = cells, bodies, chem, BodyConfig(), _bank(1), cues
    for pos in ((10, 5, 14), (10, 5, 18), (7, 7, 10), (7, 3, 22)):
        cells.material[pos] = cells.material[FRUIT]
    _, matches = camera_query(*args)
    assert matches[0, :, 0].tolist() == [[1, 3, 2, -6], [1, 6, 0, -2], [1, 3, -2, 6]]
    cells.material[9, 5, 16] = cells.material[8, 8, 16] = cells.material[FRUIT]
    assert camera_query(*args)[1][0, 1, 0].tolist() == [1, 5, 0, 0]


def test_camera_query_uses_strict_channel_tolerance_and_checks_inputs(chem):
    cells, chem = _scene(chem)
    args = cells, _bodies([EYE]), chem, BodyConfig(), _bank(1)
    cues = torch.tensor([[[1.0, 0.039, 0.039], [1.0, 0.04, 0]]])
    _, matches = camera_query(*args, cues)
    assert matches[0, 1].tolist() == [[1, 38, 0, 0], [0, 0, 0, 0]]
    chem.color[chem.names.index("fruit")].zero_()
    assert not camera_query(*args, cues.zero_())[1].any()
    for invalid in (cues[0], cues.double()):
        with pytest.raises(ValueError, match="camera cues"):
            camera_query(*args, invalid)


def test_camera_follows_fractional_heading_and_eye_position(chem):
    cells, chem = _scene(chem)
    bodies = _bodies([EYE]).continuous()
    bodies.pose[0, 0] = 0.25
    bodies.pose[0, 6] = 0.4
    cues = torch.tensor([[[1.0, 0, 0], [0, 0, 0]]])
    _, matches = camera_query(cells, bodies, chem, BodyConfig(), _bank(1), cues)
    angle = math.pi * 0.2
    expected = torch.tensor([1, 37.75 * math.cos(angle), 0, -37.75 * math.sin(angle)])
    torch.testing.assert_close(matches[0, 0, 0], expected)
    assert not matches[0, 1:].any()
    view = _view(cells, bodies, chem)[0]
    assert view[0, 0].any() and not view[1:, 0].any()
    bodies.pose[0, 8] = -0.4
    _, centered = camera_query(cells, bodies, chem, BodyConfig(), _bank(1), cues)
    torch.testing.assert_close(centered[0, 1, 0], expected)
    assert not centered[0, 0].any()


@pytest.mark.slow
@pytest.mark.parametrize("continuous", [False, True])
def test_camera_cuda_matches_cpu_for_batched_views(chem, continuous):
    if not cuda_available():
        pytest.skip("needs a CUDA build and device")
    cells, _ = _scene(chem)
    cells.material[8, 3, 23] = chem.names.index("rock")
    cells.material[21, 7, 12] = chem.names.index("fruit")
    bodies = _bodies([EYE, (21, 6, 6), (3, 3, 4)], facing=[0, 1, 2], alive=[True, True, False])
    if continuous:
        bodies = bodies.continuous()
        bodies.pose[:, 0] = 0.125
        bodies.pose[:, 6] = -0.22
        bodies.pose[:, 7] = 0.1
    cells, bodies = tree_stack([(cells, bodies)] * 3)
    filters = rng.normal(rng.key(98), (3, 3, 8, 5))
    expected = camera_features(cells, bodies, chem, BodyConfig(), filters)
    colors = chem.color[[chem.names.index("fruit"), chem.names.index("rock")]].float()
    cues = (colors / colors.amax(-1, keepdim=True)).expand(3, 3, -1, -1)
    _, expected_matches = camera_query(cells, bodies, chem, BodyConfig(), filters, cues)
    assert expected_matches.any()
    cells, bodies = tree_map(lambda x: x.cuda(), (cells, bodies))
    args = cells, bodies, compile_catalog(device="cuda"), BodyConfig(), filters.cuda()
    actual = camera_features(*args)
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-5, atol=1e-6)
    features, matches = camera_query(*args, cues.cuda())
    assert torch.equal(features, actual)
    assert torch.equal(matches.cpu(), expected_matches)


def test_distant_food_can_drive_an_action_through_the_last_hidden_neuron(chem):
    cells, chem = _scene(chem)
    config = WorldConfig(grid=GRID, max_agents=1, physics_ticks=1)
    brain = GrowingBrain(matter_brain_config())
    state = init_world(config, chem, brain, rng.key(2), spawn_pos=[EYE], cells=cells)
    state.bodies.facing.zero_()
    genome = brain.init(rng.key(4), None, None)
    for name in ("camera_filters", "input_w", "layer_w", "w0", "conn_mask"):
        genome[name].zero_()
    genome["log_noise"].fill_(-torch.inf)
    genome["camera_filters"][0, 0] = 1
    genome["input_w"][0, 201 + 32] = 1
    genome["layer_w"][0, 255, 0] = 1
    genome["conn_mask"][64 + 1, 255] = genome["w0"][64 + 1, 255] = 1
    params = tile_genome(genome, 1)
    seen, _, logits, _ = advance_world(state, params, chem, brain, config)
    hidden = math.tanh(math.tanh(math.tanh(1)))
    assert seen.brain_carry["last_pre"][0, 255].item() == pytest.approx(hidden)
    weight = 1.0 - genome["log_decay"].exp().item()
    assert logits[0, 1].item() == pytest.approx(math.tanh(weight * hidden))
    assert logits.count_nonzero() == 1
    state.cells.material[FRUIT] = chem.names.index("air")
    _, _, empty, _ = advance_world(state, params, chem, brain, config)
    assert not empty.any()
