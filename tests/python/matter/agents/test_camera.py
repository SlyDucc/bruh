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
from evolutionary_neural_networks.sim_adapter.agents.camera import camera_features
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
    bodies.facing[0] = 3
    assert not _view(cells, bodies, chem).any()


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


@pytest.mark.slow
def test_camera_cuda_matches_cpu_for_batched_views(chem):
    if not cuda_available():
        pytest.skip("needs a CUDA build and device")
    cells, _ = _scene(chem)
    cells.material[8, 3, 23] = chem.names.index("rock")
    cells.material[21, 7, 12] = chem.names.index("fruit")
    bodies = _bodies([EYE, (21, 6, 6), (3, 3, 4)], facing=[0, 1, 2], alive=[True, True, False])
    cells, bodies = tree_stack([(cells, bodies)] * 3)
    filters = rng.normal(rng.key(98), (3, 3, 8, 5))
    expected = camera_features(cells, bodies, chem, BodyConfig(), filters)
    cells, bodies = tree_map(lambda x: x.cuda(), (cells, bodies))
    actual = camera_features(cells, bodies, compile_catalog(device="cuda"), BodyConfig(), filters.cuda())
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-5, atol=1e-6)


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
