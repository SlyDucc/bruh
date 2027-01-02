"""Check visible flames without confusing material identity in inventory or meal feedback."""

import pytest
import torch
from _bodies_helpers import CFG, EAT, NEAR_AHEAD, _bodies, _cells, _logits, _rays

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.scenarios.world import act_step
from evolutionary_neural_networks.sim_adapter.agents import sense_all
from evolutionary_neural_networks.sim_adapter.agents.camera import camera_features, camera_query
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.sim_adapter.native import cuda_available
from evolutionary_neural_networks.tensors import tree_map

EYE = (3, 3, 3)
SITE = (4, 3, 3)


def _scene(chem, name="wood"):
    cells = _cells(chem)
    cells.material.fill_(chem.names.index("air"))
    cells.moisture.zero_()
    cells.material[SITE] = chem.names.index(name)
    bodies = _bodies([EYE])
    return cells, bodies


def _camera(cells, bodies, chem):
    filters = torch.eye(8, 5, device=bodies.pos.device)[None]
    return camera_features(cells, bodies, chem, CFG, filters, grid=True)


@pytest.mark.parametrize("continuous", [False, True])
def test_visible_flame_changes_rgb_and_grid_but_preserves_depth_and_material_senses(chem, continuous):
    cells, bodies = _scene(chem)
    if continuous:
        bodies = bodies.continuous()
    original = _camera(cells, bodies, chem)
    _, _, dry = sense_all(cells, bodies, chem, CFG)
    cells.burn[SITE] = 200
    bright = _camera(cells, bodies, chem)
    assert not torch.equal(original[..., :96], bright[..., :96])
    assert not torch.equal(original[..., 96:], bright[..., 96:])
    assert torch.equal(original[..., 99::4], bright[..., 99::4])
    cells.burn[SITE] = 1
    assert torch.equal(bright, _camera(cells, bodies, chem))
    spatial, _, aim = sense_all(cells, bodies, chem, CFG)
    assert torch.equal(aim, dry)
    assert torch.equal(aim, spatial[:, NEAR_AHEAD])
    torch.testing.assert_close(_rays(cells, bodies, chem, 6)[:, 13, :3], aim[:, :3])
    flame = torch.tensor([255, 120, 0]) / 255
    colors = torch.stack((dry[0, :3], 0.25 * dry[0, :3] + 0.75 * flame))
    cues = (colors / colors.amax(-1, keepdim=True))[None]
    _, hits = camera_query(cells, bodies, chem, CFG, torch.eye(8, 5)[None], cues, grid=True)
    assert not hits[..., 0, :].any()
    assert hits[..., 1, :].any()


def test_burning_fuel_hidden_by_rock_cannot_change_the_image(chem):
    cells, bodies = _scene(chem)
    cells.material[4] = chem.names.index("rock")
    cells.material[5] = chem.names.index("wood")
    normal = _camera(cells, bodies, chem)
    before = sense_all(cells, bodies, chem, CFG)
    cells.burn[5] = 95
    assert torch.equal(normal, _camera(cells, bodies, chem))
    torch.testing.assert_close(before, sense_all(cells, bodies, chem, CFG))


@pytest.mark.parametrize("held", [False, True])
def test_burning_item_keeps_material_color_in_the_hand_on_the_ground_and_after_a_bite(chem, held):
    cells, bodies = _scene(chem, "fruit")
    cells.material[:, EYE[1] - 1, :] = chem.names.index("soil")
    cells.burn[SITE] = 10
    if held:
        bodies.inv_has[0, 0] = True
        bodies.inv_mat[0, 0] = cells.material[SITE]
        bodies.inv_burn[0, 0] = cells.burn[SITE]
        cells.material[SITE] = chem.names.index("air")
        cells.burn[SITE] = 0
    _, scalar, aim = sense_all(cells, bodies, chem, CFG)
    samples = torch.zeros(1, 10)
    action = _logits([{}], [EAT])
    result = act_step(cells, bodies, action, chem, CFG, randomness.key(5), samples)
    assert result.food_eaten.item() > 0
    expected = scalar[0, 9:12] if held else aim[0, :3]
    torch.testing.assert_close(samples[0, :3], expected)
    torch.testing.assert_close(expected, chem.color[chem.names.index("fruit")].float() / 255)


def test_burning_camera_matches_cuda(chem):
    if not cuda_available():
        pytest.skip("needs a CUDA build and device")
    cells, bodies = _scene(chem)
    bodies = bodies.continuous()
    cells.burn[SITE] = 17
    cells.moisture[SITE] = 87
    cpu = _camera(cells, bodies, chem)
    gpu = _camera(*tree_map(lambda x: x.cuda(), (cells, bodies)), compile_catalog(device="cuda"))
    torch.testing.assert_close(cpu, gpu.cpu(), rtol=1e-5, atol=1e-6)
