"""Check the texture shared by the viewer and spatial camera independently of the catalog color."""

import base64
import math

import numpy as np
import pytest
import torch
from _bodies_helpers import _bodies

from evolutionary_neural_networks.sim_adapter._buffers import Buffers
from evolutionary_neural_networks.sim_adapter.agents import BodyConfig
from evolutionary_neural_networks.sim_adapter.agents.camera import camera_features, camera_query
from evolutionary_neural_networks.sim_adapter.agents.textures import NEUTRAL, SIDE, atlas
from evolutionary_neural_networks.sim_adapter.cells import Config, initial_cells
from evolutionary_neural_networks.viewer.render import palette_info

EYE = (4, 4, 4)


def _scene(chem):
    cells = initial_cells(Config(12, 10, 10), chem)
    cells.material.fill_(chem.names.index("air"))
    cells.moisture.zero_()
    return cells, chem.replace(color=torch.full_like(chem.color, NEUTRAL))


def _faces(chem):
    data = palette_info(chem)["textures"]
    assert data["side"] == SIDE and data["neutral"] == NEUTRAL
    raw = base64.b64decode(data["data"], validate=True)
    return np.frombuffer(raw, np.uint8).reshape(len(chem.names), SIDE, SIDE)


def test_texture_is_independent_of_palette_color_and_reorders_with_names(chem):
    faces = _faces(chem)
    np.testing.assert_array_equal(_faces(chem.replace(color=chem.color.flip(0))), faces)
    np.testing.assert_array_equal(atlas(chem.names[::-1]), faces[::-1])
    assert len({tile.tobytes() for tile in faces}) == len(chem.names)
    assert np.all(atlas(("air", "new material")) == NEUTRAL)
    assert np.all(np.ptp(faces[~chem.empty.numpy()], axis=(1, 2)) > 0)


def test_equal_color_walls_change_the_grid_but_keep_filter_peaks_depth_and_cues(chem):
    cells, chem = _scene(chem)
    bodies = _bodies([EYE]).continuous()
    filters = torch.ones(1, 8, 5)
    cues = torch.ones(1, 2, 3)
    args = cells, bodies, chem, BodyConfig(), filters
    cells.material[6] = chem.names.index("brick")
    flat, expected = camera_query(*args, cues, grid=True, textures=False)
    assert expected.any() and not flat[:, 98::4].any()
    rows = []
    for name in ("brick", "rock"):
        cells.material[6] = chem.names.index(name)
        textured, matches = camera_query(*args, cues, grid=True)
        assert torch.equal(matches, expected)
        assert torch.equal(textured, camera_features(*args, grid=True))
        assert torch.equal(textured[:, :96], flat[:, :96])
        assert torch.equal(textured[:, 99::4], flat[:, 99::4])
        assert textured[:, 98::4].max() > 0
        rows.append(textured[:, 96:].reshape(8, 8, 4))
    assert (rows[0] != rows[1]).any(dim=(0, 1)).tolist() == [True, True, True, False]


@pytest.mark.parametrize("facing", range(4))
def test_side_texels_follow_world_axes_and_fractional_eye_offsets(chem, monkeypatch, facing):
    cells, chem = _scene(chem)
    bodies = _bodies([EYE], facing=[facing]).continuous()
    bodies.pose[0, :3] = torch.tensor([0.16, 0.22, -0.18])
    cells.material.fill_(chem.names.index("wood"))
    cells.material[EYE] = chem.names.index("air")
    pixels = _read_pixels(monkeypatch, cells, bodies, chem)
    wood = _faces(chem)[chem.names.index("wood")]
    # Straight ahead, the horizontal coordinate is world z on an x face and world x on a z face.
    column = int(SIDE * (0.5 - 0.18 if facing % 2 == 0 else 0.5 + 0.16))
    assert pixels[64, 64, :3].tolist() == [wood[int(SIDE * (0.5 - 0.22)), column]] * 3
    # The first and last pixel centers fall half a ray short of vertical.
    for row, height in ((0, 0.5 - 0.22), (128, 0.5 + 0.22)):
        shift = height * math.tan(math.pi / (2 * 129))
        x = 0.5 + 0.16 + shift * (1, 0, -1, 0)[facing]
        z = 0.5 - 0.18 + shift * (0, 1, 0, -1)[facing]
        assert pixels[row, 64, :3].tolist() == [wood[int(SIDE * z), int(SIDE * x)]] * 3


def _read_pixels(monkeypatch, cells, bodies, chem):
    captured = {}
    output = Buffers.output

    def keep(self, name, shape, dtype):
        result = output(self, name, shape, dtype)
        captured[name] = result
        return result

    monkeypatch.setattr(Buffers, "output", keep)
    camera_features(cells, bodies, chem, BodyConfig(), torch.zeros(1, 8, 5), grid=True)
    return captured["camera pixels"][0]


def test_camera_blurs_distant_patterns_and_preserves_wet_surfaces(chem, monkeypatch):
    cells, chem = _scene(chem)
    bodies = _bodies([EYE])
    material = chem.names.index("brick")
    cells.material[10] = material
    cells.moisture[10] = 255
    pixels = _read_pixels(monkeypatch, cells, bodies, chem)
    # At 5.5 cells the middle ray samples a 2 × 2 area of the 16 × 16 surface.
    tone = _faces(chem)[material, 8:10, 8:10].mean().round()
    assert pixels[64, 64, :3].tolist() == [int(tone * 0.65 + 0.5)] * 3


def test_hidden_material_and_another_body_cannot_supply_surface_patterns(chem):
    cells, chem = _scene(chem)
    bodies = _bodies([EYE, (5, 4, 4)])
    args = cells, bodies, chem, BodyConfig(), torch.zeros(2, 8, 5)
    cells.material[5, 4, 4] = chem.names.index("brick")
    masked = camera_features(*args, grid=True)
    assert torch.equal(masked[0], camera_features(*args, grid=True, textures=False)[0])
    cells.material[5, 4, 4] = chem.names.index("rock")
    assert torch.equal(masked[0], camera_features(*args, grid=True)[0])
    bodies.alive[1] = False
    exposed = camera_features(*args, grid=True)
    assert not exposed[1].any()
    assert exposed[0, 98::4].any()
