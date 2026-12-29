"""Tests for limited vision occlusion, line of sight, and turning reveal."""

import math
from itertools import product
from pathlib import Path

import numpy as np
import pytest
import torch
from _bodies_helpers import CFG, FAR_BAND, NEAR_AHEAD, _bodies, _cells, _los_probe_scenes, _lv_sense, _lv_world, _mid

from evolutionary_neural_networks.sim_adapter import native
from evolutionary_neural_networks.sim_adapter.agents import los, sense_all
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.tensors import tree_stack, updated


@pytest.mark.parametrize("device", ["cpu", "cuda"] if native.cuda_available() else ["cpu"])
@pytest.mark.parametrize("facing", range(4))
def test_far_vision_separates_mirrored_fruit(device: str, facing: int) -> None:
    """A fruit one column off the center line must reveal its side without a wall behind it."""
    dx, dz = ((1, 0), (0, 1), (-1, 0), (0, -1))[facing]
    chem = compile_catalog(device=device)
    with torch.device(device):
        bodies = _bodies([(8, 8, 8)], facing=[facing])

    def read(offset):
        x = 8 + 5 * dx - offset * dz
        z = 8 + 5 * dz + offset * dx
        cells = _cells(chem, {(x, 8, z): "fruit"}, size=16)
        return sense_all(cells, bodies, chem, CFG)[0][0, 48:51, :3]

    sky = sense_all(_cells(chem, size=16), bodies, chem, CFG)[0][0, 48:51, :3]
    air = chem.color[_mid(chem, "air")].float() / 255
    fruit = chem.color[_mid(chem, "fruit")].float() / 255
    torch.testing.assert_close(sky, air.expand_as(sky))
    for offset in (-1, 0, 1):
        expected = sky.clone()
        expected[offset + 1] = fruit
        torch.testing.assert_close(read(offset), expected)


@pytest.mark.parametrize("device", ["cpu", "cuda"] if native.cuda_available() else ["cpu"])
def test_far_color_averages_visible_materials_except_air(device: str) -> None:
    """Air must not wash out two different colors, including a wet cell and a transparent cell."""
    chem = compile_catalog(device=device)
    with torch.device(device):
        bodies = _bodies([(7, 7, 7)])
    cells = _cells(chem, {(11, 7, 7): "glass", (12, 7, 7): "soil", (13, 7, 7): "fruit"}, size=16)
    cells.moisture[12, 7, 7] = 255
    cells.light[11, 7, 7] = 1
    pooled = sense_all(cells, bodies, chem, CFG)[0][0, 49]
    glass = chem.color[_mid(chem, "glass")].float() / 255
    wet_soil = chem.color[_mid(chem, "soil")].float() / 255 * 0.65
    torch.testing.assert_close(pooled[:3], (glass + wet_soil) / 2)
    # The soil blocks the fruit. Light still averages over the other eight visible cells.
    assert pooled[6].item() == pytest.approx(1 / 8)


def test_limited_vision_wall_occludes_fruit(chem: Chemistry) -> None:
    """A rock between eye and fruit hides visual channels only.

    Odor and sound set behind the rock pass through unchanged, a
    second body behind the rock loses presence, and the same body
    behind glass keeps it.
    """
    rock_wall = {(10, 3, 8): "rock", (11, 3, 8): "fruit"}
    absent = _lv_sense(chem, {(10, 3, 8): "rock"})
    occluded = _lv_sense(chem, rock_wall)
    far_idx = 40  # far block (bf,bu,br)=(1,1,1) holding both wall and fruit cells
    for ch in (0, 1, 2, 3, 4, 6):
        np.testing.assert_allclose(
            np.asarray(occluded[0][0, far_idx, ch]), np.asarray(absent[0][0, far_idx, ch]), atol=1e-6
        )
    glass_wall = _lv_sense(chem, {(10, 3, 8): "glass", (11, 3, 8): "fruit"})
    assert float(np.asarray(glass_wall[0][0, far_idx, 0])) != float(np.asarray(absent[0][0, far_idx, 0]))

    def with_signals(edits, bodies):
        cells = _lv_world(chem, edits)
        cells.odor[5, 1, 4] = 3.0
        cells.sound[5, 1, 4] = 3.0
        return np.asarray(sense_all(cells, bodies, chem, CFG)[0][0])

    one_body = _bodies([(8, 3, 8)], facing=[0])
    rock_sig = with_signals({(10, 3, 8): "rock", (11, 3, 8): "fruit"}, one_body)
    open_sig = with_signals({(11, 3, 8): "fruit"}, one_body)
    for ch in (7, 8):
        assert float(rock_sig[far_idx, ch]) != 0.0
        np.testing.assert_allclose(rock_sig[far_idx, ch], open_sig[far_idx, ch], atol=1e-6)
    two_bodies = _bodies([(8, 3, 8), (11, 3, 8)], facing=[0, 0])
    rock_pres = with_signals({(10, 3, 8): "rock"}, two_bodies)
    glass_pres = with_signals({(10, 3, 8): "glass"}, two_bodies)
    assert float(rock_pres[far_idx, 9]) == 0.0
    assert float(glass_pres[far_idx, 9]) != 0.0


def test_los_blocks_straight_ahead_blocker(chem: Chemistry) -> None:
    far_idx = 40  # far block (bf,bu,br)=(1,1,1) holding rock and fruit cells
    rock_only = _lv_sense(chem, {(9, 3, 8): "rock"})
    blocked = _lv_sense(chem, {(9, 3, 8): "rock", (10, 4, 8): "fruit"})
    for ch in (0, 1, 2, 3, 4, 6):
        np.testing.assert_allclose(
            np.asarray(blocked[0][0, far_idx, ch]), np.asarray(rock_only[0][0, far_idx, ch]), atol=1e-6
        )
    visible = _lv_sense(chem, {(10, 4, 8): "fruit"})
    air_only = _lv_sense(chem, {})
    assert float(np.asarray(visible[0][0, far_idx, 0])) != float(np.asarray(air_only[0][0, far_idx, 0]))


def test_los_blocks_corner_seam_leak(chem: Chemistry) -> None:
    far_idx = 41  # The target is one cell to the right.
    pair = {(9, 4, 8): "rock", (9, 3, 9): "rock"}
    # Fruit and rock are both opaque, so the same cells behind them contribute to the pool.
    pair_only = _lv_sense(chem, {**pair, (10, 4, 9): "rock"})
    sealed = _lv_sense(chem, {**pair, (10, 4, 9): "fruit"})
    for ch in (0, 1, 2, 3, 4, 6):
        np.testing.assert_allclose(
            np.asarray(sealed[0][0, far_idx, ch]), np.asarray(pair_only[0][0, far_idx, ch]), atol=1e-6
        )
    single_only = _lv_sense(chem, {(9, 4, 8): "rock"})
    single_open = _lv_sense(chem, {(9, 4, 8): "rock", (10, 4, 9): "fruit"})
    assert float(np.asarray(single_open[0][0, far_idx, 0])) != float(np.asarray(single_only[0][0, far_idx, 0]))
    wall = {(9, y, z): "rock" for y in range(2, 7) for z in range(4, 13)}
    fruits = {
        (10, 3, 8): "fruit",
        (10, 4, 8): "fruit",
        (10, 4, 9): "fruit",
        (10, 2, 9): "fruit",
        (11, 3, 8): "fruit",
        (11, 5, 10): "fruit",
        (11, 2, 6): "fruit",
        (12, 4, 11): "fruit",
    }
    wall_only = np.asarray(_lv_sense(chem, wall)[0][0])
    wall_fruit = np.asarray(_lv_sense(chem, {**wall, **fruits})[0][0])
    np.testing.assert_array_equal(wall_fruit, wall_only)


# 16 deltas: the shrunk set (every axis, sign, near and far cell, and
# diagonal class) plus the restored long rays (6, -4, 0) and (5, 4, 4)
# on the 12 cube that contains them.
_DELTAS = (
    (1, 0, 0),
    (2, 0, 0),
    (3, 0, 0),
    (-1, 0, 0),
    (-2, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 3, 0),
    (0, 0, 1),
    (0, 0, -1),
    (2, 1, 0),
    (2, -1, 1),
    (3, 2, -2),
    (-2, -2, -2),
    (6, -4, 0),
    (5, 4, 4),
)


def test_los_sees_floor_ahead_and_is_reversal_symmetric(chem: Chemistry) -> None:
    """The floor ahead stays visible and sight lines reverse on sampled deltas.

    The sampled deltas cover every axis, sign, near and far cells, diagonals, and blocker cases.
    """
    on_floor = _lv_sense(chem, {})
    no_floor = _lv_sense(chem, {(9, 2, 8): "air", (9, 2, 9): "air", (9, 2, 7): "air"})
    for idx in (19, 20, 18):
        assert float(np.asarray(on_floor[0][0, idx, 0])) != float(np.asarray(no_floor[0][0, idx, 0]))
    mismatches = []
    for delta in _DELTAS:
        steps = max(abs(d) for d in delta)
        blocker = None
        if steps > 1:
            blocker = tuple(
                int(math.copysign(math.floor(abs(delta[c]) / steps + 0.5), delta[c])) if delta[c] else 0
                for c in range(3)
            )
        forward, reversed_seen = _los_probe_scenes(chem, delta, blocker)
        if forward != reversed_seen:
            mismatches.append((delta, blocker))
    assert mismatches == []


def test_limited_vision_transparency_threshold_reads_chem(chem: Chemistry) -> None:
    glass_id = chem.names.index("glass")
    rock_id = chem.names.index("rock")
    fruit_world = {(11, 3, 8): "fruit"}
    chem_glass_opaque = chem.replace(transparency=updated(chem.transparency, glass_id, 0.25))
    blocked = _lv_sense(chem_glass_opaque, {(10, 3, 8): "glass", **fruit_world})
    absent = _lv_sense(chem_glass_opaque, {(10, 3, 8): "glass"})
    np.testing.assert_allclose(np.asarray(blocked[0][0, 40, 0]), np.asarray(absent[0][0, 40, 0]), atol=1e-6)
    chem_rock_clear = chem.replace(transparency=updated(chem.transparency, rock_id, 0.9))
    through = _lv_sense(chem_rock_clear, {(10, 3, 8): "rock", **fruit_world})
    absent_rock = _lv_sense(chem_rock_clear, {(10, 3, 8): "rock"})
    assert float(np.asarray(through[0][0, 40, 0])) != float(np.asarray(absent_rock[0][0, 40, 0]))


def test_limited_vision_behind_and_touch(chem: Chemistry) -> None:
    cells = _lv_world(chem, {(7, 3, 8): "fruit", (6, 3, 8): "fruit"})
    cells.temp[7, 3, 8] = 60.0
    cells.odor[3, 1, 4] = 3.0
    bodies = _bodies([(8, 3, 8), (7, 3, 8)], facing=[0, 0])
    spatial = np.asarray(sense_all(cells, bodies, chem, CFG)[0][0])
    behind_touch = spatial[4]  # near (f,u,r)=(1,4,4): fruit df=-1
    for ch in (0, 1, 2, 3, 4, 6):
        assert behind_touch[ch] == 0.0
    assert behind_touch[5] != 0.0  # temperature stays (touch neighbor)
    assert spatial[4, 9] == 1.0  # presence of second body at touch cell (f,u,r)=(1,4,4)
    behind_far = spatial[27]  # far block (0,0,0) holds the df=-2 fruit cell
    assert behind_far[0] == 0.0 and behind_far[5] == 0.0 and behind_far[9] == 0.0
    assert spatial[31, 7] != 0.0  # odor at far block (0,1,1) is unmasked


def test_limited_vision_aim_always_visible(chem: Chemistry) -> None:
    edits = {(9, 3, 8): "fruit", (9, 4, 8): "rock", (9, 2, 8): "rock", (9, 3, 7): "rock", (9, 3, 9): "rock"}
    _spatial, _scalar, aim = _lv_sense(chem, edits)
    fruit_rgb = np.asarray(chem.color[chem.names.index("fruit")], dtype=np.float32) / 255.0
    np.testing.assert_allclose(np.asarray(aim[0, :3]), fruit_rgb, atol=1e-6)


def test_senses_names_no_material(chem: Chemistry) -> None:
    repo_root = Path(__file__).resolve().parents[4]
    source = (repo_root / "src/evolutionary_neural_networks/sim_adapter/agents/senses.py").read_text()
    for name in chem.names:
        assert f'"{name}"' not in source
        assert f"'{name}'" not in source


def _sense_at(chem: Chemistry, edits, facing: int):
    """Return the first body spatial sense at one facing, with no world steps."""
    bodies = _bodies([(8, 3, 8)], facing=[facing])
    return np.asarray(_lv_sense(chem, edits, bodies=bodies)[0][0])


def test_turn_reveals_cell_directly_behind(chem: Chemistry) -> None:
    """Fruit behind hides at facing 0 and reads ahead at facing 2.

    The encoder is called at each facing
    directly, with no world steps. Turning itself is covered by
    test_bodies_actions.py::test_turn_and_side_move.
    """
    edits = {(7, 3, 8): "fruit"}
    behind = 4  # near (f, u, r) = (1, 4, 4), the touch cell behind the eye
    before = _sense_at(chem, edits, 0)
    for ch in (0, 1, 2, 3, 4, 6):
        assert before[behind, ch] == 0.0
    after = _sense_at(chem, edits, 2)
    fruit_red = float(chem.color[_mid(chem, "fruit"), 0]) / 255.0
    assert float(after[NEAR_AHEAD, 0]) == pytest.approx(fruit_red, abs=1e-6)


def test_turn_toward_side_behind_cell_reveals_it(chem: Chemistry) -> None:
    edits = {(7, 3, 9): "fruit"}
    behind_side = 5  # near (f, u, r) = (1, 4, 5): one back and one right
    ahead_side = 23  # near (f, u, r) = (3, 4, 5) at facing 1
    before = _sense_at(chem, edits, 0)
    for ch in (0, 1, 2, 3, 4, 6):
        assert before[behind_side, ch] == 0.0
    after = _sense_at(chem, edits, 1)
    fruit_red = float(chem.color[_mid(chem, "fruit"), 0]) / 255.0
    assert float(after[ahead_side, 0]) == pytest.approx(fruit_red, abs=1e-6)


def test_viewer_visibility_matches_native_near_patch(chem):
    """The viewer's unpooled sight mask should agree with the light that reaches a body."""
    cells = _cells(chem, size=16)
    bodies = _bodies([(6, 6, 6)])
    cells.light.fill_(1)
    for obstacles in ([], [(7, 6, 6)], [(7, 6, 6), (6, 7, 6)], [(7, 6, 6), (6, 7, 6), (6, 6, 7)]):
        for coord in obstacles:
            cells.material[coord] = _mid(chem, "rock")
        patch = cells.material[4:13, 2:11, 2:11]
        see = (chem.transparency[patch.long()] > 0.25).flatten()
        see[los.EYE_FLAT] = True
        visible = los.los_visible(see)
        assert not visible[:2].any()
        assert visible[2, 4, 4]
        near = sense_all(cells, bodies, chem, CFG)[0][0, :27, 6] > 0
        assert torch.equal(visible[1:4, 3:6, 3:6].flatten(), near)


def test_viewer_mask_matches_every_native_pooled_cell(chem):
    """Isolate each lateral column and check its visible contributions to all three bands."""
    cells = _cells(chem, size=16)
    patch = cells.material[4:13, 2:11, 2:11]
    blockers = torch.rand(patch.shape, generator=torch.Generator().manual_seed(17)) < 0.2
    patch[blockers] = _mid(chem, "rock")
    see = (chem.transparency[patch.long()] > 0.25).flatten()
    see[los.EYE_FLAT] = True
    visible = los.los_visible(see)
    offsets = list(product(range(3), range(3), range(9)))
    batch = tree_stack([cells] * len(offsets))
    lights = batch.light[:, 4:13, 2:11, 2:11]
    expected = torch.zeros(len(offsets), 3, 3, 3, dtype=torch.bool)
    for offset, (f, u, r) in enumerate(offsets):
        lights[offset, f::3, u::3, r] = 1.0
        expected[offset, :, :, FAR_BAND[r]] = visible[f::3, u::3, r]
    bodies = tree_stack([_bodies([(6, 6, 6)])] * len(offsets))
    pooled = sense_all(batch, bodies, chem, CFG)[0][:, 0, 27:, 6]
    assert torch.equal(expected.flatten(1), pooled > 0)
