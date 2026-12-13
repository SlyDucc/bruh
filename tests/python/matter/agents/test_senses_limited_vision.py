"""Tests for limited vision occlusion, line of sight, and turning reveal."""

import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _senses_helpers import CFG, NEAR_AHEAD, _bodies, _los_probe_scenes, _lv_sense, _lv_world, _mid

from evolutionary_neural_networks.matter.agents.senses import sense_all
from evolutionary_neural_networks.matter.chemistry import Chemistry

pytestmark = pytest.mark.xdist_group("passes")

CATALOG_DIR = Path(__file__).resolve().parents[4] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"


@pytest.fixture(scope="module")
def sense_los(chem: Chemistry):
    """Return sense_all jitted once for the 12-cube LOS scenes (containing grid, round 3 S1)."""
    return jax.jit(lambda c, b: sense_all(c, b, chem, CFG))


def test_limited_vision_wall_occludes_fruit(chem: Chemistry, canonical_pass_jits) -> None:
    """A rock between eye and fruit hides visual channels only.

    Odor and sound set behind the rock pass through unchanged, a
    second body behind the rock loses presence, and the same body
    behind glass keeps it.
    """
    rock_wall = {(10, 3, 8): "rock", (11, 3, 8): "fruit"}
    absent = _lv_sense(chem, {(10, 3, 8): "rock"}, runner=canonical_pass_jits["sense_all"])
    occluded = _lv_sense(chem, rock_wall, runner=canonical_pass_jits["sense_all"])
    far_idx = 40  # far block (bf,bu,br)=(1,1,1) holding both wall and fruit cells
    for ch in (0, 1, 2, 3, 4, 6):
        np.testing.assert_allclose(
            np.asarray(occluded[0][0, far_idx, ch]), np.asarray(absent[0][0, far_idx, ch]), atol=1e-6
        )
    glass_wall = _lv_sense(chem, {(10, 3, 8): "glass", (11, 3, 8): "fruit"}, runner=canonical_pass_jits["sense_all"])
    assert float(np.asarray(glass_wall[0][0, far_idx, 0])) != float(np.asarray(absent[0][0, far_idx, 0]))

    def with_signals(edits, bodies):
        """Sense with real odor and sound set in the coarse cell behind the wall."""
        cells = _lv_world(chem, edits)
        cells = cells.replace(
            odor=cells.odor.at[5, 1, 4].set(jnp.bfloat16(3.0)),
            sound=cells.sound.at[5, 1, 4].set(jnp.bfloat16(3.0)),
        )
        return np.asarray(canonical_pass_jits["sense_all"](cells, bodies)[0][0])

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


def test_los_blocks_straight_ahead_blocker(chem: Chemistry, canonical_pass_jits) -> None:
    """Rock at delta (1,0,0) occludes the fruit at delta (2,1,0)."""
    far_idx = 40  # far block (bf,bu,br)=(1,1,1) holding rock and fruit cells
    rock_only = _lv_sense(chem, {(9, 3, 8): "rock"}, runner=canonical_pass_jits["sense_all"])
    blocked = _lv_sense(chem, {(9, 3, 8): "rock", (10, 4, 8): "fruit"}, runner=canonical_pass_jits["sense_all"])
    for ch in (0, 1, 2, 3, 4, 6):
        np.testing.assert_allclose(
            np.asarray(blocked[0][0, far_idx, ch]), np.asarray(rock_only[0][0, far_idx, ch]), atol=1e-6
        )
    visible = _lv_sense(chem, {(10, 4, 8): "fruit"}, runner=canonical_pass_jits["sense_all"])
    air_only = _lv_sense(chem, {}, runner=canonical_pass_jits["sense_all"])
    assert float(np.asarray(visible[0][0, far_idx, 0])) != float(np.asarray(air_only[0][0, far_idx, 0]))


def test_los_blocks_corner_seam_leak(chem: Chemistry, canonical_pass_jits) -> None:
    """Diagonal rock pair seals the corner seam; a baffle wall hides all behind it."""
    far_idx = 40  # far block (bf,bu,br)=(1,1,1) holding rocks and fruit cells
    pair = {(9, 4, 8): "rock", (9, 3, 9): "rock"}
    # Baseline seals the fruit cell with opaque rock instead of air: fruit is
    # itself opaque, so an air baseline would let pooled cells behind the
    # fruit cell show through and change the block for a second reason.
    pair_only = _lv_sense(chem, {**pair, (10, 4, 9): "rock"}, runner=canonical_pass_jits["sense_all"])
    sealed = _lv_sense(chem, {**pair, (10, 4, 9): "fruit"}, runner=canonical_pass_jits["sense_all"])
    for ch in (0, 1, 2, 3, 4, 6):
        np.testing.assert_allclose(
            np.asarray(sealed[0][0, far_idx, ch]), np.asarray(pair_only[0][0, far_idx, ch]), atol=1e-6
        )
    single_only = _lv_sense(chem, {(9, 4, 8): "rock"}, runner=canonical_pass_jits["sense_all"])
    single_open = _lv_sense(chem, {(9, 4, 8): "rock", (10, 4, 9): "fruit"}, runner=canonical_pass_jits["sense_all"])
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
    wall_only = np.asarray(_lv_sense(chem, wall, runner=canonical_pass_jits["sense_all"])[0][0])
    wall_fruit = np.asarray(_lv_sense(chem, {**wall, **fruits}, runner=canonical_pass_jits["sense_all"])[0][0])
    np.testing.assert_array_equal(wall_fruit, wall_only)


# 16 deltas: the shrunk set (every axis, sign, near and far cell, and
# diagonal class) plus the restored long rays (6, -4, 0) and (5, 4, 4)
# on the 12 cube that contains them (mail 372 item 9).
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


def test_los_sees_floor_ahead_and_is_reversal_symmetric(chem: Chemistry, canonical_pass_jits, sense_los) -> None:
    """Floor ahead stays visible over the stance cell; LOS reverses on sampled deltas.

    Shrunk per mail 344: the full 729-delta sweep ran thousands of
    single sense calls. A representative handful covers every axis,
    sign, near and far cells, diagonals, and blocker cases; the LOS
    tables themselves are covered exactly by the reference tests in
    test_senses.py.
    """
    on_floor = _lv_sense(chem, {}, runner=canonical_pass_jits["sense_all"])
    no_floor = _lv_sense(
        chem, {(9, 2, 8): "air", (9, 2, 9): "air", (9, 2, 7): "air"}, runner=canonical_pass_jits["sense_all"]
    )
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
        forward, reversed_seen = _los_probe_scenes(chem, delta, blocker, runner=sense_los)
        if forward != reversed_seen:
            mismatches.append((delta, blocker))
    assert mismatches == []


def test_limited_vision_transparency_threshold_reads_chem(chem: Chemistry) -> None:
    """Visibility follows chem.transparency values, not material identity."""
    glass_id = chem.names.index("glass")
    rock_id = chem.names.index("rock")
    fruit_world = {(11, 3, 8): "fruit"}
    chem_glass_opaque = chem.replace(transparency=chem.transparency.at[glass_id].set(0.0))
    blocked = _lv_sense(
        chem, {(10, 3, 8): "glass", **fruit_world}, runner=jax.jit(lambda c, b: sense_all(c, b, chem_glass_opaque, CFG))
    )
    absent = _lv_sense(
        chem, {(10, 3, 8): "glass"}, runner=jax.jit(lambda c, b: sense_all(c, b, chem_glass_opaque, CFG))
    )
    np.testing.assert_allclose(np.asarray(blocked[0][0, 40, 0]), np.asarray(absent[0][0, 40, 0]), atol=1e-6)
    chem_rock_clear = chem.replace(transparency=chem.transparency.at[rock_id].set(0.9))
    through = _lv_sense(
        chem, {(10, 3, 8): "rock", **fruit_world}, runner=jax.jit(lambda c, b: sense_all(c, b, chem_rock_clear, CFG))
    )
    absent_rock = _lv_sense(
        chem, {(10, 3, 8): "rock"}, runner=jax.jit(lambda c, b: sense_all(c, b, chem_rock_clear, CFG))
    )
    assert float(np.asarray(through[0][0, 40, 0])) != float(np.asarray(absent_rock[0][0, 40, 0]))


def test_limited_vision_behind_and_touch(chem: Chemistry, canonical_pass_jits) -> None:
    """Behind cells lose visual channels; touch neighbors keep temp/presence."""
    cells = _lv_world(chem, {(7, 3, 8): "fruit", (6, 3, 8): "fruit"})
    cells = cells.replace(
        temp=cells.temp.at[7, 3, 8].set(jnp.bfloat16(60.0)),
        odor=cells.odor.at[3, 1, 4].set(jnp.bfloat16(3.0)),
    )
    bodies = _bodies([(8, 3, 8), (7, 3, 8)], facing=[0, 0])
    spatial = np.asarray(canonical_pass_jits["sense_all"](cells, bodies)[0][0])
    behind_touch = spatial[4]  # near (f,u,r)=(1,4,4): fruit df=-1
    for ch in (0, 1, 2, 3, 4, 6):
        assert behind_touch[ch] == 0.0
    assert behind_touch[5] != 0.0  # temperature stays (touch neighbor)
    assert spatial[4, 9] == 1.0  # presence of second body at touch cell (f,u,r)=(1,4,4)
    behind_far = spatial[27]  # far block (0,0,0) holds the df=-2 fruit cell
    assert behind_far[0] == 0.0 and behind_far[5] == 0.0 and behind_far[9] == 0.0
    assert spatial[31, 7] != 0.0  # odor at far block (0,1,1) is unmasked


def test_limited_vision_aim_always_visible(chem: Chemistry, canonical_pass_jits) -> None:
    """The aim cell reads fruit color even when ringed by opaque cells."""
    edits = {(9, 3, 8): "fruit", (9, 4, 8): "rock", (9, 2, 8): "rock", (9, 3, 7): "rock", (9, 3, 9): "rock"}
    _spatial, _scalar, aim = _lv_sense(chem, edits, runner=canonical_pass_jits["sense_all"])
    fruit_rgb = np.asarray(chem.color[chem.names.index("fruit")], dtype=np.float32) / 255.0
    np.testing.assert_allclose(np.asarray(aim[0, :3]), fruit_rgb, atol=1e-6)


def test_senses_names_no_material(chem: Chemistry) -> None:
    """agents/senses.py contains no quoted catalog material name."""
    repo_root = Path(__file__).resolve().parents[4]
    source = (repo_root / "src/evolutionary_neural_networks/matter/agents/senses.py").read_text()
    for name in chem.names:
        assert f'"{name}"' not in source
        assert f"'{name}'" not in source


def _sense_at(chem: Chemistry, edits, facing: int, runner):
    """Return the first body spatial sense at one facing, with no world steps."""
    bodies = _bodies([(8, 3, 8)], facing=[facing])
    return np.asarray(_lv_sense(chem, edits, bodies=bodies, runner=runner)[0][0])


def test_turn_reveals_cell_directly_behind(chem: Chemistry, canonical_pass_jits) -> None:
    """Fruit behind hides at facing 0 and reads ahead at facing 2.

    Shrunk per mail 344: the encoder is called at each facing
    directly, with no world steps. Turning itself is covered by
    test_bodies_actions.py::test_turn_and_side_move.
    """
    edits = {(7, 3, 8): "fruit"}
    behind = 4  # near (f, u, r) = (1, 4, 4), the touch cell behind the eye
    before = _sense_at(chem, edits, 0, canonical_pass_jits["sense_all"])
    for ch in (0, 1, 2, 3, 4, 6):
        assert before[behind, ch] == 0.0
    after = _sense_at(chem, edits, 2, canonical_pass_jits["sense_all"])
    fruit_red = float(chem.color[_mid(chem, "fruit"), 0]) / 255.0
    assert float(after[NEAR_AHEAD, 0]) == pytest.approx(fruit_red, abs=1e-6)


def test_turn_toward_side_behind_cell_reveals_it(chem: Chemistry, canonical_pass_jits) -> None:
    """Fruit behind and to the side hides at facing 0 and reveals at facing 1."""
    edits = {(7, 3, 9): "fruit"}
    behind_side = 5  # near (f, u, r) = (1, 4, 5): one back and one right
    ahead_side = 23  # near (f, u, r) = (3, 4, 5) at facing 1
    before = _sense_at(chem, edits, 0, canonical_pass_jits["sense_all"])
    for ch in (0, 1, 2, 3, 4, 6):
        assert before[behind_side, ch] == 0.0
    after = _sense_at(chem, edits, 1, canonical_pass_jits["sense_all"])
    fruit_red = float(chem.color[_mid(chem, "fruit"), 0]) / 255.0
    assert float(after[ahead_side, 0]) == pytest.approx(fruit_red, abs=1e-6)
