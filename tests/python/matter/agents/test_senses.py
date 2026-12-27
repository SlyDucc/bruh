"""Check the near patch, far pooling and body scalars in the native observations."""

import numpy as np
import pytest
import torch
from _bodies_helpers import CFG, NEAR_AHEAD, NEAR_CENTER, _bodies, _cells, _mid, _rays

from evolutionary_neural_networks.sim_adapter.agents import BodyConfig, material_features, sense_all
from evolutionary_neural_networks.sim_adapter.cells import Config, initial_cells
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry
from evolutionary_neural_networks.tensors import tree_stack


def test_shapes_bounds_and_dead_zero(chem: Chemistry) -> None:
    cells = _cells(chem, size=8)
    bodies = _bodies([(1, 2, 2), (2, 2, 2)], alive=[True, False])
    spatial, scalar, aim = sense_all(cells, bodies, chem, CFG)
    assert spatial.shape == (2, 54, 10)
    assert scalar.shape == (2, 16)
    assert aim.shape == (2, 10)
    for arr in (spatial, scalar, aim):
        assert arr.dtype == torch.float32
        assert bool(torch.all(torch.isfinite(arr)))
    live = spatial[0]
    assert bool(torch.all((live[:, 0:3] >= 0.0) & (live[:, 0:3] <= 1.0 + 1e-6)))
    assert bool(torch.all((live[:, 3] >= 0.0) & (live[:, 3] <= 1.0 + 1e-6)))
    assert bool(torch.all((live[:, 9] >= 0.0) & (live[:, 9] <= 1.0)))
    assert float(scalar[0, 15]) == 1.0
    assert bool(torch.all(spatial[1] == 0.0))
    assert bool(torch.all(scalar[1] == 0.0))
    assert bool(torch.all(aim[1] == 0.0))


def test_facing_rotation_invariance(chem: Chemistry) -> None:
    """Keep the shell out of view so the only object in the patch is the fruit two cells ahead."""
    forward = ((1, 0), (0, 1), (-1, 0), (0, -1))
    spatials = []
    aims = []
    for facing in range(4):
        obj = (7 + 2 * forward[facing][0], 7, 7 + 2 * forward[facing][1])
        cells = _cells(chem, {obj: "fruit"}, size=16)
        bodies = _bodies([(7, 7, 7)], facing=[facing])
        spatial, _, aim = sense_all(cells, bodies, chem, CFG)
        spatials.append(spatial[0])
        aims.append(aim[0])
    for facing in range(1, 4):
        assert torch.equal(spatials[0], spatials[facing])
        assert torch.equal(aims[0], aims[facing])


def test_near_and_far_pooling(chem: Chemistry) -> None:
    bodies = _bodies([(2, 4, 4)], facing=[0])
    base, _, _ = sense_all(_cells(chem), bodies, chem, CFG)
    near_cell, _, _ = sense_all(_cells(chem, {(3, 4, 4): "fruit"}), bodies, chem, CFG)
    fruit_red = float(chem.color[_mid(chem, "fruit"), 0]) / 255.0
    assert float(near_cell[0, NEAR_AHEAD, 0]) == pytest.approx(fruit_red, abs=1e-6)
    assert not torch.equal(base[0, :27], near_cell[0, :27])
    far_cell, _, _ = sense_all(_cells(chem, {(7, 4, 4): "fruit"}), bodies, chem, CFG)
    assert torch.equal(base[0, :27], far_cell[0, :27])
    assert not torch.equal(base[0, 27:], far_cell[0, 27:])
    assert float(far_cell[0, 27 + NEAR_AHEAD, 0]) != float(base[0, 27 + NEAR_AHEAD, 0])


def test_own_body_masking(chem: Chemistry) -> None:
    bodies = _bodies([(3, 4, 4), (4, 4, 4)], facing=[0, 0])
    spatial, _, aim = sense_all(_cells(chem), bodies, chem, CFG)
    assert float(spatial[0, NEAR_CENTER, 9]) == 0.0
    assert float(spatial[0, NEAR_AHEAD, 9]) == 1.0
    assert float(aim[0, 9]) == 1.0
    assert float(spatial[1, NEAR_CENTER, 9]) == 0.0


def test_inventory_scalar(chem: Chemistry) -> None:
    fruit = _mid(chem, "fruit")
    cells = _cells(chem)
    carrying = _bodies([(3, 4, 4)], inv=[(fruit, 25.0, 0, 0, True)])
    empty = _bodies([(3, 4, 4)])
    _, scalar_carry, _ = sense_all(cells, carrying, chem, CFG)
    _, scalar_empty, _ = sense_all(cells, empty, chem, CFG)
    assert float(scalar_carry[0, 8]) == 1.0
    assert float(scalar_empty[0, 8]) == 0.0
    assert bool(torch.all(scalar_empty[0, 9:15] == 0.0))
    assert not torch.equal(scalar_carry[0, 8:15], scalar_empty[0, 8:15])
    fruit_red = float(chem.color[fruit, 0]) / 255.0
    assert float(scalar_carry[0, 9]) == pytest.approx(fruit_red, abs=1e-6)


def test_scalar_fill_frac_and_top_slot_carried(chem: Chemistry) -> None:
    bodies = _bodies([(2, 2, 2)], slots=3)
    bodies.inv_mat[0, :2] = torch.tensor([_mid(chem, "sand"), _mid(chem, "seed")])
    bodies.inv_temp[0, :2] = torch.tensor([20.0, 30.0])
    bodies.inv_has[0, :2] = True
    _, scalar, _ = sense_all(_cells(chem), bodies, chem, BodyConfig(inventory_size=3))
    assert float(scalar[0, 8]) == pytest.approx(2.0 / 3.0)
    seed_id = _mid(chem, "seed")
    expected = np.concatenate(
        [
            np.asarray(chem.color[seed_id], dtype=np.float32) / 255.0,
            [float(chem.state[seed_id]) / 3.0, np.log1p(float(chem.density[seed_id])) * 0.1, np.tanh(0.1)],
        ]
    )
    np.testing.assert_allclose(np.asarray(scalar[0, 9:15]), expected, atol=1e-5)


def test_batch_matches_separate_readings(chem: Chemistry) -> None:
    """Check world and body axes independently with nonuniform material, light and coarse fields."""
    rng = np.random.default_rng(1234)
    grid = Config(8, 8, 8)
    cells = initial_cells(grid, chem)
    material = rng.integers(0, len(chem.names), size=cells.material.shape).astype(np.uint8)
    half = cells.odor.shape
    cells = cells.replace(
        material=torch.tensor(material),
        temp=torch.tensor(rng.normal(20.0, 15.0, cells.temp.shape), dtype=torch.bfloat16),
        light=torch.tensor(rng.random(cells.light.shape), dtype=torch.bfloat16),
        odor=torch.tensor(rng.normal(0.0, 2.0, half), dtype=torch.bfloat16),
        sound=torch.tensor(rng.normal(0.0, 2.0, half), dtype=torch.bfloat16),
    )
    positions = [(1, 1, 1), (6, 6, 6), (1, 6, 3), (6, 1, 2), (3, 3, 3), (2, 2, 6), (6, 5, 1), (4, 2, 4)]
    bodies = _bodies(
        positions,
        facing=[0, 1, 2, 3, 0, 2, 1, 3],
        alive=[True, True, True, True, True, True, True, False],
        inv=[None, (3, 25.0, 0, 0, True)] + [None] * 6,
    )
    other = initial_cells(grid, chem)
    turned = bodies.replace(facing=(bodies.facing + 1) % 4)
    got = sense_all(tree_stack([cells, other]), tree_stack([bodies, turned]), chem, CFG)
    individual = [sense_all(cells, bodies, chem, CFG), sense_all(other, turned, chem, CFG)]
    for got_part, want_parts in zip(got, zip(*individual, strict=True), strict=True):
        torch.testing.assert_close(got_part, torch.stack(want_parts), rtol=0, atol=0)
        assert not got_part[:, -1].any()


def test_vision_ablation_features_match_native_aim(chem):
    cells = _cells(chem)
    bodies = _bodies([(3, 2, 3)])
    features = material_features(chem)
    assert features.shape == (len(chem.names), 5)
    for material in range(len(chem.names)):
        cells.material[4, 2, 3] = material
        _, _, aim = sense_all(cells, bodies, chem, CFG)
        torch.testing.assert_close(aim[0, :5], features[material], atol=1e-6, rtol=0)


def test_body_scalars(chem) -> None:
    """Energy counts from its limit of 150, health from 100, and body temperature from 20 degrees."""
    bodies = _bodies([(3, 1, 3), (5, 1, 5)], facing=[2, 0]).replace(
        energy=torch.tensor([75.0, 0.0]),
        health=torch.tensor([40.0, 100.0]),
        body_temp=torch.tensor([45.0, 20.0]),
        grounded=torch.tensor([True, False]),
        oxygen=torch.tensor([0.25, 1.0]),
    )
    _, scalar, _ = sense_all(_cells(chem), bodies, chem, CFG)
    want = [0.5, 0.4, np.tanh(0.5), 1, 0, 0, 1, 0] + [0] * 7 + [0.25]
    np.testing.assert_allclose(scalar[0], want, atol=1e-6)
    np.testing.assert_allclose(scalar[1, :8], [0, 1, 0, 0, 1, 0, 0, 0], atol=1e-6)


def test_wet_soil_looks_darker_near_and_far(chem) -> None:
    cells = _cells(chem, {(4, 1, 3): "soil"})
    cells.moisture[4, 1, 3] = 255
    bodies = _bodies([(3, 1, 3)])
    wet = 0.65 * np.asarray(chem.color[_mid(chem, "soil")], np.float32) / 255
    _, _, aim = sense_all(cells, bodies, chem, CFG)
    np.testing.assert_allclose(aim[0, :3], wet, atol=1e-6)
    rays = _rays(cells, bodies, chem, 6)
    np.testing.assert_allclose(rays[0, 13, :3], wet, atol=1e-6)


def test_hearing(chem) -> None:
    """A listener hears each other living body with a weight that falls with distance, up to twice the radius."""
    cfg = BodyConfig(signal_channels=2, hearing_radius=4.0)
    spots = [(1, 1, 1), (4, 1, 1), (1, 1, 9), (1, 1, 10), (2, 1, 1)]
    bodies = _bodies(spots, facing=[1, 0, 0, 0, 0], alive=[True] * 4 + [False])
    bodies = bodies.replace(signal=torch.tensor([[9.0, 9.0], [0.3, 0.4], [0.0, -1.0], [9.0, 9.0], [9.0, 9.0]]))
    cells = _cells(chem, size=12)
    ears = sense_all(cells, bodies, chem, cfg)[1][:, 16:]
    near, far = 1 / (1 + 3 / 4), 1 / (1 + 8 / 4)  # Bodies 1 and 2. Body 3 is out of reach, and body 4 is dead.
    loud = 0.5 * near + 1.0 * far
    # The listener faces +z, so body 2 is ahead of it, and body 1 on +x is on its left.
    want = [np.tanh(0.3 * near), np.tanh(0.4 * near - far), far / loud, -0.5 * near / loud]
    np.testing.assert_allclose(ears[0], want, rtol=1e-5)
    np.testing.assert_array_equal(ears[4], 0)
    one_channel = bodies.replace(signal=bodies.signal[:, :1])
    heard = sense_all(cells, one_channel, chem, cfg)[1][0, 16:]
    assert heard.shape == (4,)
    np.testing.assert_allclose(heard[:2], [np.tanh(0.3 * near), 0], rtol=1e-5)
    silent = np.asarray(sense_all(cells, bodies, chem, BodyConfig(signal_channels=2, allow_hear=False))[1][:, 16:])
    assert silent.tobytes() == bytes(silent.nbytes)  # A negative zero reveals a sign to a deaf listener.


def test_per_world_colors_and_hidden_food_rules(chem):
    """Paired copies see identical colors when only their food values and toxicity differ."""
    fruit = _mid(chem, "fruit")
    cells = _cells(chem, {(3, 2, 3): "fruit"})
    bodies = _bodies([(2, 2, 3)])
    colors = chem.color.repeat(2, 2, 1, 1)
    colors[:, 1, fruit] = torch.tensor([19, 71, 123], dtype=colors.dtype)
    energy = chem.energy.repeat(2, 2, 1)
    energy[1, :, fruit] = 0
    toxicity = chem.toxicity.repeat(2, 2, 1)
    toxicity[1, :, fruit] = 5
    paired = chem.replace(color=colors, energy=energy, toxicity=toxicity)
    grids = tree_stack([tree_stack([cells, cells])] * 2)
    pairs = tree_stack([tree_stack([bodies, bodies])] * 2)
    spatial, scalar, aim = sense_all(grids, pairs, paired, CFG)
    for reading in (spatial, scalar, aim):
        assert torch.equal(reading[0], reading[1])
    assert not torch.equal(aim[0, 0], aim[0, 1])
    torch.testing.assert_close(aim[..., 0, :5], material_features(paired)[..., fruit, :])
