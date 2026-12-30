"""Check seasonal crop quality without overriding the other materials or world physics."""

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging.climate import Trial, crop_bites
from evolutionary_neural_networks.scenarios.foraging.weather import Climate
from evolutionary_neural_networks.scenarios.stage_common import PLANT_ENERGY, with_plant_energy
from evolutionary_neural_networks.scenarios.tasks.adaptation import active_chemistry
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog


def test_crop_quality_persists_through_winter_and_does_not_reveal_the_next_value():
    chem = with_plant_energy(compile_catalog(), PLANT_ENERGY)
    trial = Trial(Climate(40), years=2, crop_range=(20, 80))
    plan = trial.nutrition(chem, [*range(32), 1])
    energy = plan["plan"]
    assert plan["interval"] == 10
    seed, fruit, plant = (chem.names.index(k) for k in ("seed", "fruit", "plant"))
    assert torch.equal(energy[1], energy[-1])
    assert torch.all(energy[..., seed] + energy[..., fruit] == 100)
    assert torch.all(energy[..., plant] == -1)
    assert torch.equal(energy[:, 1::2][:, :3], energy[:, 2::2])
    assert len(energy[:, :2, fruit].unique(dim=0)) == 4
    for i in range(8):
        fresh = active_chemistry(chem, step=torch.full((len(energy),), i * 10 + 9), **plan)
        assert torch.equal(fresh.energy, energy[:, i])
        assert torch.equal(fresh.color, chem.color)
    same = [k for k in range(len(chem.names)) if k not in (seed, fruit)]
    assert (energy[..., same] == chem.energy[same]).all()
    assert Trial(Climate(40)).nutrition(chem, [7]) == {}


@pytest.mark.parametrize("period, bounds", [(10, (20, 80)), (12, (40, 20)), (16, (-1, 80))])
def test_reject_invalid_crop_calendar(period, bounds):
    with pytest.raises(ValueError):
        Trial(Climate(period), crop_range=bounds).nutrition(compile_catalog(), [44])


@pytest.mark.parametrize("target", ["air", "bedrock"])
def test_count_meals_from_inventory_when_aimed_at_air_or_the_boundary(target):
    names = [target, "seed", "fruit", "rot"]
    modes = np.array([[[20, 80], [80, 20]]])
    aimed = np.array([[[0, 1], [2, 0], [0, 0], [3, 1]]], dtype=np.uint8)
    gains = np.array([[[80, 20], [80, 0], [80, 20], [5, 0]]])
    actual = crop_bites(gains, aimed, modes, names)
    np.testing.assert_array_equal(actual, [[[2, 1], [2, -1], [1, 2], [3, -1]]])
    assert aimed[0, 0, 0] == 0
    with pytest.raises(ValueError, match="energy"):
        crop_bites(gains, aimed, modes[:, ::-1], names)
