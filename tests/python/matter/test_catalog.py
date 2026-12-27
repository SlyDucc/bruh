"""Check the PyTorch view of the Sim catalog and material IDs in saved worlds."""

import pytest
import torch

from evolutionary_neural_networks.sim_adapter.cells import Config, initial_cells
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog

EXPECTED_NAMES = (
    "air",
    "bedrock",
    "fire",
    "smoke",
    "ash",
    "rock",
    "sand",
    "soil",
    "clay",
    "mud",
    "brick",
    "glass",
    "seed",
    "plant",
    "fruit",
    "rot",
    "wood",
    "metal",
    "chargedmetal",
    "water",
    "ice",
    "steam",
    "vapor",
    "oil",
)


def test_shipped_catalog_names_and_order() -> None:
    chem = compile_catalog()
    assert chem.names == EXPECTED_NAMES
    assert chem.names[0] == "air"
    assert len(chem.names) == 24


def test_shipped_catalog_shapes_and_dtypes() -> None:
    chem = compile_catalog()
    n = len(chem.names)
    assert chem.color.shape == (n, 3)
    assert chem.color.dtype == torch.uint8
    assert chem.state.dtype == torch.int8
    assert chem.density.dtype == torch.float32
    assert chem.prod_a.shape == (n, n, 2)
    assert chem.chance.shape == (n, n, 2)
    assert chem.emit_product.shape == (n, 3)
    assert chem.emit_chance.shape == (n, 3)
    assert chem.heat_capacity.shape == (n,) and chem.heat_capacity.dtype == torch.float32
    assert chem.transparency.shape == (n,) and chem.transparency.dtype == torch.float32
    assert chem.diffusivity.shape == (n,) and chem.diffusivity.dtype == torch.float32
    assert chem.empty.shape == (n,) and chem.empty.dtype == torch.bool


def test_compile_scalars_and_defaults() -> None:
    chem = compile_catalog()
    assert chem.tick_s.shape == () and chem.tick_s.dtype == torch.float32
    assert float(chem.tick_s) == pytest.approx(0.05)
    assert float(chem.cell_size_m) == pytest.approx(0.25)
    assert float(chem.geo_temp) == pytest.approx(30.0)
    assert float(chem.sky_temp) == pytest.approx(20.0)
    assert float(chem.heat_speedup) == pytest.approx(488000.0)


def test_task_changes_are_private_and_reach_native_reset():
    catalog = compile_catalog()
    modified = catalog.start_temp.clone()
    modified[catalog.names.index("air")] = 10
    modified[catalog.names.index("bedrock")] = 15
    cells = initial_cells(Config(6, 8, 10), catalog.replace(start_temp=modified))
    assert cells.temp[1, 2, 3] == 10
    assert cells.temp[1, 0, 3] == 15
    catalog.color.zero_()
    assert compile_catalog().color.any()


def test_reject_misordered_or_incomplete_table_views(chem):
    with pytest.raises(ValueError, match="material order"):
        initial_cells(Config(4, 4, 4), chem.replace(names=chem.names[::-1]))
    with pytest.raises(ValueError, match="density"):
        initial_cells(Config(4, 4, 4), chem.replace(density=chem.density[:-1]))
    with pytest.raises(ValueError, match="color"):
        initial_cells(Config(4, 4, 4), chem.replace(color=chem.color.float()))
