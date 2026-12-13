"""Golden test for `build_ecosystem_cells` (R5, brief 412 §3, mail 413 item 1).

Captured on unmodified code at `56696ce` for seeds 0..3 on the tiny
12 by 10 by 12 grid used by `test_scenarios.py`. Asserts every
`Cells` field is array-equal, so any RNG draw added, removed, or
reordered during the ecosystem split fails here.
"""

from pathlib import Path

import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.scenarios.tasks.ecosystem import build_ecosystem_cells

CATALOG_DIR = Path(__file__).resolve().parents[3] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
GOLDEN = Path(__file__).resolve().parent / "golden_ecosystem_r5.npz"
TINY_GRID = Config(12, 10, 12)
FIELDS = ("material", "temp", "charge", "burn", "age", "light", "odor", "sound")


@pytest.fixture(scope="module")
def chem():
    return compile_catalog(CATALOG_DIR)


def _bits(arr) -> np.ndarray:
    """Return raw bits so bfloat16 temp/light fields compare bit-exact."""
    out = np.asarray(arr)
    return out.view(np.uint16) if out.dtype.kind == "V" else out


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_ecosystem_golden_seed(chem, seed) -> None:
    cells = build_ecosystem_cells(TINY_GRID, chem, seed)
    with np.load(GOLDEN) as golden:
        for field in FIELDS:
            np.testing.assert_array_equal(
                _bits(getattr(cells, field)), _bits(golden[f"seed{seed}_{field}"]), err_msg=f"seed {seed} {field}"
            )
