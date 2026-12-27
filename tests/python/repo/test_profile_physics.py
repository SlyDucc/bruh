"""Check the native benchmark's batch schedule, saved inputs and byte-for-byte replay checks."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.sim_adapter.step import pass_rates_for_ticks, run_ticks
from evolutionary_neural_networks.tensors import tree_map, tree_stack

SCRIPT = Path(__file__).resolve().parents[3] / "experiments/benchmarks/sim_physics.py"


@pytest.fixture
def benchmark():
    return runpy.run_path(str(SCRIPT))


def test_tick_batch_matches_individual_worlds(benchmark):
    args = benchmark["parse_args"](["--worlds", "2", "--steps", "3", "--ticks", "4", "--out", "unused.json"])
    chem = compile_catalog()
    (cells, keys), execute = benchmark["physics"](args, chem, Config(8, 8, 8))
    expected = []
    for i in range(2):
        world = tree_map(lambda x, index=i: x[index], cells)
        key = rng.key(benchmark["FIRST_SEED"] + i)
        expected.append(run_ticks(world, chem, key, 0, 12, rates=pass_rates_for_ticks(4)))
    benchmark["check_replay"](execute(cells, keys), tree_stack(expected), "physics")


def test_archive_preserves_bfloat16_bits_and_integer_keys(benchmark, tmp_path):
    values = torch.tensor([0.0, -0.0, 1.0], dtype=torch.bfloat16)
    path = tmp_path / "inputs.npz"
    info = benchmark["save_inputs"]((values, rng.key(42)), path)
    with np.load(path, allow_pickle=False) as saved:
        assert len(saved.files) == info["leaves"] == 2
        np.testing.assert_array_equal(saved["[0]"], np.array([0, 32768, 16256], np.uint16), strict=True)
        np.testing.assert_array_equal(saved["[1]"], np.array([0, 42], np.int32), strict=True)


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        ({}, "output structure"),
        ({"temp": torch.tensor([-0.0])}, "temp"),
        ({"temp": torch.zeros(1, dtype=torch.float64)}, "dtype"),
        ({"temp": torch.zeros(2)}, "shape"),
        ({"temp": torch.tensor([torch.nan])}, "nonfinite"),
    ],
)
def test_replay_rejects_changes(benchmark, changed, message):
    with pytest.raises(ValueError, match=message):
        benchmark["check_replay"](changed, {"temp": torch.zeros(1)}, "native")


def test_warmup_mismatch_is_recorded_and_stops_measurement(benchmark, monkeypatch, tmp_path):
    path = tmp_path / "report.json"
    args = benchmark["parse_args"](["--grid", "8", "8", "8", "--worlds", "1", "--out", str(path)])
    offsets = iter([1, 2])

    def changed_replay(cells, *args, **kwargs):
        return cells.replace(material=cells.material + next(offsets))

    run = benchmark["benchmark"]
    monkeypatch.setitem(run.__globals__, "run_ticks", changed_replay)
    with pytest.raises(ValueError, match="Replay changed"):
        run(args)
    report = json.loads(path.read_text())
    assert "Replay changed" in report["errors"][0]
    assert report["native"]["samples_ms"] == []
