"""The stage runner refuses to save a best checkpoint with masked-off output neurons."""

import numpy as np
import pytest

from evolutionary_neural_networks.scenarios.runner.stage_runner import _save_checkpoint, dead_outputs

H_MAX, N_OUT = 4, 13


def _genome(dead: tuple[int, ...] = ()) -> dict:
    mask = np.ones(H_MAX + N_OUT, np.float32)
    for i in dead:
        mask[H_MAX + i] = 0.0
    return {"node_mask": mask}


def test_dead_outputs_counts_only_output_neurons() -> None:
    assert dead_outputs(_genome(), N_OUT) == 0
    assert dead_outputs(_genome((4, 6)), N_OUT) == 2
    hidden_off = _genome()
    hidden_off["node_mask"][:H_MAX] = 0.0
    assert dead_outputs(hidden_off, N_OUT) == 0


def test_save_checkpoint_refuses_dead_outputs(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="2 of 13 output neurons"):
        _save_checkpoint(tmp_path, _genome((0, 1)), {}, {}, N_OUT)
    assert not (tmp_path / "best_genome.npz").exists()
