"""Check that sandbox failures report a traceback and preserve the fallback path."""

import logging
from unittest.mock import Mock

import numpy as np
import torch
from _sandbox_perf_helpers import _make_sim

from evolutionary_neural_networks.brains.io import BrainAction
from evolutionary_neural_networks.viewer.device import select_viewer_device


def _assert_warning(caplog, message, error):
    records = [record for record in caplog.records if message in record.getMessage()]
    assert len(records) == 1
    assert records[0].levelno == logging.WARNING
    assert records[0].exc_info[1] is error


def test_gpu_probe_failure_selects_cpu(caplog):
    error = RuntimeError("probe failed")
    device, _ = select_viewer_device(
        sandbox=True, gpu=False, cpu=False, cuda_available=lambda: True, probe=Mock(side_effect=error)
    )
    assert device == "cpu"
    _assert_warning(caplog, "GPU probe failed", error)


def test_failed_batch_warns_once_and_uses_individual_slots(chem, caplog):
    sim = _make_sim(num_agents=0, chem=chem)
    state, brains = sim._state, sim._brains
    error = RuntimeError("batch failed")

    class Brain:
        def apply(self, params, carry, obs):
            return BrainAction(logits=torch.ones(13)), carry

    brains._batch = Mock(side_effect=error)
    for slot in (0, 1):
        state._brains[slot] = (Brain(), {}, torch.tensor(0))
    alive = np.arange(state._capacity) < 2
    inputs = [torch.zeros((state._capacity, *shape)) for shape in ((54, 10), (16,), (10,))]
    for _ in range(2):
        logits = brains.logits(alive, *inputs)
        assert torch.equal(logits[:2], torch.ones((2, 13)))
    brains._batch.assert_called_once()
    _assert_warning(caplog, "batched brain step failed", error)
