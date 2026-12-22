"""Check that sandbox failures report a traceback and preserve the fallback path."""

import logging
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from _sandbox_perf_helpers import _make_sim

from evolutionary_neural_networks.viewer.device import select_viewer_device


def _assert_warning(caplog, message, error):
    records = [record for record in caplog.records if message in record.getMessage()]
    assert len(records) == 1
    assert records[0].levelno == logging.WARNING
    assert records[0].exc_info[1] is error


def test_gpu_probe_failure_selects_cpu(caplog):
    error = RuntimeError("probe failed")
    device, _, updates = select_viewer_device(sandbox=True, gpu=False, cpu=False, env={}, probe=Mock(side_effect=error))
    assert device == "cpu"
    assert updates["JAX_PLATFORMS"] == "cpu"
    _assert_warning(caplog, "GPU probe failed", error)


def test_warmup_failure_resets_compile_state(chem, caplog, monkeypatch):
    sim = _make_sim(num_agents=0, chem=chem)
    error = RuntimeError("compile failed")
    monkeypatch.setattr(sim._state.runner, "_get_physics_fn", Mock(side_effect=error))
    sim._state.view._warmup_run()
    assert sim.status()["compile_state"] == "idle"
    _assert_warning(caplog, "physics warmup failed", error)


def test_failed_batch_warns_once_and_uses_individual_slots(chem, caplog):
    state = _make_sim(num_agents=0, chem=chem)._state
    error = RuntimeError("batch failed")
    key = ("random", object)
    state._brain_vmap_fns[key] = Mock(side_effect=error)
    state._brain_fns[key] = Mock(return_value=(SimpleNamespace(logits=np.ones(13)), 0))
    for slot in (0, 1):
        state._brains[slot] = (object(), 0, 0)
    alive = np.arange(state._capacity) < 2
    inputs = np.zeros(state._capacity)
    for _ in range(2):
        logits = state.brain_runner._brain_logits(alive, inputs, inputs, inputs)
        np.testing.assert_array_equal(logits[:2], np.ones((2, 13)))
    state._brain_vmap_fns[key].assert_called_once()
    _assert_warning(caplog, "batched brain step failed", error)
