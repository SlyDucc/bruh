"""Contract tests for real-time sandbox speed: one physics call per step, one snapshot per frame, the speed cap."""

import json
from unittest.mock import Mock

import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.step import DEFAULT_PASS_RATES, DEFAULT_PASSES, run_ticks
from evolutionary_neural_networks.viewer import limits as limits_module
from evolutionary_neural_networks.viewer import matter_sim as matter_sim_module
from evolutionary_neural_networks.viewer.sandbox import runner
from evolutionary_neural_networks.viewer.sandbox import sim as sandbox_sim_module
from evolutionary_neural_networks.viewer.sandbox.run_control import Work

pytestmark = pytest.mark.xdist_group("world")


def _spawn_random(sim) -> None:
    sim.control({"action": "spawn_agent", "kind": "random", "x": 4, "y": 4, "z": 4, "facing": 0})


@pytest.mark.parametrize("agents", [0, 1])
def test_one_physics_call_per_step(sandbox_sim, agents: int, monkeypatch) -> None:
    simulate = Mock(wraps=runner.run_ticks)
    monkeypatch.setattr(runner, "run_ticks", simulate)
    for _ in range(agents):
        _spawn_random(sandbox_sim)
    sandbox_sim.control({"action": "set", "physics_ticks": 4})
    tick_before = sandbox_sim.status()["tick"]
    sandbox_sim.step_once()
    simulate.assert_called_once()
    assert sandbox_sim.status()["tick"] == tick_before + 4


def test_frame_of_several_steps_publishes_one_snapshot(sandbox_sim) -> None:
    sim = sandbox_sim
    _spawn_random(sim)
    sim.step_once()
    version_before, _ = sim.state()
    step_before = sim.status()["step"]
    rows_before = [row["step"] for row in sim.history()]
    sim._loop._run_frame(Work(sim._run._generation, ticks=0, steps=4))
    version, snapshot = sim.state()
    assert version == version_before + 1, "a 4-step frame must publish exactly one snapshot"
    assert json.loads(snapshot)["step"] == step_before + 4
    new_rows = [row["step"] for row in sim.history() if row["step"] not in rows_before]
    assert new_rows == [step_before + 1, step_before + 2, step_before + 3, step_before + 4]


def test_speed_cap_is_60_and_default_is_30(sandbox_sim) -> None:
    """Both viewers accept up to 60 frames a second and default to 30."""
    assert limits_module.MAX_MAX_TPS == 60.0
    assert sandbox_sim_module.DEFAULT_MAX_TPS == 30.0 and matter_sim_module.DEFAULT_MAX_TPS == 30.0
    assert float(sandbox_sim.control({"action": "set", "max_tps": 60.0})["max_tps"]) == 60.0
    with pytest.raises(ValueError):
        sandbox_sim.control({"action": "set", "max_tps": 61.0})


def test_pass_rates_apply_across_chunk_boundaries(chem) -> None:
    """Schedule reaction and growth across ticks 5 to 8, splitting just before the growth pass."""
    cells, _ = matter_sim_module.build_demo_cells(Config(4, 4, 4), chem, 7)
    picks = (2, 6)
    passes = tuple(DEFAULT_PASSES[i] for i in picks)
    rates = tuple(DEFAULT_PASS_RATES[i] for i in picks)
    assert rates == (2, 8)

    def run(start, count, source):
        return run_ticks(source, chem, rng.key(5), start, count, passes=passes, rates=rates)

    full = run(5, 4, cells)
    split = run(8, 1, run(5, 3, cells))
    for name in full.__dataclass_fields__:
        left, right = getattr(full, name), getattr(split, name)
        if left is None:
            assert right is None, name
            continue
        assert torch.equal(left, right), name
