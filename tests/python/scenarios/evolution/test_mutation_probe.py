"""Check the recorded probe and that each stage passes it to the mutator."""

import importlib.util
from pathlib import Path

import pytest
import torch

from evolutionary_neural_networks.scenarios.evaluation import foraging, stage2
from evolutionary_neural_networks.scenarios.evolution.mutation_probe import PROBE_AGENTS, PROBE_STEPS, record_probe
from evolutionary_neural_networks.scenarios.runner import stage_runner
from evolutionary_neural_networks.sim_adapter.agents import BodyConfig
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog


def _stage(name):
    path = Path(__file__).parents[4] / "experiments" / "evolve" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"effect_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_probe_holds_sensed_steps_and_meals():
    probe = record_probe(compile_catalog(), BodyConfig())
    assert probe.spatial.shape[:2] == (PROBE_AGENTS, PROBE_STEPS)
    assert torch.isfinite(probe.spatial).all()
    assert (probe.spatial[:, 1:] != probe.spatial[:, :1]).any()
    assert set(probe.reward_delta.unique().tolist()) == {-20.0, 0.0, 20.0}
    assert probe.reward_delta[:, 7::8].tolist() == [[20.0, -20.0, 20.0, -20.0]] * PROBE_AGENTS


@pytest.mark.parametrize("stage", ["stage1", "stage2"])
def test_limit_is_off_by_default(stage):
    args = _stage(stage).parse_args(["--smoke"])
    assert args.mutation_effect == 0.0
    for bad in ("-1", "nan", "inf"):
        with pytest.raises(SystemExit):
            _stage(stage).parse_args(["--smoke", "--mutation-effect", bad])


class _Reached(Exception):
    """Stop a stage at its mutator, before any generation runs."""


@pytest.mark.parametrize("flags", [("stage1",), ("stage2",), ("stage2", "--curriculum", "classic")])
def test_stage_passes_the_limit_and_probe(flags, monkeypatch):
    def mutator(config, *, effect, probe, **_):
        raise _Reached(effect, probe)

    monkeypatch.setattr(stage_runner, "make_mutator", mutator)
    monkeypatch.setattr(foraging, "_baselines", lambda *_: (0.0, "", 0.0, 0.0))
    monkeypatch.setattr(stage2, "_baselines", lambda *_: (0.0, 0.0, {}))
    with pytest.raises(_Reached) as reached:
        _stage(flags[0]).main(["--smoke", "--no-write", "--mutation-effect", "0.1", *flags[1:]])
    effect, probe = reached.value.args
    assert effect == 0.1
    assert probe.spatial.shape[:2] == (PROBE_AGENTS, PROBE_STEPS)
