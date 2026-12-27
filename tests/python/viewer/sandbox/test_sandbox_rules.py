"""Check slots, passes, scenes, brains, and metrics rows of the sandbox without stepping the world."""

import json
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.brains.io import BrainAction
from evolutionary_neural_networks.sim_adapter.agents.bodies import Bodies
from evolutionary_neural_networks.sim_adapter.cells import FluidCells
from evolutionary_neural_networks.sim_adapter.step import pass_rates_for_ticks
from evolutionary_neural_networks.tensors import as_numpy, updated
from evolutionary_neural_networks.viewer.sandbox import runner
from evolutionary_neural_networks.viewer.sandbox.agent_kinds import make_sandbox_agent
from evolutionary_neural_networks.viewer.sandbox.body_slots import resize_bodies
from evolutionary_neural_networks.viewer.sandbox.sim import SandboxSimConfig, SandboxSimulation


def _sim(chem, **options):
    return SandboxSimulation(SandboxSimConfig(8, 8, 8, **options), chem=chem)


@pytest.fixture
def sim(chem):
    return _sim(chem)


def _spawn(sim, **options):
    return sim.control({"action": "spawn_agent", "kind": "random", "x": 3, "y": 1, "z": 4, "facing": 2, **options})


def _fields(bodies):
    return {name: value for name in Bodies.__dataclass_fields__ if (value := getattr(bodies, name)) is not None}


def test_a_new_agent_keeps_nothing_of_the_dead_one_in_its_slot(sim, chem) -> None:
    used = _sim(chem)
    junk = {name: torch.full_like(value, 3) for name, value in _fields(used._state._bodies).items()}
    used._state._bodies = Bodies(**{**junk, "alive": junk["alive"] & False})
    for world in (sim, used):
        _spawn(world, slot=1)
    for name, value in _fields(sim._state._bodies).items():
        assert torch.equal(getattr(used._state._bodies, name)[1], value[1]), name
    assert bool(sim._state._bodies.grounded[1]) and int(sim._state._bodies.facing[1]) == 2
    with pytest.raises(ValueError, match="occupied"):
        _spawn(sim, slot=1)
    _spawn(sim)
    sim.control({"action": "remove_agent", "slot": 0})
    assert sim._state._bodies.alive.nonzero().flatten().tolist() == [1]


def test_resized_bodies_keep_the_first_slots_and_items(sim) -> None:
    bodies = sim._state._bodies
    count = bodies.alive.shape[0]
    bodies = bodies.replace(
        energy=torch.arange(count, dtype=torch.float32), inv_has=updated(bodies.inv_has, (slice(None), 0), True)
    )
    assert resize_bodies(bodies, 2, 1).energy.tolist() == [0, 1]
    wide = resize_bodies(bodies, count + 1, 3)
    assert not bool(wide.alive[count]) and wide.inv_has[0].tolist() == [True, False, False]


def test_passes_by_name_and_by_list(sim, monkeypatch) -> None:
    info = sim.info()
    names = info["pass_names"]
    sim.control({"action": "passes", "enabled": {names[2]: False}, "rates": {names[1]: 7}})
    state = sim._state
    assert [i for i, on in enumerate(state._pass_enabled) if not on] == [2] and state._pass_rates[1] == 7
    rates = list(state._pass_rates)
    simulate = Mock(wraps=runner.run_ticks)
    monkeypatch.setattr(runner, "run_ticks", simulate)
    assert sim.step_once()
    passes, active_rates = simulate.call_args.args[-2:]
    assert list(passes) == names[:2] + names[3:]
    assert list(active_rates) == rates[:2] + rates[3:]
    with pytest.raises(ValueError, match="entries"):
        sim.control({"action": "passes", "enabled": [True]})
    sim.control({"action": "set", "physics_ticks": 2})
    assert list(state._pass_rates) == rates  # The person changed a rate, so new ticks keep all rates.
    sim.control({"action": "passes", "rates": list(pass_rates_for_ticks(2))})
    sim.control({"action": "set", "physics_ticks": 1})
    assert state._pass_rates == pass_rates_for_ticks(1)


def test_queued_steps_and_ticks(sim) -> None:
    run, wait = sim._run, sim._run.wait_for_work
    sim.control({"action": "resume"})
    assert wait()[1:] == (0, run._steps_per_tick)
    sim.control({"action": "step"})
    sim.control({"action": "tick", "n": 2})
    sim.control({"action": "tick", "n": 3})
    assert sim.status()["paused"]
    assert [wait()[1:], wait()[1:]] == [(5, 0), (0, 1)]
    sim.control({"action": "step"})
    sim.control({"action": "resume"})
    assert run._pending_steps == 0
    run.stop()
    assert wait() is None and sim.status()["status"] == "stopped"


def test_a_scene_file_brings_back_the_whole_world(sim, chem) -> None:
    source = _sim(chem, fluid_flow=True)
    _spawn(source, kind="reactive")
    source.control({"action": "passes", "enabled": {source.info()["pass_names"][0]: False}})
    source.control({"action": "set", "physics_ticks": 3})
    raw = source.export_scene_bytes()

    sim.control({"action": "edit", "edit": {"op": "paint", "x": 3, "y": 3, "z": 3, "material": 1}})
    sim.control({"action": "snapshot"})
    epoch = sim.status()["epoch"]
    sim.import_scene_bytes(raw)
    ours, theirs = sim._state, source._state
    for name in ("_pass_enabled", "_pass_rates", "_physics_ticks", "_kinds", "_seed"):
        assert getattr(ours, name) == getattr(theirs, name), name
    assert torch.equal(ours._rng_key, theirs._rng_key)
    status = sim.status()
    assert (status["undo_depth"], status["epoch"]) == (0, epoch + 1)
    with pytest.raises(ValueError, match="snapshot"):
        sim.control({"action": "restore"})
    sim.reset_state()
    assert isinstance(ours._cells, FluidCells)  # The solver of the scene stays on after a reset.


def test_a_preset_starts_a_new_history(sim) -> None:
    sim.control({"action": "edit", "edit": {"op": "paint", "x": 3, "y": 3, "z": 3, "material": 1}})
    sim.control({"action": "snapshot"})
    epoch = sim.status()["epoch"]
    sim._publisher._history.append({"step": 4})
    sim.control({"action": "preset", "name": "empty"})
    status = sim.status()
    assert (status["undo_depth"], status["epoch"], sim.history()) == (0, epoch + 1, [])
    with pytest.raises(ValueError, match="snapshot"):
        sim.control({"action": "restore"})


def test_metrics_rows_stay_in_step_order_and_in_their_world(sim) -> None:
    state, publisher = sim._state, sim._publisher
    metrics = {"alive_count": 1, "energy_mean": 2.0, "health_mean": float("nan")}

    def capture(step):
        state._step = step
        return publisher.capture(metrics)

    first, second, third = capture(1), capture(2), capture(3)
    publisher.record_metrics(third)
    publisher.publish(first)  # A slow publish of an older step.
    publisher.record_metrics(second)
    publisher.record_metrics(second)
    assert [row["step"] for row in sim.history()] == [1, 2, 3]
    assert [row["step"] for row in sim.history(1)] == [2, 3]
    assert sim.history()[0]["health_mean"] is None
    late = [capture(8), capture(9)]
    sim.reset_state()
    publisher.publish(late[0])
    publisher.record_metrics(late[1])
    assert sim.history() == [] and b'"step":0' in sim.state()[1]


class _Counter:
    """Emit the reward plus ten times the carry, so the logits show what each slot was given."""

    def initialize_carry(self, key, obs):
        return torch.tensor(0.0)

    def apply(self, params, carry, obs):
        return BrainAction(logits=(torch.arange(13) == 0) * (params + obs.reward_delta + 10 * carry)), carry + 1


class _Other(_Counter):
    """The same brain as another type, which runs outside of the batch."""


def test_each_agent_gets_its_own_reward_and_memory(sim) -> None:
    state = sim._state
    for slot, brain in enumerate((_Counter(), _Counter(), _Other())):
        _spawn(sim, slot=slot, x=2 + slot)
        state._brains[slot] = (brain, torch.tensor(slot * 100.0), torch.tensor(float(slot)))
    state._last_reward[:4] = torch.arange(1, 5)
    alive = as_numpy(state._bodies.alive)
    senses = [torch.zeros((state._capacity, *shape), dtype=torch.float32) for shape in ((54, 10), (16,), (10,))]
    for age, brains in enumerate((_Counter, _Counter, None)):
        if brains is None:  # A single agent takes the path without a batch.
            alive = alive & (np.arange(state._capacity) == 2)
        logits = as_numpy(sim._brains.logits(alive, *senses))[:4, 0]
        want = np.array([slot * 100 + 10 * (slot + age) + slot + 1 for slot in range(4)]) * alive[:4]
        np.testing.assert_array_equal(logits, want)
    assert [float(state._brains[slot][2]) for slot in range(3)] == [2, 3, 5]


def test_a_cell_report_is_strict_json(sim, chem) -> None:
    for x, name in ((3, "clay"), (4, "fire")):
        paint = {"op": "paint", "x": x, "y": 3, "z": 3, "material": chem.names.index(name)}
        sim.control({"action": "edit", "edit": paint})
    report = sim.inspect_cell(3, 3, 3)
    json.dumps(report, allow_nan=False)
    assert None in [reaction["temp_hi"] for reaction in report["reactions"]]  # No upper limit.


def test_reactive_agent_reads_far_cells_as_the_world_draws_them() -> None:
    assert [make_sandbox_agent("reactive", vision_rays=rays)[0]._vision_rays for rays in (False, True)] == [False, True]
