"""Check that a saved scene is one whole step, and that sandbox physics matches the training rates."""

import io
import threading
import time

import jax
import numpy as np
import pytest

from evolutionary_neural_networks.matter.sandbox import load_scene
from evolutionary_neural_networks.matter.step import pass_rates_for_ticks, run_ticks
from evolutionary_neural_networks.viewer.sandbox.sim import SandboxSimConfig, SandboxSimulation

pytestmark = pytest.mark.xdist_group("world")


@pytest.fixture(scope="module")
def sim(chem):
    sim = SandboxSimulation(SandboxSimConfig(8, 8, 8, num_agents=1, physics_ticks=1, preset="plant_cycle"), chem=chem)
    sim.control({"action": "spawn_agent", "kind": "random", "x": 2, "y": 5, "z": 2})
    sim.step_once()
    return sim


def _assert_same(actual, expected) -> None:
    for left, right in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(np.asarray(left), np.asarray(right))


def _wait_for(condition) -> None:
    deadline = time.monotonic() + 30
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.001)


@pytest.mark.parametrize("save", ["export", "snapshot"])
def test_save_during_a_step_waits_for_the_whole_step(sim, chem, monkeypatch, save) -> None:
    """The save starts after the agents act, and an edit makes the step release its lock before physics."""
    state = sim._state
    act = state.runner._agent_jits()[1]
    saved, threads = [], []

    def run_save():
        if save == "export":
            saved.append(load_scene(io.BytesIO(sim.export_scene_bytes()), chem))
        else:
            sim.control({"action": "snapshot"})
            saved.append(state._snapshot)

    def act_then_save(*args):
        result = act(*args)
        edit = {"op": "paint", "x": 5, "y": 6, "z": 5, "material": chem.names.index("sand")}
        for target in (run_save, lambda: sim.control({"action": "edit", "edit": edit})):
            threads.append(threading.Thread(target=target))
            threads[-1].start()
        _wait_for(lambda: state._boundary_waiting and state._edits_waiting)
        return result

    sense, _, effects = state._agent_fns
    monkeypatch.setattr(state, "_agent_fns", (sense, act_then_save, effects))
    step = sim.status()["step"]
    assert sim.step_once()
    for thread in threads:
        thread.join(30)
    (scene,) = saved
    assert (scene.step, scene.tick) == (step + 1, state._tick)
    _assert_same(scene.cells, state._cells)
    _assert_same(scene.bodies.energy, state._bodies.energy)
    np.testing.assert_array_equal(np.asarray(scene.rng_key), np.asarray(state._rng_key))


@pytest.mark.parametrize("ticks", [1, 2, 4])
def test_physics_matches_the_training_schedule(sim, chem, ticks) -> None:
    """Rates passed as an array give the same cells as the static training rates, with no new compile."""
    sim.control({"action": "clear_agents"})
    sim.control({"action": "set", "physics_ticks": ticks})
    compiled = sim.status()["compile_count"]
    for _ in range(3):
        state = sim._state
        key = jax.random.split(state._rng_key, 3)[2]
        expected = run_ticks(state._cells, chem, key, state._tick, ticks, rates=pass_rates_for_ticks(ticks))
        sim.step_once()
        _assert_same(state._cells, expected)
    assert sim.status()["compile_count"] == compiled


def test_export_does_not_starve_while_the_world_runs(sim) -> None:
    sim.control({"action": "set", "max_tps": 60.0})
    sim.start()
    try:
        sim.control({"action": "resume"})
        first = sim.status()["step"]
        _wait_for(lambda: sim.status()["step"] > first)
        for _ in range(3):
            started = time.monotonic()
            assert sim.export_scene_bytes()
            assert time.monotonic() - started < 10
    finally:
        sim.stop(timeout=10)
