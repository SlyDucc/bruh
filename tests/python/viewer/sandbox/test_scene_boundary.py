"""Check that a saved scene is one whole step, and that sandbox physics matches the training rates."""

import io
import threading
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.sandbox import load_scene
from evolutionary_neural_networks.matter.step import pass_rates_for_ticks, run_ticks
from evolutionary_neural_networks.matter.world import WorldConfig, WorldState, resolve_step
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


def test_reset_reuses_only_the_latest_pristine_preset(chem) -> None:
    sim = SandboxSimulation(SandboxSimConfig(8, 8, 8, preset="water_cycle", physics_ticks=1), chem=chem)
    state = sim._state
    original = state.cells
    saved = sim.export_scene_bytes()
    assert sim.step_once()
    edit = {"op": "paint", "x": 2, "y": 5, "z": 2, "material": chem.names.index("rock")}
    sim.control({"action": "edit", "edit": edit})
    sim.import_scene_bytes(sim.export_scene_bytes())
    sim.reset_state()
    assert state.cells is original
    assert sim.export_scene_bytes() == saved

    sim.reset_state(seed=7)
    assert state.seed == 7
    sim.reset_state(seed=42)
    assert state.cells is not original
    assert sim.export_scene_bytes() == saved
    state.load_preset("empty", state.grid, 42)
    assert not np.array_equal(state.cells.material, original.material)
    state.load_preset("empty", Config(12, 8, 8), 42)
    assert state.shape == (12, 8, 8)


@pytest.mark.parametrize("save", ["export", "snapshot"])
def test_save_during_a_step_waits_for_the_whole_step(sim, chem, monkeypatch, save) -> None:
    """The save starts after the agents act, and an edit makes the step release its lock before physics."""
    state = sim._state
    act = sim._runner._agent_jits()[1]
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
        _wait_for(lambda: sim._gate._boundary_waiting and sim._gate._edits_waiting)
        return result

    sense, _, effects = sim._runner._agent_fns
    monkeypatch.setattr(sim._runner, "_agent_fns", (sense, act_then_save, effects))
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


def _edit_during_step(sim, monkeypatch, edit, *, at_physics=False) -> None:
    """Run `edit` in the next step, where the step lets waiting edits in: after the actions, or before the physics."""
    gate, calls = sim._gate, []

    def run_edit():
        calls.append(None)
        if len(calls) == 1 + at_physics:
            gate._edits_waiting = 0
            edit()

    monkeypatch.setattr(gate, "yield_inside_step", run_edit)
    gate._edits_waiting = 1


@pytest.mark.parametrize("at_physics", [False, True])
def test_an_edit_or_reset_during_a_step(sim, chem, monkeypatch, at_physics) -> None:
    """The step keeps an edit that comes in, and a reset ends the step without a trace."""
    state, bedrock = sim._state, chem.names.index("bedrock")
    sim.control({"action": "clear_agents"})
    sim.control({"action": "spawn_agent", "kind": "random", "x": 2, "y": 5, "z": 2})

    def paint():
        state._cells = state._cells.replace(material=state._cells.material.at[5, 1, 5].set(bedrock))

    _edit_during_step(sim, monkeypatch, paint, at_physics=at_physics)
    assert sim.step_once()
    assert int(state._cells.material[5, 1, 5]) == bedrock

    _edit_during_step(sim, monkeypatch, lambda: sim._controls._reset_world(5), at_physics=at_physics)
    rows = len(sim.history())
    assert rows and not sim.step_once()
    status = sim.status()
    assert (status["step"], status["tick"], status["seed"]) == (0, 0, 5) and not sim.history()
    assert not np.asarray(state._bodies.alive).any()
    _assert_same(state._cells, state._preset_scene("plant_cycle", state._grid, 5).cells)

    monkeypatch.setattr(state, "_preset", None)  # A reset of a world without a preset has its own code.
    _edit_during_step(sim, monkeypatch, lambda: sim._controls._reset_world(6))
    assert not sim.step_once() and sim.status()["step"] == 0


def test_new_physics_ticks_wait_for_the_whole_step(sim, chem, monkeypatch) -> None:
    """A `set` that comes in before the physics must not give the step new rates with its old tick count."""
    sim.control({"action": "reset", "seed": 7})
    sim.control({"action": "set", "physics_ticks": 4})
    state, gate = sim._state, sim._gate
    key = jax.random.split(state._rng_key, 3)[2]
    expected = run_ticks(state._cells, chem, key, state._tick, 4, rates=pass_rates_for_ticks(4))
    run_physics, threads = sim._runner._run_physics, []

    def set_then_run(*args):
        threads.append(threading.Thread(target=sim.control, args=({"action": "set", "physics_ticks": 1},)))
        threads[0].start()
        _wait_for(lambda: gate._boundary_waiting or gate._edits_waiting or state._physics_ticks == 1)
        gate._edits_waiting += 1  # Another edit makes the step release its lock before the physics.
        threading.Timer(0.05, lambda: setattr(gate, "_edits_waiting", gate._edits_waiting - 1)).start()
        return run_physics(*args)

    monkeypatch.setattr(sim._runner, "_run_physics", set_then_run)
    assert sim.step_once()
    threads[0].join(30)
    _assert_same(state._cells, expected)
    assert state._pass_rates == pass_rates_for_ticks(1) and sim.status()["physics_ticks"] == 1


def test_each_step_without_agents_draws_new_random_numbers(sim) -> None:
    """The first empty step and standalone ticks reuse the populated step's physics without tracing."""
    sim.reset_state(42)
    state = sim._state
    assert not np.asarray(state.bodies.alive).any()
    keys = [np.asarray(state.rng_key)]
    for _ in range(2):
        with jax.no_tracing():
            assert sim.step_once()
        keys.append(np.asarray(state.rng_key))
    assert len({tuple(key) for key in keys}) == 3
    cells, tick, key = state.cells, state.tick, state.rng_key
    with jax.no_tracing():
        sim._runner.run_ticks_once(3)
    status = sim.status()
    assert (status["step"], status["tick"]) == (2, tick + 3)
    assert tuple(np.asarray(state.rng_key)) not in {tuple(key) for key in keys}
    next_key, physics_key = jax.random.split(key, 2)
    expected = run_ticks(cells, state.chem, physics_key, tick, 3, rates=state.pass_rates)
    _assert_same((state.cells, state.rng_key), (expected, next_key))


def test_agent_spawned_during_a_step_gets_no_reward_from_the_body_before_it(sim, monkeypatch) -> None:
    state = sim._state
    slot = 1
    bodies = state._bodies
    state._bodies = bodies.replace(energy=bodies.energy.at[slot].set(5.0), health=bodies.health.at[slot].set(0.0))
    sim.control({"action": "spawn_agent", "kind": "random", "slot": 0, "x": 2, "y": 5, "z": 2})

    spawn = {"kind": "random", "slot": slot, "x": 5, "y": 5, "z": 5}
    next_key = jax.random.split(state.rng_key, 3)[0]
    _edit_during_step(sim, monkeypatch, lambda: sim._controls._apply_spawn(spawn))
    assert sim.step_once()
    _assert_same(state.rng_key, next_key)
    assert bool(state._bodies.alive[slot]) and float(state._bodies.energy[slot]) > 5.0
    assert float(state._last_reward[slot]) == 0.0 and float(state._last_reward[0]) != 0.0
    sim.step_once()
    assert float(state._last_reward[slot]) != 0.0  # From the next step on, the agent learns from its own body.


def test_restore_drops_the_metrics_of_the_steps_after_the_snapshot(sim) -> None:
    sim.control({"action": "snapshot"})
    step = sim.status()["step"]
    for _ in range(2):
        sim.step_once()
    assert sim.history()[-1]["step"] == step + 2
    epoch = sim.status()["epoch"]
    assert sim.control({"action": "restore"})["epoch"] == epoch + 1  # The page drops its selection and its charts.
    assert sim.history()[-1]["step"] == step
    sim.step_once()
    assert [row["step"] for row in sim.history(step - 1)] == [step, step + 1]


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


def test_agent_step_matches_the_training_step(sim, chem, monkeypatch) -> None:
    """A sandbox step gives the cells, bodies, reward and next key that `resolve_step` gives in training."""
    sim.control({"action": "spawn_agent", "kind": "random", "x": 2, "y": 5, "z": 2})
    state = sim._state
    config = WorldConfig(
        grid=Config(*state._cells.material.shape),
        body=state._body_cfg,
        max_agents=state._capacity,
        physics_ticks=state._physics_ticks,
    )
    train_step = jax.jit(lambda world, logits: resolve_step(world, logits, None, chem, config)[0])
    seen = []
    brain_logits = sim._brains.logits
    monkeypatch.setattr(sim._brains, "logits", lambda *args: seen.append(brain_logits(*args)) or seen[-1])
    for _ in range(3):
        assert np.asarray(state._bodies.alive).any()
        before = WorldState(
            state._cells,
            state._bodies,
            None,
            state._last_reward,
            jnp.int32(state._tick),
            jnp.int32(state._step),
            state._rng_key,
        )
        assert sim.step_once()
        expected = train_step(before, seen[-1])
        _assert_same(
            (state._cells, state._bodies, state._last_reward, state._rng_key),
            (expected.cells, expected.bodies, expected.last_reward_delta, expected.key),
        )
        assert (state._tick, state._step) == (int(expected.tick), int(expected.step))
