"""Runs sandbox physics ticks and agent steps for the simulation."""

from __future__ import annotations

import time

import numpy as np
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.scenarios.world import act_step, alive_means, settle_step
from evolutionary_neural_networks.scenarios.world.step import record_action_cost
from evolutionary_neural_networks.sim_adapter.agents.senses import sense_all
from evolutionary_neural_networks.sim_adapter.cells import Cells
from evolutionary_neural_networks.sim_adapter.step import DEFAULT_PASSES, run_ticks
from evolutionary_neural_networks.tensors import as_numpy
from evolutionary_neural_networks.viewer.sandbox.brain_runner import SandboxBrainRunner
from evolutionary_neural_networks.viewer.sandbox.publish import SandboxPublisher
from evolutionary_neural_networks.viewer.sandbox.run_control import RunControl
from evolutionary_neural_networks.viewer.sandbox.state import SandboxState
from evolutionary_neural_networks.viewer.sandbox.step_gate import StepGate


class SandboxRunner:
    """Step engine for `SandboxSimulation`."""

    def __init__(
        self,
        state: SandboxState,
        gate: StepGate,
        run: RunControl,
        brains: SandboxBrainRunner,
        publisher: SandboxPublisher,
    ):
        self._state = state
        self._gate = gate
        self._run = run
        self._brains = brains
        self._publisher = publisher

    def _let_edits_in(self, cells: Cells) -> Cells | None:
        """Let waiting edits change the `cells` of the unfinished step. Step lock held.

        Returns the cells to go on with, or None when another world replaced this one (reset, preset, restore, or
        import), so the caller must not commit its stale state.
        """
        if not self._gate.edit_waiting:
            return cells
        self._state.store_cells(cells)
        scene_gen = self._state.scene_gen
        self._gate.yield_inside_step()
        return self._state.cells if self._state.scene_gen == scene_gen else None

    def _run_physics(self, cells: Cells, key: torch.Tensor, n_ticks: int) -> Cells | None:
        """Read the schedule after waiting edits, and abort when a new scene replaces the world."""
        current = self._let_edits_in(cells)
        if current is None:
            return None
        passes, rates = [], []
        for name, rate, enabled in zip(DEFAULT_PASSES, self._state.pass_rates, self._state.pass_enabled, strict=True):
            if enabled:
                passes.append(name)
                rates.append(rate)
        return run_ticks(current, self._state.chem, key, self._state.tick, n_ticks, tuple(passes), tuple(rates))

    def _step_locked(self) -> dict | None:
        """One agent step. Step lock held. Returns its metrics, or None when a scene change aborted it."""
        alive = as_numpy(self._state.bodies.alive, dtype=bool)
        return self._agent_step(alive) if alive.any() else self._empty_step()

    def _empty_step(self) -> dict | None:
        """Step a world with no living agents: keep the same key split."""
        ticks = self._state.physics_ticks
        next_key, _, physics_key = rng.split(self._state.rng_key, 3)
        cells = self._run_physics(self._state.cells, physics_key, ticks)
        if cells is None:
            return None
        self._state.finish_step(cells, ticks, next_key)
        return {"alive_count": 0, "energy_mean": None, "health_mean": None}

    def _agent_step(self, alive: np.ndarray) -> dict | None:
        """Sense, think, act, run physics, and settle. Edits can come in after the actions and before the physics."""
        state = self._state
        chem, cfg = state.chem, state.body_cfg
        state.begin_step()
        spatial, scalar, aim = sense_all(state.cells, state.bodies, chem, cfg)
        logits = self._brains.logits(alive, spatial, scalar, aim)
        memories = {i: s.carry for i, s in state.living_brains(alive).items() if isinstance(s.carry, dict)}
        samples = aim.clone() if any("ret_input" in carry for carry in memories.values()) else None
        acted = act_step(state.cells, state.bodies, logits, chem, cfg, state.rng_key, samples)
        cells, bodies, expected_cost = acted.resolved[:3]
        for i, carry in memories.items():
            if samples is not None and "ret_input" in carry:
                carry = {**carry, "ret_input": samples[i]}
            state.update_carry(i, record_action_cost(carry, expected_cost[i], cfg))
        state.store_bodies(bodies)
        cells = self._let_edits_in(cells)
        if cells is None:
            return None
        ticks = state.physics_ticks
        cells = self._run_physics(cells, acted.physics_key, ticks)
        if cells is None:
            return None
        bodies, rewards = settle_step(
            state.bodies, cells, chem, cfg, acted.energy_before, acted.health_before, expected_cost
        )
        alive_count, energy_mean, health_mean = alive_means(bodies)
        state.finish_step(cells, ticks, acted.next_key, (bodies, rewards))
        return {"alive_count": alive_count, "energy_mean": energy_mean, "health_mean": health_mean}

    def step_once(self, publish: bool = True) -> bool:
        """Run one agent step synchronously; return False when a scene change aborted it.

        With `publish` the new snapshot is encoded after the step lock is
        released. Without it only the step's metrics row is recorded: a frame
        of several steps encodes just its last one. An aborted step (a reset,
        preset, restore, or import preempted it) publishes nothing, so the
        newer scene snapshot stands.
        """
        started = time.perf_counter()
        with self._gate.hold():
            metrics = self._step_locked()
            captured = None if metrics is None else self._publisher.capture(metrics)
        if captured is not None:
            if publish:
                self._publisher.publish(captured)
            else:
                self._publisher.record_metrics(captured)
        self._run.record_step(time.perf_counter() - started)
        return metrics is not None

    def run_ticks_once(self, n_ticks: int) -> None:
        """Run `n_ticks` physics-only ticks synchronously (step counter unchanged) and publish."""
        with self._gate.hold():
            next_key, physics_key = rng.split(self._state.rng_key)
            cells = self._run_physics(self._state.cells, physics_key, n_ticks)
            if cells is None:
                return
            self._state.finish_physics(cells, n_ticks, next_key)
            captured = self._publisher.capture()
        self._publisher.publish(captured)
