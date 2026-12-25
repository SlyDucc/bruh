"""Runs sandbox physics ticks and agent steps for the simulation."""

from __future__ import annotations

import logging
import threading
import time

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.agents.senses import sense_all
from evolutionary_neural_networks.matter.cells import Cells
from evolutionary_neural_networks.matter.step import DEFAULT_PASSES, run_ticks
from evolutionary_neural_networks.matter.world import act_step, alive_means, settle_step
from evolutionary_neural_networks.viewer.sandbox.brain_runner import SandboxBrainRunner
from evolutionary_neural_networks.viewer.sandbox.compile_tracker import CompileTracker
from evolutionary_neural_networks.viewer.sandbox.publish import SandboxPublisher
from evolutionary_neural_networks.viewer.sandbox.run_control import RunControl
from evolutionary_neural_networks.viewer.sandbox.state import SandboxState
from evolutionary_neural_networks.viewer.sandbox.step_gate import StepGate

logger = logging.getLogger(__name__)


class SandboxRunner:
    """Step engine for `SandboxSimulation`. It owns the compiled physics and agent functions."""

    def __init__(
        self,
        state: SandboxState,
        gate: StepGate,
        run: RunControl,
        compiles: CompileTracker,
        brains: SandboxBrainRunner,
        publisher: SandboxPublisher,
    ):
        self._state = state
        self._gate = gate
        self._run = run
        self._compiles = compiles
        self._brains = brains
        self._publisher = publisher
        self._physics_fns: dict = {}
        self._physics_fns_lock = threading.Lock()  # The warmup thread and a step can ask for the same function.
        self._agent_fns: tuple | None = None

    def _get_physics_fn(self, shape):
        """Return the counted physics jit `fn(cells, key, start_tick, n_ticks, rates)` for one `(passes, shape)`.

        `_enabled_rates` gives the rates. The tick count and the rates are traced arguments, so
        `matter.step.run_ticks` runs every tick of a step as one `fori_loop` in one device call, bit-identical
        to looping `run_tick`, and changing `physics_ticks` or a rate never recompiles. On a GPU the pass rates
        gate by select instead of `lax.cond` (same cells, no device-to-host round trip per pass).
        """
        enabled = self._state.pass_enabled
        cache_key = (enabled, tuple(int(s) for s in shape))
        with self._physics_fns_lock:
            fn = self._physics_fns.get(cache_key)
            if fn is None:
                passes = tuple(p for p, on in zip(DEFAULT_PASSES, enabled, strict=False) if on)
                chem = self._state.chem
                select = jax.default_backend() == "gpu"

                def run(c, k, t, n, rates):
                    return run_ticks(c, chem, k, t, n, passes=passes, rates=rates, select_rates=select)

                fn = self._compiles.jit(run, "physics")
                self._physics_fns[cache_key] = fn
        return fn

    def _enabled_rates(self) -> jnp.ndarray:
        """Return the rates of the enabled passes, in the pass order of `_get_physics_fn`."""
        pairs = zip(self._state.pass_rates, self._state.pass_enabled, strict=True)
        return jnp.asarray([rate for rate, on in pairs if on], jnp.int32)

    def warm_up(self) -> None:
        """Compile and dry-run the physics for one tick in the background without touching the world."""
        cells = self._state.cells
        self._compiles.begin_warmup("physics")
        try:
            fn = self._get_physics_fn(cells.material.shape)
            key = jax.random.PRNGKey(self._state.seed)
            out = fn(cells, key, jnp.asarray(0, jnp.int32), jnp.asarray(1, jnp.int32), self._enabled_rates())
            jax.block_until_ready(out)
        except Exception:
            logger.warning("sandbox physics warmup failed; compile state reset to idle", exc_info=True)
            self._compiles.abandon_warmup()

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

    def _run_physics(self, cells: Cells, key, n_ticks: int) -> Cells | None:
        """Run `n_ticks` physics ticks in one device call, after any waiting edit. None means aborted."""
        current = self._let_edits_in(cells)
        if current is None:
            return None
        fn = self._get_physics_fn(current.material.shape)  # After the edits: they can change the enabled passes.
        start, count = jnp.asarray(self._state.tick, jnp.int32), jnp.asarray(n_ticks, jnp.int32)
        return fn(current, key, start, count, self._enabled_rates())

    def _agent_jits(self) -> tuple:
        """Jit sense, actions, and the fused settle-plus-metrics body once, under the counted wrapper."""
        if self._agent_fns is None:
            chem, cfg = self._state.chem, self._state.body_cfg

            def settle(bodies_1, cells_2, energy_before, health_before, expected_cost):
                bodies_2, reward_delta = settle_step(
                    bodies_1, cells_2, chem, cfg, energy_before, health_before, expected_cost
                )
                return bodies_2, reward_delta, alive_means(bodies_2)

            self._agent_fns = (
                self._compiles.jit(lambda c, b: sense_all(c, b, chem, cfg), "agents"),
                self._compiles.jit(lambda c, b, lg, k: act_step(c, b, lg, chem, cfg, k), "agents"),
                self._compiles.jit(settle, "agents"),
            )
        return self._agent_fns

    def _step_locked(self) -> dict | None:
        """One agent step. Step lock held. Returns its metrics, or None when a scene change aborted it."""
        alive = np.asarray(self._state.bodies.alive, dtype=bool)
        return self._agent_step(alive) if alive.any() else self._empty_step()

    def _empty_step(self) -> dict | None:
        """Step a world with no living agents: the same key split, but no agent code compiles or runs."""
        ticks = self._state.physics_ticks
        next_key, _discard, physics_key = jax.random.split(self._state.rng_key, 3)
        cells = self._run_physics(self._state.cells, physics_key, ticks)
        if cells is None:
            return None
        self._state.finish_step(cells, ticks, next_key)
        return {"alive_count": 0, "energy_mean": None, "health_mean": None}

    def _agent_step(self, alive: np.ndarray) -> dict | None:
        """Sense, think, act, run physics, and settle. Edits can come in after the actions and before the physics."""
        state = self._state
        sense_fn, act_fn, settle_fn = self._agent_jits()
        state.begin_step()
        spatial, scalar, aim = sense_fn(state.cells, state.bodies)
        logits = self._brains.logits(alive, spatial, scalar, aim)
        acted = act_fn(state.cells, state.bodies, logits, state.rng_key)
        cells, bodies, expected_cost = acted.resolved
        state.store_bodies(bodies)
        cells = self._let_edits_in(cells)
        if cells is None:
            return None
        ticks = state.physics_ticks
        cells = self._run_physics(cells, acted.physics_key, ticks)
        if cells is None:
            return None
        bodies, rewards, (alive_count, energy_mean, health_mean) = settle_fn(
            state.bodies, cells, acted.energy_before, acted.health_before, expected_cost
        )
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
            next_key, physics_key = jax.random.split(self._state.rng_key, 2)
            cells = self._run_physics(self._state.cells, physics_key, n_ticks)
            if cells is None:
                return
            self._state.finish_physics(cells, n_ticks, next_key)
            captured = self._publisher.capture()
        self._publisher.publish(captured)
