"""Runs sandbox physics ticks and agent steps for the simulation."""

from __future__ import annotations

import logging
import time

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.io import BrainObs
from evolutionary_neural_networks.matter.agents.actions import apply_actions, n_actions_for
from evolutionary_neural_networks.matter.agents.bodies import Bodies, BodyConfig, apply_body_effects, resolve_burial
from evolutionary_neural_networks.matter.agents.senses import sense_all
from evolutionary_neural_networks.matter.cells import Cells
from evolutionary_neural_networks.matter.step import DEFAULT_PASSES, run_ticks

logger = logging.getLogger(__name__)


def _empty_bodies(count: int, cfg: BodyConfig) -> Bodies:
    """Return `count` dead body slots at the origin (mirror of slice 1 `empty_bodies`)."""
    return Bodies(
        pos=jnp.zeros((count, 3), jnp.int32),
        oxygen=jnp.ones((count,), jnp.float32),
        facing=jnp.zeros((count,), jnp.int32),
        energy=jnp.full((count,), cfg.initial_energy, jnp.float32),
        health=jnp.full((count,), cfg.max_health, jnp.float32),
        body_temp=jnp.full((count,), cfg.initial_temp, jnp.float32),
        grounded=jnp.zeros((count,), jnp.bool_),
        inv_mat=jnp.zeros((count, cfg.inventory_size), jnp.uint8),
        inv_temp=jnp.zeros((count, cfg.inventory_size), jnp.bfloat16),
        inv_age=jnp.zeros((count, cfg.inventory_size), jnp.uint8),
        inv_burn=jnp.zeros((count, cfg.inventory_size), jnp.uint8),
        inv_has=jnp.zeros((count, cfg.inventory_size), jnp.bool_),
        alive=jnp.zeros((count,), jnp.bool_),
    )


def _widen_inventory(bodies: Bodies, size: int) -> Bodies:
    """Append empty inventory slots up to `size`. A wider inventory stays as it is."""
    extra = size - int(bodies.inv_has.shape[1])
    if extra <= 0:
        return bodies
    names = ("inv_mat", "inv_temp", "inv_age", "inv_burn", "inv_has")
    return bodies.replace(**{name: jnp.pad(getattr(bodies, name), ((0, 0), (0, extra))) for name in names})


def _resize_bodies(bodies: Bodies, count: int, inventory_size: int) -> Bodies:
    """Pad with dead slots or truncate `bodies` to `count` slots, each with at least `inventory_size` item slots."""
    bodies = _widen_inventory(bodies, inventory_size)
    current = int(np.asarray(bodies.pos).shape[0])
    if current == count:
        return bodies

    def fix(arr):
        values = np.asarray(arr)
        if current < count:
            pad = [(0, count - current)] + [(0, 0)] * (values.ndim - 1)
            values = np.pad(values, pad)
        else:
            values = values[:count]
        return jnp.asarray(values, dtype=values.dtype)

    fields = {
        name: None if getattr(bodies, name) is None else fix(getattr(bodies, name))
        for name in Bodies.__dataclass_fields__
    }
    return Bodies(**fields)


class SandboxRunner:
    """Physics tick loop, brain execution, and step engine for `SandboxSimulation`."""

    def __init__(self, state):
        self._state = state

    def _brain_apply(self, slot: int, brain):
        """Return a jitted `brain.apply`, shared by every brain of the same kind; eager apply is slow."""
        kind = self._state._kinds[slot] or "random"
        key = (kind, type(brain))
        with self._state._fn_lock:
            fn = self._state._brain_fns.get(key)
            if fn is None:
                fn = self._state.view._make_counted_jit(brain.apply, f"brain:{kind}")
                self._state._brain_fns[key] = fn
        return fn

    def _brain_vmap_apply(self, kind: str, brain):
        """Return a counted jit of `vmap(brain.apply)` over the fixed capacity, or None if it failed before."""
        key = (kind, type(brain))
        if key in self._state._brain_vmap_bad:
            return None
        with self._state._fn_lock:
            fn = self._state._brain_vmap_fns.get(key)
            if fn is None:
                fn = self._state.view._make_counted_jit(jax.vmap(brain.apply, in_axes=(0, 0, 0)), f"brain:{kind}")
                self._state._brain_vmap_fns[key] = fn
        return fn

    def _get_physics_fn(self, shape):
        """Return the counted physics jit `fn(cells, key, start_tick, n_ticks, rates)` for one `(passes, shape)`.

        `_enabled_rates` gives the rates. The tick count and the rates are traced arguments, so
        `matter.step.run_ticks` runs every tick of a step as one `fori_loop` in one device call, bit-identical
        to looping `run_tick`, and changing `physics_ticks` or a rate never recompiles. On a GPU the pass rates
        gate by select instead of `lax.cond` (same cells, no device-to-host round trip per pass).
        """
        shape_key = tuple(int(s) for s in shape)
        cache_key = (self._state._pass_enabled, shape_key)
        with self._state._fn_lock:
            fn = self._state._phys_fns.get(cache_key)
            if fn is None:
                passes = tuple(p for p, on in zip(DEFAULT_PASSES, self._state._pass_enabled, strict=False) if on)
                chem = self._state._chem
                select = jax.default_backend() == "gpu"

                def run(c, k, t, n, rates):
                    return run_ticks(c, chem, k, t, n, passes=passes, rates=rates, select_rates=select)

                fn = self._state.view._make_counted_jit(run, "physics")
                self._state._phys_fns[cache_key] = fn
        return fn

    def _enabled_rates(self) -> jnp.ndarray:
        """Return the rates of the enabled passes, in the pass order of `_get_physics_fn`."""
        pairs = zip(self._state._pass_rates, self._state._pass_enabled, strict=True)
        return jnp.asarray([rate for rate, on in pairs if on], jnp.int32)

    def _physics_loop_locked(self, cells: Cells, key, tick: int, n_ticks: int):
        """Run `n_ticks` physics ticks in one device call, yielding first to any waiting edit. Step lock held.

        Returns `(cells, final_tick, aborted, yielded)`. A waiting edit gets the
        step lock before the physics call, on the cells committed so far, so it
        applies to this step's physics; `aborted` means the scene generation
        changed during the yield (reset, preset, restore, or import) and the
        caller must not commit its stale state.
        """
        fn = self._get_physics_fn(cells.material.shape)
        current = cells
        current_tick = int(tick)
        yielded = False
        if int(n_ticks) <= 0:
            return current, current_tick, False, yielded
        if self._state._edits_waiting > 0:
            self._state._cells = current
            self._state._tick = current_tick
            gen = self._state._scene_gen
            self._state._yield_step_lock()
            yielded = True
            if self._state._scene_gen != gen:
                return current, current_tick, True, yielded
            current = self._state._cells
            current_tick = int(self._state._tick)
            fn = self._get_physics_fn(current.material.shape)  # the edit may have changed the enabled passes
        start, count = jnp.asarray(current_tick, jnp.int32), jnp.asarray(int(n_ticks), jnp.int32)
        current = fn(current, key, start, count, self._enabled_rates())
        return current, current_tick + int(n_ticks), False, yielded

    def _agent_jits(self) -> tuple:
        """Jit sense, actions, and the fused effects-plus-metrics body once, under the counted wrapper."""
        if self._state._agent_fns is None:
            chem, cfg = self._state._chem, self._state._body_cfg

            def effects(bodies_1, cells_2, energy_before, health_before, expected_cost):
                bodies_2, crush_dmg = resolve_burial(bodies_1, cells_2, chem, cfg)
                bodies_3, reward_delta = apply_body_effects(
                    bodies_2, cells_2, chem, cfg, energy_before, health_before, expected_cost, crush_dmg
                )
                raw_eat = jnp.maximum(bodies_3.energy - energy_before + expected_cost, jnp.float32(0.0))
                food_eaten = jnp.where(bodies_3.health < health_before, jnp.float32(0.0), raw_eat)
                alive_count = bodies_3.alive.sum()
                denom = jnp.maximum(alive_count.astype(jnp.float32), jnp.float32(1.0))
                zero = jnp.float32(0.0)
                metrics = (
                    alive_count,
                    jnp.where(bodies_3.alive, bodies_3.energy, zero).sum() / denom,
                    jnp.where(bodies_3.alive, bodies_3.health, zero).sum() / denom,
                )
                return bodies_3, reward_delta, metrics, food_eaten

            self._state._agent_fns = (
                self._state.view._make_counted_jit(lambda c, b: sense_all(c, b, chem, cfg), "agents"),
                self._state.view._make_counted_jit(lambda c, b, lg, k: apply_actions(c, b, lg, chem, cfg, k), "agents"),
                self._state.view._make_counted_jit(effects, "agents"),
            )
        return self._state._agent_fns

    def _pad_logits(self, logits):
        """Pad the last axis with zeros, because scripted agents have no logits for extra signal channels."""
        logits = jnp.asarray(logits, dtype=jnp.float32)
        missing = n_actions_for(self._state._body_cfg) - logits.shape[-1]
        return jnp.pad(logits, [(0, 0)] * (logits.ndim - 1) + [(0, missing)]) if missing else logits

    def _brain_logits(self, alive, spatial, scalar, aim):
        """Return stacked `(capacity, actions)` logits, updating each alive slot's carry in `self._state._brains`.

        A group of at least two alive slots sharing one `(kind, brain type)` runs
        one cached vmapped apply over the fixed capacity (inactive slots filled
        from a donor slot and masked back); anything else falls back to per-slot
        jitted applies. The vmapped path is abandoned for a brain type that
        raises under `vmap`, so exotic brains keep the per-slot route.
        """
        alive_slots = [slot for slot in range(self._state._capacity) if alive[slot]]
        for slot in alive_slots:
            self._state._ensure_brain(slot)
        groups: dict = {}
        for slot in alive_slots:
            brain = self._state._brains[slot][0]
            groups.setdefault((self._state._kinds[slot] or "random", type(brain)), []).append(slot)
        best_key = None
        best_slots: list[int] = []
        for key, slots in groups.items():
            if len(slots) > len(best_slots):
                best_key, best_slots = key, slots
        if best_key is not None and len(best_slots) >= 2:
            stacked = self._brain_logits_vmap(best_key, best_slots, alive, spatial, scalar, aim)
            if stacked is not None:
                return stacked
        width = n_actions_for(self._state._body_cfg)
        logits = [jnp.zeros((width,), jnp.float32) for _ in range(self._state._capacity)]
        for slot in alive_slots:
            brain, params, carry = self._state._brains[slot]
            obs = BrainObs(
                spatial=spatial[slot],
                scalar=scalar[slot],
                aim_features=aim[slot],
                reward_delta=self._state._last_reward[slot],
                born=jnp.bool_(False),
            )
            action, new_carry = self._brain_apply(slot, brain)(params, carry, obs)
            logits[slot] = self._pad_logits(action.logits)
            self._state.update_carry(slot, new_carry)
        return jnp.stack(logits) if logits else jnp.zeros((0, width), jnp.float32)

    def _brain_logits_vmap(self, best_key, best_slots, alive, spatial, scalar, aim):
        """One vmapped brain pass over fixed capacity for the homogeneous group; None means use per-slot."""
        kind, _brain_type = best_key
        donor = best_slots[0]
        donor_brain, donor_params, donor_carry = self._state._brains[donor]
        vmap_fn = self._brain_vmap_apply(kind, donor_brain)
        if vmap_fn is None:
            return None
        group = set(best_slots)
        params_list = [self._state._brains[s][1] if s in group else donor_params for s in range(self._state._capacity)]
        carry_list = [self._state._brains[s][2] if s in group else donor_carry for s in range(self._state._capacity)]
        try:
            stacked_params = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *params_list)
            stacked_carry = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *carry_list)
            obs = BrainObs(
                spatial=spatial,
                scalar=scalar,
                aim_features=aim,
                reward_delta=self._state._last_reward,
                born=jnp.zeros((self._state._capacity,), jnp.bool_),
            )
            actions, new_carry = vmap_fn(stacked_params, stacked_carry, obs)
        except Exception:
            # Logged once per key: the bad set keeps this key off the batched path from now on.
            logger.warning("batched brain step failed for %s; using the per-slot path", best_key, exc_info=True)
            self._state._brain_vmap_bad.add(best_key)
            return None
        alive_arr = jnp.asarray(alive)

        def mask(new_leaf, old_leaf):
            shape = (self._state._capacity,) + (1,) * (new_leaf.ndim - 1)
            return jnp.where(alive_arr.reshape(shape), new_leaf, old_leaf)

        masked_carry = jax.tree_util.tree_map(mask, new_carry, stacked_carry)
        for slot in best_slots:
            self._state.update_carry(slot, jax.tree_util.tree_map(lambda a, s=slot: a[s], masked_carry))
        logits = jnp.where(alive_arr[:, None], self._pad_logits(actions.logits), jnp.float32(0.0))
        for slot in range(self._state._capacity):
            if not alive[slot] or slot in group:
                continue
            brain, params, carry = self._state._brains[slot]
            obs_slot = BrainObs(
                spatial=spatial[slot],
                scalar=scalar[slot],
                aim_features=aim[slot],
                reward_delta=self._state._last_reward[slot],
                born=jnp.bool_(False),
            )
            action, new_carry_slot = self._brain_apply(slot, brain)(params, carry, obs_slot)
            logits = logits.at[slot].set(self._pad_logits(action.logits))
            self._state.update_carry(slot, new_carry_slot)
        return logits

    def _agent_step_locked(self) -> dict | None:
        """One agent step (sense, brains, actions, physics, effects). Step lock held; None means aborted.

        With no living agents this is the physics-only fast path: the same
        `split(rng, 3)` discipline, but sense, actions, burial, and body
        effects never compile or run. With agents, edits preempt right after
        the action pass and before the physics call; a scene change during a
        yield aborts the step without committing stale state.
        """
        alive = np.asarray(self._state._bodies.alive, dtype=bool)
        if not alive.any():
            next_key, _discard, phys_key = jax.random.split(self._state._rng_key, 3)
            cells, final_tick, aborted, _yielded = self._physics_loop_locked(
                self._state._cells, phys_key, int(self._state._tick), int(self._state._physics_ticks)
            )
            if aborted:
                return None
            self._state._cells = cells
            self._state._tick = final_tick
            self._state._step += 1
            self._state._rng_key = next_key
            return {"alive_count": 0, "energy_mean": None, "health_mean": None}
        sense_fn, act_fn, effects_fn = self._agent_jits()
        spatial, scalar, aim = sense_fn(self._state._cells, self._state._bodies)
        stacked = self._brain_logits(alive, spatial, scalar, aim)
        next_key, act_key, phys_key = jax.random.split(self._state._rng_key, 3)
        energy_before = self._state._bodies.energy
        health_before = self._state._bodies.health
        cells_1, bodies_1, expected_cost = act_fn(self._state._cells, self._state._bodies, stacked, act_key)
        if self._state._edits_waiting > 0:
            self._state._cells = cells_1
            self._state.update_bodies(bodies_1)
            gen = self._state._scene_gen
            self._state._yield_step_lock()
            if self._state._scene_gen != gen:
                return None
            cells_1 = self._state._cells
            bodies_1 = self._state._bodies
        self._state.update_bodies(bodies_1)
        cells_2, final_tick, aborted, _yielded = self._physics_loop_locked(
            cells_1, phys_key, int(self._state._tick), int(self._state._physics_ticks)
        )
        if aborted:
            return None
        bodies_3, reward_delta, metrics, _food_eaten = effects_fn(
            self._state._bodies, cells_2, energy_before, health_before, expected_cost
        )
        alive_count, energy_mean, health_mean = metrics
        self._state._cells = cells_2
        self._state.update_bodies(bodies_3, reward_delta)
        self._state._tick = final_tick
        self._state._step += 1
        self._state._rng_key = next_key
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
        with self._state._step_lock:
            metrics = self._agent_step_locked()
            captured = None if metrics is None else self._state.publisher._capture_publish(metrics)
        if captured is not None:
            if publish:
                self._state.publisher._publish_captured(captured)
            else:
                self._state.publisher._record_metrics_captured(captured)
        elapsed = time.perf_counter() - started
        rate = 1.0 / max(elapsed, 1e-6)
        with self._state._lock:
            self._state._compiled = True
            self._state._last_step_ms = round(elapsed * 1000.0, 1)
            self._state._sps = 0.8 * self._state._sps + 0.2 * rate if self._state._sps else rate
        return metrics is not None

    def _physics_once(self, n_ticks: int) -> None:
        """Run `n_ticks` physics-only ticks synchronously (step counter unchanged) and publish."""
        with self._state._step_lock:
            next_key, phys_key = jax.random.split(self._state._rng_key, 2)
            cells, final_tick, aborted, _yielded = self._physics_loop_locked(
                self._state._cells, phys_key, int(self._state._tick), int(n_ticks)
            )
            captured = None
            if not aborted:
                self._state._cells = cells
                self._state._tick = final_tick
                self._state._rng_key = next_key
                captured = self._state.publisher._capture_publish(None)
        if captured is not None:
            self._state.publisher._publish_captured(captured)
