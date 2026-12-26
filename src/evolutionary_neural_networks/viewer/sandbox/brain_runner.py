"""Runs the brains of the living sandbox agents, batched where possible."""

from __future__ import annotations

import logging

import jax
import jax.numpy as jnp

from evolutionary_neural_networks.matter.agents.actions import n_actions_for
from evolutionary_neural_networks.matter.world.brain_io import brain_step, observations
from evolutionary_neural_networks.viewer.sandbox.compile_tracker import CompileTracker
from evolutionary_neural_networks.viewer.sandbox.state import SandboxState, SlotBrain

logger = logging.getLogger(__name__)


class SandboxBrainRunner:
    """Turn agent senses into action logits and update each slot's carry. Runs with the step lock held."""

    def __init__(self, state: SandboxState, compiles: CompileTracker):
        self._state = state
        self._compiles = compiles
        self._indices = jax.device_put(tuple(range(state.capacity)))
        self._fns: dict = {}
        self._vmap_fns: dict = {}
        self._vmap_bad: set = set()

    def _brain_apply(self, slot: SlotBrain):
        """Select the observation row inside the shared jit so each slot uses one device call."""
        key = (slot.kind, type(slot.brain))
        if key not in self._fns:
            step = brain_step(slot.brain, self._state.body_cfg)

            def apply(params, carry, obs, index):
                return step(params, carry, jax.tree.map(lambda x: x[index], obs))

            self._fns[key] = self._compiles.jit(apply, f"brain:{slot.kind}")
        return self._fns[key]

    def _brain_vmap_apply(self, slot: SlotBrain):
        """Return a counted jit of `vmap(brain.apply)` over the fixed capacity, or None if it failed before."""
        key = (slot.kind, type(slot.brain))
        if key in self._vmap_bad:
            return None
        if key not in self._vmap_fns:
            body = jax.vmap(brain_step(slot.brain, self._state.body_cfg))
            self._vmap_fns[key] = self._compiles.jit(body, f"brain:{slot.kind}")
        return self._vmap_fns[key]

    def logits(self, alive, spatial, scalar, aim):
        """Return stacked `(capacity, actions)` logits, updating the carry of each alive slot.

        A group of at least two alive slots sharing one `(kind, brain type)` runs
        one cached vmapped apply over the fixed capacity (inactive slots filled
        from a donor slot and masked back); anything else falls back to per-slot
        jitted applies. The vmapped path is abandoned for a brain type that
        raises under `vmap`, so exotic brains keep the per-slot route.
        """
        obs = observations((spatial, scalar, aim), self._state.last_reward)
        slots = self._state.living_brains(alive)
        groups: dict = {}
        for index, slot in slots.items():
            groups.setdefault((slot.kind, type(slot.brain)), {})[index] = slot
        largest = max(groups.values(), key=len, default={})
        logits = self._logits_vmap(largest, alive, obs) if len(largest) >= 2 else None
        if logits is None:
            largest = {}
            rows = [jnp.zeros(n_actions_for(self._state.body_cfg), jnp.float32)] * self._state.capacity
        elif len(largest) == len(slots):
            return logits
        else:
            rows = list(jnp.unstack(logits))
        for index, slot in slots.items():
            if index in largest:
                continue
            action, carry = self._brain_apply(slot)(slot.params, slot.carry, obs, self._indices[index])
            rows[index] = action.logits
            self._state.update_carry(index, carry)
        return jnp.stack(rows)

    def _logits_vmap(self, group: dict[int, SlotBrain], alive, obs):
        """One vmapped brain pass over fixed capacity for the homogeneous group; None means use per-slot."""
        capacity = self._state.capacity
        donor = next(iter(group.values()))
        vmap_fn = self._brain_vmap_apply(donor)
        if vmap_fn is None:
            return None
        members = [group.get(index, donor) for index in range(capacity)]
        try:
            stacked_params = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *[slot.params for slot in members])
            stacked_carry = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *[slot.carry for slot in members])
            actions, new_carry = vmap_fn(stacked_params, stacked_carry, obs)
        except Exception:
            # Logged once per key: the bad set keeps this key off the batched path from now on.
            key = (donor.kind, type(donor.brain))
            logger.warning("batched brain step failed for %s; using the per-slot path", key, exc_info=True)
            self._vmap_bad.add(key)
            return None
        for index in group:
            self._state.update_carry(index, jax.tree_util.tree_map(lambda leaf, i=index: leaf[i], new_carry))
        return jnp.where(jnp.asarray(alive)[:, None], actions.logits, jnp.float32(0.0))
