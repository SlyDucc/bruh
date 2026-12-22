"""Runs the brains of the living sandbox agents, batched where possible."""

from __future__ import annotations

import logging

import jax
import jax.numpy as jnp

from evolutionary_neural_networks.brains.io import BrainObs
from evolutionary_neural_networks.matter.agents.actions import n_actions_for

logger = logging.getLogger(__name__)


class SandboxBrainRunner:
    """Turn agent senses into action logits and update each slot's carry."""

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
