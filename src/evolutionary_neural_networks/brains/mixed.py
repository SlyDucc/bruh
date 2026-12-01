"""One population with several brain types, as JaxLife needs one genome shape for all agents.

Every genome holds the parameters of all brain types plus an int `type`. Every agent runs all brains and
keeps the action of its own type, so brain compute is the sum over types. A child keeps its parent's type
(`keep_type_on_mutation`); agents made from scratch get a type drawn from `shares`.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from evolutionary_neural_networks.brains.actions import mask_actions


class MixedBrain:
    """Duck-typed like the Flax brains JaxLife's Agent uses: initialize_carry, init, and apply."""

    def __init__(self, brains: dict[str, Any], shares: dict[str, float], allowed_actions: tuple[str, ...] | None):
        if set(brains) != set(shares):
            raise ValueError("brains and shares must name the same brain types")
        total = sum(shares.values())
        if total <= 0 or any(v < 0 for v in shares.values()):
            raise ValueError("shares must be non-negative with a positive sum")
        self.names = tuple(brains)
        self.brains = brains
        self.probs = jnp.array([shares[n] / total for n in self.names], jnp.float32)
        self.allowed_actions = allowed_actions

    def initialize_carry(self, rng, input_shape):
        keys = jax.random.split(rng, len(self.names))
        return {n: self.brains[n].initialize_carry(k, input_shape) for n, k in zip(self.names, keys, strict=True)}

    def init(self, rng, carry, obs):
        k_type, *keys = jax.random.split(rng, len(self.names) + 1)
        params = {n: self.brains[n].init(k, carry[n], obs) for n, k in zip(self.names, keys, strict=True)}
        brain_type = jax.random.choice(k_type, len(self.names), p=self.probs).astype(jnp.int32)
        return {"type": brain_type, "params": params}

    def apply(self, genome, carry, obs):
        outs = {n: self.brains[n].apply(genome["params"][n], carry[n], obs) for n in self.names}
        action = jax.tree.map(lambda *xs: jnp.stack(xs)[genome["type"]], *(outs[n][0] for n in self.names))
        if self.allowed_actions is not None:
            action = mask_actions(action, self.allowed_actions)
        return action, {n: outs[n][1] for n in self.names}


def keep_type_on_mutation(agent) -> None:
    """Wraps agent.mutate so a child keeps its parent's int brain type (JaxLife's mutate adds noise to every leaf)."""
    mutate = agent.mutate

    def mutate_keep_type(rng, parent_state):
        child = mutate(rng, parent_state)
        genome = {**child.genome_params, "type": parent_state.genome_params["type"]}
        return child.replace(genome_params=genome)

    agent.mutate = mutate_keep_type
