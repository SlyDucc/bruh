"""Helpers for JaxLife's Action struct."""

from __future__ import annotations

import jax.numpy as jnp


# Number of action outputs logits_to_actions reads (indexes 0..6+2*MESSAGE_SIZE+4). JaxLife's LSTMBrain
# outputs one fewer, so its last action silently repeats the one before it (JAX clamps the index).
def action_logits_size(config: dict) -> int:
    return 7 + 2 * config["MESSAGE_SIZE"] + 5


ACTION_FIELDS = (
    "x_move",
    "y_move",
    "push",
    "eat",
    "hit",
    "reproduce",
    "message_other",
    "self_message",
    "other_message",
    "terrain_energy_gain",
    "terrain_move_cost",
    "terrain_push_cost",
    "terrain_message_cost",
    "terrain_reproduce_cost",
    "read_terrain_bit",
)

FOOD_ONLY_ACTIONS = ("x_move", "y_move", "eat", "reproduce")
SOCIAL_FOOD_ACTIONS = (*FOOD_ONLY_ACTIONS, "message_other", "self_message", "other_message")


def mask_actions(action, allowed: tuple[str, ...]):
    """Sets every action field that is not in `allowed` to zero (or False)."""
    unknown = set(allowed) - set(ACTION_FIELDS)
    if unknown:
        raise ValueError(f"unknown action fields: {sorted(unknown)}")
    return action.replace(
        **{f: jnp.zeros_like(jnp.asarray(getattr(action, f))) for f in ACTION_FIELDS if f not in allowed}
    )
