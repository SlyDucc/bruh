"""Builds a JaxLife World with this project's map and brains swapped in."""

from __future__ import annotations

from evolutionary_neural_networks.brains.actions import FOOD_ONLY_ACTIONS
from evolutionary_neural_networks.brains.mixed import MixedBrain, keep_type_on_mutation


def brain_factories() -> dict:
    from agent_brains.lstm_brain import LSTMBrain  # JaxLife

    from evolutionary_neural_networks.brains.mlp import MLPBrain
    from evolutionary_neural_networks.brains.reference import GreedyBrain, RandomBrain, StillBrain

    return {"lstm": LSTMBrain, "mlp": MLPBrain, "random": RandomBrain, "still": StillBrain, "greedy": GreedyBrain}


def parse_shares(text: str) -> dict[str, float]:
    """Parses "lstm=0.5,mlp=0.5" (or "lstm") into {name: share}."""
    shares = {}
    for part in text.split(","):
        name, _, value = part.strip().partition("=")
        shares[name] = float(value) if value else 1.0
    known = brain_factories()
    unknown = set(shares) - set(known)
    if unknown:
        raise ValueError(f"unknown brain types {sorted(unknown)}; known: {sorted(known)}")
    return shares


def build_world(
    config: dict,
    *,
    food: bool,
    shares: dict[str, float] | None = None,
    allowed_actions: tuple[str, ...] | None = None,
):
    """A JaxLife World. With `food`, the RandomFood map and food-only actions; with `shares`, a MixedBrain.

    `allowed_actions` replaces the action mask (default: FOOD_ONLY_ACTIONS in the food world, none otherwise).
    """
    from world.world import World  # JaxLife

    from evolutionary_neural_networks.world.food import RandomFood

    world = World(config)
    if food:
        world.terrain.terrain = RandomFood(config)
        shares = shares or {"lstm": 1.0}  # the food-only action mask lives in MixedBrain
    if shares:
        factories = brain_factories()
        brains = {name: factories[name](config) for name in shares}
        if allowed_actions is None and food:
            allowed_actions = FOOD_ONLY_ACTIONS
        world.agent.network = MixedBrain(brains, shares, allowed_actions)
        keep_type_on_mutation(world.agent)
    return world
