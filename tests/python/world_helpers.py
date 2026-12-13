"""Shared config and snapshot-state builders for the world test modules."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import pytest  # noqa: E402

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")

from evolutionary_neural_networks.world.config import food_world_config  # noqa: E402


def _config(**food):
    return food_world_config(food=food or None, num_agents=16, map_size=16, seed=0)


class _State:
    """The parts of WorldState that RandomFood.prepare and update use, with replace()."""

    def __init__(self, terrain, base_terrain, noise_angles=None):
        self.terrain, self.base_terrain = terrain, base_terrain
        self.noise_angles = terrain if noise_angles is None else noise_angles

    def replace(self, **kw):
        return _State(**{"terrain": self.terrain, "base_terrain": self.base_terrain, **kw})
