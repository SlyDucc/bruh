"""Shared config and genome-file builders for the replay test modules."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.3")

import jax  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")

from evolutionary_neural_networks import snapshot  # noqa: E402
from evolutionary_neural_networks.bench.arena import Arena  # noqa: E402
from evolutionary_neural_networks.world.config import food_world_config  # noqa: E402


def _config():
    return food_world_config(num_agents=16, map_size=16)


def _genome_file(tmp_path, brain, benchmark="food-v1", copies=3, run="es-run"):
    """A genome file in tmp_path/<run>/genomes.npz whose rows are copies of one template genome."""
    import jax.numpy as jnp

    d = tmp_path / run
    d.mkdir(parents=True, exist_ok=True)
    arena = Arena(_config(), (brain,), steps=10, benchmark=benchmark)
    template = arena.template(jax.random.PRNGKey(0))
    params = template["params"][brain]
    stacked = jax.tree.map(lambda x: jnp.stack([x] * copies), params)
    rows = {"params": {brain: stacked}, "type": np.zeros(copies, np.int32)}
    agents = [{"slot": i, "type": brain, "food": 0.0} for i in range(copies)]
    path = snapshot.save_genomes(d / "genomes.npz", _config(), [brain], rows, agents, meta={"benchmark": benchmark})
    return path, template, params
