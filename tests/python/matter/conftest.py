"""Load the optional physics library once for same-device CUDA comparisons."""

import os
from pathlib import Path

import jax
import pytest
from matter_physics import native

from evolutionary_neural_networks.matter.cuda import register_cuda


@pytest.fixture(scope="session")
def sim_cuda():
    library = os.environ.get("ENN_CUDA_LIBRARY")
    if not library or jax.default_backend() != "gpu":
        pytest.skip("set ENN_CUDA_LIBRARY and JAX_PLATFORMS=cuda to replay CUDA physics")
    register_cuda(Path(library))


@pytest.fixture(scope="module", name="cuda_library")
def individual_cuda_handlers(sim_cuda):
    with native.reference():
        yield
