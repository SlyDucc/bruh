"""Load the optional physics library once for same-device CUDA comparisons."""

import os
from pathlib import Path

import jax
import pytest

from evolutionary_neural_networks.matter.cuda import register_cuda


@pytest.fixture(scope="session")
def cuda_library():
    library = os.environ.get("ENN_CUDA_LIBRARY")
    if not library or jax.default_backend() != "gpu":
        pytest.skip("set ENN_CUDA_LIBRARY and JAX_PLATFORMS=cuda to replay CUDA physics")
    register_cuda(Path(library))
