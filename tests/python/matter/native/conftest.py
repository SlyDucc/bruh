"""Build the Rust physics once for the tests that compare it with the JAX passes."""

import shutil

import pytest
from filelock import FileLock
from matter_physics.chemistry import Chemistry, compile_catalog

from evolutionary_neural_networks.matter import native


@pytest.fixture(scope="session", autouse=True)
def native_library() -> None:
    if shutil.which("cargo") is None:
        pytest.skip("Cargo is not installed")
    with FileLock(native.CRATE_DIR / "target.lock"):
        native.build_library()


@pytest.fixture(scope="session")
def chem() -> Chemistry:
    return compile_catalog()
