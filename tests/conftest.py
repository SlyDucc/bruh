"""Supply the historical JAX physics to comparisons in a full checkout, without network access."""

import io
import os
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

ROOT = Path(__file__).resolve().parents[1]
REVISION = "004bdd89464abc8d7075b94648782acbbae68279"
PACKAGE = "src/evolutionary_neural_networks/matter"


def pytest_configure(config: pytest.Config) -> None:
    """Share one test checkout with xdist workers and remove it at the end of the session."""
    if os.environ.get("SIM_REFERENCE"):
        return
    archive = subprocess.run(["git", "archive", f"{REVISION}:{PACKAGE}"], cwd=ROOT, capture_output=True)
    if archive.returncode:
        raise pytest.UsageError(f"Set SIM_REFERENCE to the JAX package or run git fetch --depth=1 origin {REVISION}")
    checkout = TemporaryDirectory(prefix="bruh-jax-")
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as files:
        files.extractall(Path(checkout.name), filter="data")
    os.environ["SIM_REFERENCE"] = checkout.name

    def cleanup():
        os.environ.pop("SIM_REFERENCE", None)
        checkout.cleanup()

    config.add_cleanup(cleanup)
