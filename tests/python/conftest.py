"""Pytest wiring for Python tests: JAX setup, slow-mark filtering, and internal plugins."""

from __future__ import annotations

import os

import pytest
from _pytest_plugins.jax_cache import CACHE_DIR, ROOT, setup_jax_environment

setup_jax_environment()
os.environ["ENN_RUN_INDEX"] = os.devnull  # Test runs must not appear in the viewer of this checkout.

pytest_plugins = [
    "_pytest_plugins.duration_gate",
    "_pytest_plugins.session_worlds",
]

__all__ = ["CACHE_DIR", "ROOT", "pytest_plugins"]


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add the --runslow and --strict-duration options for the python tests."""
    parser.addoption("--runslow", action="store_true", help="run tests marked slow")
    parser.addoption("--strict-duration", action="store_true", help="fail non-slow tests over the fail limit")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip slow-marked tests unless --runslow was given."""
    if config.getoption("--runslow"):
        return
    skip_slow = pytest.mark.skip(reason="slow; run with --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)
