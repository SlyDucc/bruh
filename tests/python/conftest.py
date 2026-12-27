"""Configure slow-test filtering, worker thread counts and duration reporting."""

import os

import pytest

# Separate worker processes already supply parallelism in the test suite.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ["ENN_RUN_INDEX"] = os.devnull  # Test runs must not appear in the viewer of this checkout.

pytest_plugins = [
    "_pytest_plugins.duration_gate",
    "_pytest_plugins.session_worlds",
]


def pytest_addoption(parser: pytest.Parser) -> None:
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
