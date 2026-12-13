"""Smoke test that the package imports and reports a version."""

import evolutionary_neural_networks


def test_version() -> None:
    assert evolutionary_neural_networks.__version__
