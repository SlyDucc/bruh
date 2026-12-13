"""Run marked matter physics unit tests uncompiled (mail 346).

A test marked ``uncompiled`` runs inside ``jax.disable_jit()``, so a
tiny-grid rule check triggers no compile. Tests marked ``compiled``
(the world-level jit-eager and vmap tests) or ``slow`` (compile-time
guards and curriculum gates) run with compiling enabled.
"""

import jax
import pytest


@pytest.fixture(autouse=True)
def _uncompiled_physics(request: pytest.FixtureRequest):
    """Disable jit for this test unless it is marked compiled or slow."""
    if "compiled" in request.keywords or "slow" in request.keywords:
        yield
        return
    if "uncompiled" not in request.keywords:
        yield
        return
    with jax.disable_jit():
        yield
