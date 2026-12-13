"""Run marked matter physics unit tests uncompiled (mail 346).

DEPRECATED compatibility shim (round-3 S0): kept unchanged until S1/S2 drop the marks.

A test marked ``uncompiled`` runs inside ``jax.disable_jit()``, so a
tiny-grid rule check triggers no compile. Tests marked ``compiled``
or ``slow`` run with compiling enabled.

Round-3 S0 (brief 372 section 3B) keeps this fixture, unchanged in
name and behaviour, because the marks it serves have not migrated yet:
deleting it in S0 would silently re-enable compilation inside every
still-marked test on main. Slices S1/S2 remove the marks file by file
onto the canonical session fixtures in ``tests/python/conftest.py``;
the last slice to drop a mark must delete this fixture.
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
