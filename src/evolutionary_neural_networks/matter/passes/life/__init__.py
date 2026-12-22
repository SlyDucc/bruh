"""Life pass: light, age, and emit rules (ADR 0012, sections 2, 3, and 5).

The rules are in `docs/explanation/material-world-physics.md` ("Life and growth"). Each submodule documents the
details it fixes.

The implementations live in the `step`, `light`, `aging`, `plan`, and `emit` submodules. This module only re-exports
their public surface, so imports from `matter.passes.life` keep working.
"""

from .aging import stagger_ages
from .step import life_pass

__all__ = ["life_pass", "stagger_ages"]
