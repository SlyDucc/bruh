"""Connect agent and world code to the standalone physics package and preserve previous import paths."""

import sys
from importlib import import_module

# Alias submodules too. Loading them a second time would create distinct Cells types and CUDA registries.
# See test_physics_imports_share_one_module in test_import_layers.py.
_PHYSICS_MODULES = (
    "biology",
    "biology.life",
    "biology.life.aging",
    "biology.life.emit",
    "biology.life.light",
    "biology.life.plan",
    "biology.life.step",
    "catalog",
    "cells",
    "chemistry",
    "chemistry.compile",
    "chemistry.fire",
    "chemistry.react",
    "chemistry.tables",
    "cuda",
    "environment",
    "fluids",
    "fluids.column",
    "fluids.diffusion",
    "fluids.flow",
    "fluids.parcels",
    "fluids.pipe",
    "fluids.pressure",
    "native",
    "physics",
    "physics.charge",
    "physics.heat",
    "physics.moisture",
    "physics.move",
    "physics.move.cuda",
    "physics.support",
    "provenance",
    "schema",
    "schema.base",
    "schema.checks",
    "schema.materials",
    "schema.reactions",
    "schema.records",
    "signals",
    "signals.fields",
    "step",
)

for _path in _PHYSICS_MODULES:
    _module = import_module(f"sim.{_path}")
    sys.modules[f"{__name__}.{_path}"] = _module
    if "." not in _path:
        globals()[_path] = _module
