"""Keep the old import paths of moved scenario modules working.

An old path gives the same module object as the new path, so module state and test patches stay shared.
Tests: `tests/python/scenarios/test_moved_modules.py`.
"""

from __future__ import annotations

import importlib
import sys
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec

_PACKAGE = __name__.rpartition(".")[0]

# Old module path to new module path, both relative to the `scenarios` package.
MOVED = {
    "tasks.ecosystem": "environments.ecosystem",
    "sweep_params": "environments.sweep_params",
    "building_eval": "evaluation.building",
    "comm_eval": "evaluation.comm",
    "competitive_eval": "evaluation.competitive",
    "foraging_eval": "evaluation.foraging",
    "foraging_summary": "evaluation.foraging_summary",
    "lifetime_eval": "evaluation.lifetime",
    "stage2_eval": "evaluation.stage2",
    "stage3_eval": "evaluation.stage3",
    "vision_ablation": "evaluation.vision_ablation",
    "capacity": "evolution.capacity",
    "evolve": "evolution.evolve",
    "placement": "evolution.placement",
    "population": "evolution.population",
    "selection": "evolution.selection",
    "chunked_rollout": "runner.chunked_rollout",
    "result_writer": "runner.result_writer",
    "run_manifest": "runner.run_manifest",
    "run_record": "runner.run_record",
    "stage1_defaults": "runner.stage1_defaults",
    "stage_cli": "runner.stage_cli",
    "stage_runner": "runner.stage_runner",
    "grid_ops": "tasks.grid_ops",
}


class _MovedModules(MetaPathFinder, Loader):
    """Resolve an old module path to the module at its new path."""

    def find_spec(self, fullname, path=None, target=None):
        package, _, name = fullname.partition(f"{_PACKAGE}.")
        return ModuleSpec(fullname, self) if not package and name in MOVED else None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        # The import system returns whatever `sys.modules` holds after this call.
        name = module.__name__
        sys.modules[name] = importlib.import_module(f"{_PACKAGE}.{MOVED[name.removeprefix(f'{_PACKAGE}.')]}")


def install() -> None:
    """Register the old paths once."""
    if not any(isinstance(finder, _MovedModules) for finder in sys.meta_path):
        sys.meta_path.append(_MovedModules())
