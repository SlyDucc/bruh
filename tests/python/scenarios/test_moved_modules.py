"""Check that the old import paths of moved scenario modules give the modules at the new paths."""

import importlib
import subprocess
import sys

import pytest

from evolutionary_neural_networks.scenarios._moved import MOVED

PACKAGE = "evolutionary_neural_networks.scenarios"


@pytest.mark.parametrize("old", sorted(MOVED))
def test_old_path_is_the_new_module(old: str) -> None:
    new_module = importlib.import_module(f"{PACKAGE}.{MOVED[old]}")
    assert importlib.import_module(f"{PACKAGE}.{old}") is new_module
    assert new_module.__name__ == new_module.__spec__.name == f"{PACKAGE}.{MOVED[old]}"


def test_old_import_statements_work_first_in_a_new_process() -> None:
    code = (
        f"from {PACKAGE} import foraging_eval\n"
        f"from {PACKAGE}.stage_runner import RunOptions\n"
        f"from {PACKAGE}.tasks import ecosystem\n"
        f"from {PACKAGE}.evaluation import foraging\n"
        "assert foraging_eval is foraging and foraging.RunOptions is RunOptions and ecosystem.material_id\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


def test_unknown_module_still_fails() -> None:
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(f"{PACKAGE}.no_such_module")
