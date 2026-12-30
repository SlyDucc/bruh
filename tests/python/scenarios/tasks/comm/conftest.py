"""Give communication tasks the same modified catalog within each test module."""

import pytest

from evolutionary_neural_networks.scenarios.tasks.comm import comm_chem


@pytest.fixture(scope="module")
def chem_c(chem):
    return comm_chem(chem)
