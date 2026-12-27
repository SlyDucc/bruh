"""Give each live sandbox test its own paused world."""

import pytest

from evolutionary_neural_networks.viewer.sandbox.sim import SandboxSimConfig, SandboxSimulation


@pytest.fixture
def sandbox_sim(chem):
    return SandboxSimulation(SandboxSimConfig(8, 8, 8, num_agents=8), chem=chem)
