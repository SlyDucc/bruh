"""Provide repeatable small worlds for testing the PyTorch client."""

from functools import partial

import pytest
import torch


def _canonical_config():
    from evolutionary_neural_networks.scenarios.world import WorldConfig
    from evolutionary_neural_networks.sim_adapter.cells import Config

    return WorldConfig(grid=Config(8, 8, 8), max_agents=2, physics_ticks=1, use_pass_rates=True)


class _GenomeLogitBrain:
    """Stub brain emitting its genome row directly as logits (zeros means noop)."""

    def initialize_carry(self, key, obs):
        """Return a scalar zero carry (pattern from test_world_food_metric.py)."""
        return key.new_zeros((), dtype=torch.int32)

    def apply(self, genome, carry, obs):
        """Return the genome row as the action logits, carry unchanged."""
        from evolutionary_neural_networks.brains.io import BrainAction

        return BrainAction(logits=genome), carry


@pytest.fixture(scope="session")
def chem():
    """Return the shipped catalog compiled once for the whole session."""
    from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog

    return compile_catalog()


@pytest.fixture(scope="session")
def canonical_brain():
    """Return the small GrowingBrain (8 hidden slots, 6 init conns, no hormones).

    Spatial defaults stay: `sense_all` always emits `(A, 54, 10)` for any grid size.
    """
    from evolutionary_neural_networks.brains.growing import GrowingBrain
    from evolutionary_neural_networks.brains.io import matter_brain_config

    return GrowingBrain(matter_brain_config(GROW_HIDDEN_MAX=8, GROW_INIT_CONNS=6, GROW_HORMONES=0))


@pytest.fixture(scope="session")
def canonical_logit_brain():
    """Return the stub brain whose `(2, 13)` genome rows are emitted as logits."""
    return _GenomeLogitBrain()


@pytest.fixture(scope="session")
def canonical_step_world(chem, canonical_brain):
    from evolutionary_neural_networks.scenarios.world import step_world

    return partial(step_world, chem=chem, brain=canonical_brain, config=_canonical_config())


@pytest.fixture(scope="session")
def canonical_step_logit(chem, canonical_logit_brain):
    from evolutionary_neural_networks.scenarios.world import step_world

    return partial(step_world, chem=chem, brain=canonical_logit_brain, config=_canonical_config())


@pytest.fixture(scope="session")
def canonical_run_tick(chem):
    from evolutionary_neural_networks.sim_adapter.step import DEFAULT_PASS_RATES, run_tick

    return lambda cells, key, tick: run_tick(cells, chem, key, tick, rates=DEFAULT_PASS_RATES)
