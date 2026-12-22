"""Canonical lazy session fixtures for 8x8x8 matter passes, worlds, brains, and sandbox."""

from __future__ import annotations

import pytest


def _canonical_constants():
    """Build CANONICAL_GRID and CANONICAL_WORLD_CFG: 8x8x8, 2 agents, 1 tick, pass rates on."""
    from evolutionary_neural_networks.matter.cells import Config
    from evolutionary_neural_networks.matter.world import WorldConfig

    grid = Config(8, 8, 8)
    return grid, WorldConfig(grid=grid, max_agents=2, physics_ticks=1, use_pass_rates=True)


CANONICAL_GRID, CANONICAL_WORLD_CFG = _canonical_constants()


class _GenomeLogitBrain:
    """Stub brain emitting its genome row directly as logits (zeros means noop)."""

    def initialize_carry(self, key, obs):
        """Return a scalar zero carry (pattern from test_world_food_metric.py)."""
        import jax.numpy as jnp

        return jnp.zeros((), jnp.int32)

    def apply(self, genome, carry, obs):
        """Return the genome row as the action logits, carry unchanged."""
        from evolutionary_neural_networks.brains.io import BrainAction

        return BrainAction(logits=genome), carry


def _build_pass_jit(name: str, chem):
    """Return the jitted canonical wrapper for one pass name, closing over the session chem (never traced)."""
    import jax

    from evolutionary_neural_networks.matter.agents.actions import apply_actions
    from evolutionary_neural_networks.matter.agents.senses import sense_all
    from evolutionary_neural_networks.matter.biology.life import life_pass
    from evolutionary_neural_networks.matter.chemistry.fire import fire_pass
    from evolutionary_neural_networks.matter.chemistry.react import react_pass
    from evolutionary_neural_networks.matter.physics.charge import charge_pass
    from evolutionary_neural_networks.matter.physics.heat import heat_pass
    from evolutionary_neural_networks.matter.physics.move import move_pass
    from evolutionary_neural_networks.matter.physics.support import support_pass
    from evolutionary_neural_networks.matter.signals.fields import fields_pass

    body_cfg = CANONICAL_WORLD_CFG.body
    if name == "sense_all":
        return jax.jit(lambda cells, bodies: sense_all(cells, bodies, chem, body_cfg))
    if name == "apply_actions":
        return jax.jit(lambda cells, bodies, logits, key: apply_actions(cells, bodies, logits, chem, body_cfg, key))
    names = ("move", "support", "react", "heat", "fire", "charge", "life", "fields")
    fns = (move_pass, support_pass, react_pass, heat_pass, fire_pass, charge_pass, life_pass, fields_pass)
    pass_fn = dict(zip(names, fns, strict=True))[name]
    return jax.jit(lambda cells, key, phase, fn=pass_fn: fn(cells, chem, key, phase))


class _LazyPassJits(dict):
    """Session pass jits by name; each name is built and compiled on first access only."""

    def __init__(self, chem):
        """Store the session chem captured by every pass closure."""
        super().__init__()
        self._chem = chem

    def __missing__(self, name):
        """Build, cache, and return the jitted pass for `name` (KeyError if unknown)."""
        built = _build_pass_jit(name, self._chem)
        self[name] = built
        return built


@pytest.fixture(scope="session")
def chem():
    """Return the shipped catalog compiled once for the whole session."""
    from evolutionary_neural_networks.matter.chemistry import compile_catalog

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
def canonical_pass_jits(chem):
    """Return the lazy canonical pass jits by name (see `_build_pass_jit` signatures)."""
    return _LazyPassJits(chem)


@pytest.fixture(scope="session")
def canonical_step_world(chem, canonical_brain):
    """Return `jax.jit(step_world)` bound to the canonical config and GrowingBrain."""
    import jax

    from evolutionary_neural_networks.matter.world import step_world

    return jax.jit(lambda state, genomes: step_world(state, genomes, chem, canonical_brain, CANONICAL_WORLD_CFG))


@pytest.fixture(scope="session")
def canonical_step_logit(chem, canonical_logit_brain):
    """Return `jax.jit(step_world)` bound to the canonical config and the logit stub brain."""
    import jax

    from evolutionary_neural_networks.matter.world import step_world

    brain = canonical_logit_brain
    return jax.jit(lambda state, genomes: step_world(state, genomes, chem, brain, CANONICAL_WORLD_CFG))


@pytest.fixture(scope="session")
def canonical_run_tick(chem):
    """Return `jax.jit(run_tick)` with DEFAULT_PASSES and DEFAULT_PASS_RATES captured."""
    import jax

    from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES, DEFAULT_PASSES, run_tick

    return jax.jit(
        lambda cells, key, tick: run_tick(cells, chem, key, tick, passes=DEFAULT_PASSES, rates=DEFAULT_PASS_RATES)
    )


@pytest.fixture(scope="session")
def canonical_sandbox_sim(chem):
    """Return one paused 8x8x8 SandboxSimulation (8 agents, empty preset, no warmup).

    Reset it with `reset_state` between tests.
    """
    from evolutionary_neural_networks.viewer.sandbox.sim import SandboxSimConfig, SandboxSimulation

    config = SandboxSimConfig(size_x=8, size_y=8, size_z=8, num_agents=8, preset="empty", warmup=False)
    return SandboxSimulation(config, chem=chem)
