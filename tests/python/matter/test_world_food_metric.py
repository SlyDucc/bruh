"""Tests for the unclipped food metric in `matter/world.py` (ADR 0013).

A stub brain emits the genome rows as its logits, so one jitted
`step_world` graph serves every case on a 4 by 4 by 4 grid with
zero physics ticks. The metric is read in the action phase, before
any physics tick runs, and rot's health hit lands there too, so
zero ticks keep both readings while dropping every cell pass from
the compiled graph. Eating fruit at full energy still reports the
full 60 energy. Eating rot reports zero.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.io import BrainAction
from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.world import WorldConfig, init_world, run_steps, step_world

CATALOG_DIR = Path(__file__).resolve().parents[3] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
EAT = 8  # interact index 1 inside logits 7..12
_STEP_JIT: dict = {}


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog(CATALOG_DIR)


class _GenomeLogitBrain:
    """A stub brain whose genome rows are the logits it emits."""

    def initialize_carry(self, key, obs):
        return jnp.zeros((), jnp.int32)

    def apply(self, genome, carry, obs):
        return BrainAction(logits=genome), carry


def _eat_logits() -> np.ndarray:
    """Return logits that pick the eat interact choice and aim forward."""
    logits = np.zeros(13, dtype=np.float32)
    logits[7:13] = -1.0
    logits[EAT] = 1.0
    return logits


def _cells(chem: Chemistry, placements: dict) -> object:
    """Return initial cells with named materials placed at coordinates."""
    cells = initial_cells(Config(4, 4, 4), chem)
    material = np.array(cells.material)
    for coord, name in placements.items():
        material[coord] = chem.names.index(name)
    return cells.replace(material=jnp.asarray(material, dtype=jnp.uint8))


def _run_one(chem, placements, positions, logits, energy, health, alive=None):
    """Run one jitted world step and return state, genomes, and metrics.

    Zero physics ticks and the 4-cubed grid shrink the compiled
    graph (the giant-graph row was 6.6 s on the 8-cubed one-tick
    version): `food_eaten` and the eat toxicity hit are both fixed
    in the action phase, before `run_ticks` runs.
    """
    brain = _GenomeLogitBrain()
    count = len(positions)
    cfg = WorldConfig(grid=Config(4, 4, 4), max_agents=count, physics_ticks=0)
    state = init_world(
        cfg,
        chem,
        brain,
        jax.random.PRNGKey(0),
        spawn_pos=np.asarray(positions, dtype=np.int32),
        cells=_cells(chem, placements),
    )
    bodies = state.bodies.replace(
        energy=jnp.asarray(energy, jnp.float32),
        health=jnp.asarray(health, jnp.float32),
        alive=jnp.asarray(alive or [True] * count, jnp.bool_),
    )
    state = state.replace(bodies=bodies)
    genomes = jnp.asarray(np.stack([logits] * count))
    if count not in _STEP_JIT:
        _STEP_JIT[count] = jax.jit(lambda s, g: step_world(s, g, chem, brain, cfg))
    new_state, metrics = _STEP_JIT[count](state, genomes)
    return cfg, brain, state, genomes, new_state, metrics


@pytest.mark.slow
def test_fruit_at_max_energy_reports_full_food(chem: Chemistry) -> None:
    """Fruit eaten at max energy reports 60 even though energy stays clipped."""
    _, _, _, _, new_state, metrics = _run_one(
        chem,
        {(1, 1, 2): "rock", (2, 2, 2): "fruit"},
        [(1, 2, 2)],
        _eat_logits(),
        [150.0],
        [100.0],
    )
    assert metrics["food_eaten"].shape == (1,)
    assert float(metrics["food_eaten"][0]) == pytest.approx(60.0, abs=1e-4)
    assert float(new_state.bodies.energy[0]) <= 150.0


def test_rot_reports_zero_food(chem: Chemistry) -> None:
    """Toxic rot lowers health during eating, so the food metric stays zero."""
    _, _, _, _, new_state, metrics = _run_one(
        chem,
        {(1, 1, 2): "rock", (2, 2, 2): "rot"},
        [(1, 2, 2)],
        _eat_logits(),
        [50.0],
        [100.0],
    )
    assert float(metrics["food_eaten"][0]) == pytest.approx(0.0, abs=1e-6)
    assert float(new_state.bodies.health[0]) < 100.0


@pytest.mark.slow
def test_no_eat_zero_and_alive_matches(chem: Chemistry) -> None:
    """Idle and dead agents eat nothing, and `alive` matches the final bodies."""
    zero_logits = np.zeros(13, dtype=np.float32)
    cfg, brain, state, genomes, new_state, metrics = _run_one(
        chem,
        {(1, 1, 2): "rock", (2, 1, 1): "rock"},
        [(1, 2, 2), (2, 2, 1)],
        zero_logits,
        [100.0, 100.0],
        [100.0, 100.0],
        alive=[True, False],
    )
    assert [float(v) for v in metrics["food_eaten"]] == pytest.approx([0.0, 0.0], abs=1e-6)
    np.testing.assert_array_equal(np.asarray(metrics["alive"]), np.asarray(new_state.bodies.alive))
    _, last = run_steps(state, genomes, chem, brain, cfg, jnp.asarray(2, jnp.int32))
    assert last["food_eaten"].shape == (2,)
    assert float(last["food_eaten"].sum()) == pytest.approx(0.0, abs=1e-6)
    assert last["alive"].shape == (2,)
