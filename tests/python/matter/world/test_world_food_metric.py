"""Tests for the unclipped food metric in `matter/world/step.py` (ADR 0013).

All cases run one `canonical_step_logit` step (session fixture: 8x8x8, 2 agents,
1 physics tick, genome rows emitted as logits). The metric is read in the action
phase, before the physics tick runs, so one tick keeps both readings. Eating fruit at full energy
still reports the full 60 (the catalog fruit energy, flag independent). Eating
rot reports zero.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.world import WorldConfig, init_world

pytestmark = pytest.mark.xdist_group("world")

EAT = 8  # interact index 1 inside logits 7..12
CFG = WorldConfig(
    grid=Config(8, 8, 8), max_agents=2, physics_ticks=1, use_pass_rates=True
)  # CANONICAL_WORLD_CFG mirror
POSITIONS = [(1, 2, 2), (2, 2, 1)]


def _eat_logits() -> np.ndarray:
    """Return logits that pick the eat interact choice and aim forward."""
    logits = np.zeros(13, dtype=np.float32)
    logits[7:13] = -1.0
    logits[EAT] = 1.0
    return logits


def _cells(chem, placements: dict):
    """Return canonical-grid initial cells with named materials placed at coordinates."""
    cells = initial_cells(CFG.grid, chem)
    material = np.array(cells.material)
    for coord, name in placements.items():
        material[coord] = chem.names.index(name)
    return cells.replace(material=jnp.asarray(material, dtype=jnp.uint8))


def _run_one(step_fn, chem, brain, placements, logits_pair, energy, health, alive):
    """Run one canonical logit step for the subject pair and return state, genomes, result."""
    state = init_world(
        CFG,
        chem,
        brain,
        jax.random.PRNGKey(0),
        spawn_pos=np.asarray(POSITIONS, dtype=np.int32),
        cells=_cells(chem, placements),
    )
    bodies = state.bodies.replace(
        energy=jnp.asarray(energy, jnp.float32),
        health=jnp.asarray(health, jnp.float32),
        alive=jnp.asarray(alive, jnp.bool_),
    )
    state = state.replace(bodies=bodies)
    genomes = jnp.asarray(np.stack(logits_pair))
    new_state, metrics = step_fn(state, genomes)
    return state, genomes, new_state, metrics


@pytest.mark.parametrize(("energy", "gain"), [(150.0, 0.0), (140.0, 10.0), (50.0, 59.65)])
def test_fruit_energy_gain(chem, canonical_logit_brain, canonical_step_logit, energy, gain) -> None:
    zero = np.zeros(13, dtype=np.float32)
    _state, _genomes, new_state, metrics = _run_one(
        canonical_step_logit,
        chem,
        canonical_logit_brain,
        {(1, 1, 2): "rock", (2, 2, 2): "fruit"},
        [_eat_logits(), zero],
        [energy, 100.0],
        [100.0, 100.0],
        [True, False],
    )
    assert metrics["food_eaten"].shape == (2,)
    np.testing.assert_array_equal(metrics["food_eaten"], [60.0, 0.0])
    np.testing.assert_allclose(metrics["food_energy_gain"], [gain, 0.0], atol=1e-4)
    assert float(new_state.bodies.energy[0]) == pytest.approx(energy + gain)


def test_failed_bites_earn_no_food(chem, canonical_logit_brain, canonical_step_logit) -> None:
    """Eating air and walking both incur costs that can leave a positive rounding error."""
    walk = np.zeros(13, dtype=np.float32)
    walk[1] = 1.0
    _state, _genomes, after, metrics = _run_one(
        canonical_step_logit,
        chem,
        canonical_logit_brain,
        {(1, 1, 2): "rock", (2, 1, 1): "rock"},
        [_eat_logits(), walk],
        [100.0, 100.0],
        [100.0, 100.0],
        [True, True],
    )
    np.testing.assert_allclose(after.bodies.energy, [99.65, 99.4])
    np.testing.assert_array_equal(metrics["food_eaten"], [0.0, 0.0])


def test_only_the_winner_gets_the_fruit(chem, canonical_logit_brain, canonical_step_logit) -> None:
    """Two agents eat the same target in one step."""
    turn_aim = _eat_logits()
    turn_aim[5] = 1.0
    _state, _genomes, after, metrics = _run_one(
        canonical_step_logit,
        chem,
        canonical_logit_brain,
        {(1, 1, 2): "rock", (2, 1, 1): "rock", (2, 2, 2): "fruit"},
        [_eat_logits(), turn_aim],
        [100.0, 100.0],
        [100.0, 100.0],
        [True, True],
    )
    winner = np.argmax(after.bodies.energy)
    assert float(after.bodies.energy[winner]) == 150.0
    np.testing.assert_array_equal(metrics["food_eaten"], np.where(np.arange(2) == winner, 60.0, 0.0))


def test_rot_reports_zero_food(chem, canonical_logit_brain, canonical_step_logit) -> None:
    """Toxic rot lowers health during eating, so the food metric stays zero."""
    zero = np.zeros(13, dtype=np.float32)
    _state, _genomes, new_state, metrics = _run_one(
        canonical_step_logit,
        chem,
        canonical_logit_brain,
        {(1, 1, 2): "rock", (2, 2, 2): "rot"},
        [_eat_logits(), zero],
        [50.0, 100.0],
        [100.0, 100.0],
        [True, False],
    )
    assert float(metrics["food_eaten"][0]) == pytest.approx(0.0, abs=1e-6)
    np.testing.assert_array_equal(metrics["food_energy_gain"], [0.0, 0.0])
    assert float(new_state.bodies.health[0]) < 100.0


def test_no_eat_zero_and_alive_matches(chem, canonical_logit_brain, canonical_step_logit) -> None:
    """Idle and dead agents eat nothing, and `alive` matches the final bodies (un-slowed)."""
    zero = np.zeros(13, dtype=np.float32)
    state, genomes, new_state, metrics = _run_one(
        canonical_step_logit,
        chem,
        canonical_logit_brain,
        {(1, 1, 2): "rock", (2, 1, 1): "rock"},
        [zero, zero],
        [100.0, 100.0],
        [100.0, 100.0],
        [True, False],
    )
    assert [float(v) for v in metrics["food_eaten"]] == pytest.approx([0.0, 0.0], abs=1e-6)
    np.testing.assert_array_equal(np.asarray(metrics["alive"]), np.asarray(new_state.bodies.alive))
    current, last = state, None
    for _ in range(2):
        current, last = canonical_step_logit(current, genomes)
    assert last["food_eaten"].shape == (2,)
    assert float(last["food_eaten"].sum()) == pytest.approx(0.0, abs=1e-6)
    assert last["alive"].shape == (2,)
