"""Distinguish gross food from energy retained after clipping and costs (ADR 0013)."""

import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.scenarios.world import WorldConfig, init_world
from evolutionary_neural_networks.sim_adapter.cells import Config, initial_cells

pytestmark = pytest.mark.xdist_group("world")

EAT = 8  # interact index 1 inside logits 7..12
CFG = WorldConfig(
    grid=Config(8, 8, 8), max_agents=2, physics_ticks=1, use_pass_rates=True
)  # CANONICAL_WORLD_CFG mirror
POSITIONS = [(1, 2, 2), (2, 2, 1)]


def _eat_logits() -> torch.Tensor:
    """Return logits that pick the eat interact choice and aim forward."""
    logits = torch.zeros(13)
    logits[7:13] = -1.0
    logits[EAT] = 1.0
    return logits


def _cells(chem, placements: dict):
    """Return canonical-grid initial cells with named materials placed at coordinates."""
    cells = initial_cells(CFG.grid, chem)
    material = cells.material.clone()
    for coord, name in placements.items():
        material[coord] = chem.names.index(name)
    return cells.replace(material=material)


def _run_one(step_fn, chem, brain, placements, logits_pair, energy, health, alive):
    """Run one canonical logit step for the subject pair and return state, genomes, result."""
    state = init_world(
        CFG,
        chem,
        brain,
        rng.key(0),
        spawn_pos=torch.tensor(POSITIONS, dtype=torch.int32),
        cells=_cells(chem, placements),
    )
    bodies = state.bodies.replace(
        energy=torch.tensor(energy, dtype=torch.float32),
        health=torch.tensor(health, dtype=torch.float32),
        alive=torch.tensor(alive, dtype=torch.bool),
    )
    state = state.replace(bodies=bodies)
    genomes = torch.stack(logits_pair)
    new_state, metrics = step_fn(state, genomes)
    return state, genomes, new_state, metrics


@pytest.mark.parametrize(("energy", "gain"), [(150.0, 0.0), (140.0, 10.0), (50.0, 59.65)])
def test_fruit_energy_gain(chem, canonical_logit_brain, canonical_step_logit, energy, gain) -> None:
    zero = torch.zeros(13)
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
    assert metrics["food_eaten"].tolist() == [60.0, 0.0]
    assert metrics["food_energy_gain"].tolist() == pytest.approx([gain, 0.0], abs=1e-4)
    assert float(new_state.bodies.energy[0]) == pytest.approx(energy + gain)


def test_failed_bites_earn_no_food(chem, canonical_logit_brain, canonical_step_logit) -> None:
    """Eating air and walking both incur costs that can leave a positive rounding error."""
    walk = torch.zeros(13)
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
    torch.testing.assert_close(after.bodies.energy, torch.tensor([99.65, 99.4]), rtol=1e-7, atol=0)
    assert metrics["food_eaten"].tolist() == [0.0, 0.0]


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
    winner = after.bodies.energy.argmax()
    assert float(after.bodies.energy[winner]) == 150.0
    assert metrics["food_eaten"][winner] == 60.0
    assert metrics["food_eaten"][1 - winner] == 0.0


def test_rot_reports_zero_food(chem, canonical_logit_brain, canonical_step_logit) -> None:
    """Toxic rot lowers health during eating, so the food metric stays zero."""
    zero = torch.zeros(13)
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
    assert metrics["food_energy_gain"].tolist() == [0.0, 0.0]
    assert float(new_state.bodies.health[0]) < 100.0


def test_no_eat_zero_and_alive_matches(chem, canonical_logit_brain, canonical_step_logit) -> None:
    """Idle and dead agents eat nothing, and `alive` matches the final bodies."""
    zero = torch.zeros(13)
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
    assert torch.equal(metrics["alive"], new_state.bodies.alive)
    current, last = state, None
    for _ in range(2):
        current, last = canonical_step_logit(current, genomes)
    assert last["food_eaten"].shape == (2,)
    assert float(last["food_eaten"].sum()) == pytest.approx(0.0, abs=1e-6)
    assert last["alive"].shape == (2,)
