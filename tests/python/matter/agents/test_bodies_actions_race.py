"""Tests for contested body actions, inventory stacks, and the perf3 golden."""

from pathlib import Path

import numpy as np
import pytest
import torch
from _bodies_helpers import (
    DIG,
    EAT,
    NONE,
    PICK_UP,
    PLACE,
    PUSH,
    _bodies,
    _cells,
    _count,
    _logits,
    _mat,
    _mid,
    _pos,
    _run,
)

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.scenarios.world import act_step
from evolutionary_neural_networks.sim_adapter.agents.bodies import BodyConfig
from evolutionary_neural_networks.sim_adapter.cells import Config, initial_cells
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry
from evolutionary_neural_networks.tensors import tree_leaves, tree_stack, updated


def _race_cells8(chem: Chemistry, target_name: str, target_y: int = 2):
    placements = {(2, 1, 3): "rock", (3, 1, 3): "rock", (4, 1, 3): "rock"}
    placements[(3, target_y, 3)] = target_name
    if target_y == 3:
        placements.update({(2, 2, 3): "rock", (4, 2, 3): "rock"})
    return _cells(chem, placements, size=8)


def test_race_same_move_target(chem: Chemistry) -> None:
    """Two bodies moving into one cell: exactly one enters, fairly, over 10 seeds."""
    winners = set()
    cells = _race_cells8(chem, "air")
    bodies = _bodies([(2, 2, 3), (4, 2, 3)], facing=[0, 2])
    logits = _logits([{"move_forward": 1.0}] * 2, [NONE, NONE])
    for seed in range(10):
        _, moved, _ = _run(cells, bodies, logits, chem, seed=seed)
        spots = [_pos(moved, 0), _pos(moved, 1)]
        assert spots[0] != spots[1]
        assert sum(spot == (3, 2, 3) for spot in spots) == 1
        winners.add(0 if spots[0] == (3, 2, 3) else 1)
    assert winners == {0, 1}


def test_race_same_fruit_pickup_and_eat(chem: Chemistry) -> None:
    """Only one of two bodies reaching for the same fruit can pick it up or eat it."""
    cells = _race_cells8(chem, "fruit", target_y=3)
    bodies = _bodies([(2, 3, 3), (4, 3, 3)], facing=[0, 2])
    pickup_logits = _logits([{}] * 2, [PICK_UP] * 2)
    eat_logits = _logits([{}] * 2, [EAT] * 2)
    for seed in range(10):
        cells_out, bodies_out, _ = _run(cells, bodies, pickup_logits, chem, seed=seed)
        held = sum(bool(bodies_out.inv_has[i, 0]) for i in range(2))
        assert held == 1 and _count(cells_out, chem, "fruit") == 0
        cells_out, bodies_out, _ = _run(cells, bodies, eat_logits, chem, seed=seed)
        fed = sum(float(bodies_out.energy[i]) > 150.0 for i in range(2))
        assert fed == 1 and _count(cells_out, chem, "fruit") == 0


def test_competing_pickup_and_dig_report_only_the_winning_action(chem):
    """Two bodies target the same sand. The loser sees the empty cell left by the winner."""
    bodies = _bodies([(2, 2, 3), (4, 2, 3)], facing=[0, 2])
    cells = _race_cells8(chem, "sand")
    logits = _logits([{}, {}], [PICK_UP, DIG])
    sand, air = _mid(chem, "sand"), _mid(chem, "air")
    winners = set()
    for seed in range(10):
        _, after, _, events = _run(cells, bodies, logits, chem, seed=seed, record_events=True)
        dug, _, _, _, _, before, material = events
        picked = bool(after.inv_has[0, 0])
        assert dug.tolist() == [False, not picked]
        assert before.tolist() == ([sand, air] if picked else [air, sand])
        assert material.tolist() == [air, air]
        winners.add(picked)
    assert winners == {False, True}


def test_inventory_lifo_pickup_place_eat(chem: Chemistry) -> None:
    """Three slots: pickup fills lowest empty; place and eat take the top filled."""
    cfg = BodyConfig(inventory_size=3)
    cells = _cells(chem, {(2, 1, 3): "rock", (3, 2, 3): "fruit", (2, 2, 4): "seed"}, size=6)
    bodies = _bodies([(2, 2, 3)], slots=3)
    cells, bodies, _ = _run(cells, bodies, _logits([{}], [PICK_UP]), chem, cfg)
    assert bodies.inv_has[0].tolist() == [True, False, False]
    assert int(bodies.inv_mat[0, 0]) == _mid(chem, "fruit")
    cells, bodies, _ = _run(cells, bodies, _logits([{"aim_yaw": 0.9}], [PICK_UP]), chem, cfg)
    assert bodies.inv_has[0].tolist() == [True, True, False]
    assert int(bodies.inv_mat[0, 1]) == _mid(chem, "seed")
    cells, bodies, _ = _run(cells, bodies, _logits([{"aim_yaw": 0.9}], [PLACE]), chem, cfg)
    assert _mat(cells, chem, (2, 2, 4)) == "seed"
    assert bodies.inv_has[0].tolist() == [True, False, False]
    cells, bodies, _ = _run(cells, bodies, _logits([{}], [EAT]), chem, cfg)
    assert not bool(bodies.inv_has[0].any())
    assert float(bodies.energy[0]) == pytest.approx(
        100.0 + float(chem.energy[_mid(chem, "fruit")]) - 4 * cfg.life_cost - cfg.eat_cost
    )


def test_allow_place_false_blocks_placement(chem: Chemistry) -> None:
    cfg = BodyConfig(allow_place=False, inventory_size=3)
    cells = _cells(chem, {(2, 1, 3): "rock"})
    bodies = _bodies([(2, 2, 3)], slots=3, inv=[(_mid(chem, "sand"), 20, 0, 0, True)])
    cells, bodies, _ = _run(cells, bodies, _logits([{}], [PLACE]), chem, cfg)
    assert _mat(cells, chem, (3, 2, 3)) == "air"
    assert bool(bodies.inv_has[0, 0])


def _perf3_scene(chem):
    """Build the nine-agent perf3 golden scene with one contested brick.

    The golden predates the turn and eat costs of ADR 0028, so the scene sets both to zero.
    """
    cfg = BodyConfig(inventory_size=4, turn_cost=0.0, eat_cost=0.0)
    cells = initial_cells(Config(16, 10, 16), chem)
    names = chem.names
    mat = cells.material
    mat[1:-1, 1:3, 1:-1] = names.index("soil")
    mat[8, 3, 8] = names.index("brick")
    mat[8, 3, 7] = names.index("fruit")
    mat[9, 3, 8] = names.index("soil")
    mat[11, 3, 11] = names.index("seed")
    pos = [(7, 3, 8), (7, 3, 8), (7, 3, 8), (7, 3, 8), (8, 3, 6), (8, 3, 10), (10, 3, 8), (11, 3, 12), (3, 3, 3)]
    facing = [0, 0, 0, 0, 1, 2, 2, 3, 0]
    count = len(pos)
    bodies = _bodies(pos, facing=facing, slots=4)
    bodies.grounded.fill_(True)
    bodies.inv_mat[5, 3] = names.index("brick")
    bodies.inv_has[5, 3] = True
    logits = torch.zeros((count, 13))
    logits[0:4, 9] = 0.9
    logits[4, 8] = 0.9
    logits[5, 10] = 0.9
    logits[6, 11] = 0.9
    logits[7, 12] = 0.9
    logits[8, 1] = 0.9
    logits[8, 6] = 0.9
    return cfg, cells, bodies, logits


def _assert_perf3_step(cells, bodies, expected, t, golden) -> None:
    got_map = {f"cells_{f}": getattr(cells, f) for f in ("material", "temp", "charge", "burn", "age", "sound")}
    got_map.update(
        {
            f"bodies_{f}": getattr(bodies, f)
            for f in (
                "pos",
                "facing",
                "energy",
                "health",
                "inv_mat",
                "inv_temp",
                "inv_age",
                "inv_burn",
                "inv_has",
                "alive",
                "grounded",
            )
        }
    )
    got_map["expected"] = expected
    for name, got in got_map.items():
        want = golden[name][t]
        if want.dtype.kind == "V":
            got, want = got.view(torch.uint16), want.view(np.uint16)
        np.testing.assert_array_equal(got, want, err_msg=name)
    if t == 0:
        assert int(bodies.inv_has[0:4].sum()) == 1


def test_native_actions_match_perf3_golden_and_conflict_order(chem: Chemistry) -> None:
    """Compare the three action frames with the saved pre-ADR 0022 dig costs and pre-ADR 0028 motor costs."""

    soil = _mid(chem, "soil")
    chem = chem.replace(dig_steps=updated(chem.dig_steps, soil, 1), dig_cost=updated(chem.dig_cost, soil, 0.5))
    cfg, cells, bodies, logits = _perf3_scene(chem)
    # Sim accepts a world key and draws its own action key. This world seed preserves the saved brick winner.
    key = rng.key(778)
    with np.load(Path(__file__).parent / "golden_perf3_actions.npz", allow_pickle=False) as golden:
        for t in range(3):
            acted = act_step(cells, bodies, logits, chem, cfg, key)
            key = acted.next_key
            cells, bodies, expected = acted.resolved
            _assert_perf3_step(cells, bodies, expected, t, golden)


def test_opposing_pushes_preserve_sand(chem):
    cells = _cells(chem, {(4, 1, 2): "sand", (6, 1, 2): "sand"}, size=16)
    bodies = _bodies([(2, 1, 2), (8, 1, 2)], facing=[0, 2])
    logits = _logits([{"move_forward": 1.0}] * 2, [PUSH, PUSH])
    args = cells, bodies, logits, chem
    reference = _run(*args, BodyConfig())
    rounds = _run(*args, BodyConfig(parallel_actions=True))
    assert int(rounds[0].material[5, 1, 2]) == _mid(chem, "sand")
    assert _count(rounds[0], chem, "sand") == 2
    _assert_identical(reference, rounds)


def _assert_identical(want, got):
    for a, b in zip(tree_leaves(want), tree_leaves(got), strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.fixture(scope="module")
def mixed_batch(chem):
    cells = _cells(chem, {(3, 1, 2): "soil", (3, 1, 3): "fruit", (3, 1, 4): "sand", (3, 1, 5): "fruit"}, size=32)
    spread = [(x, 1, z) for x in (2, 12, 22) for z in (2, 12, 22)]
    crowd = [(2, 1, 2), (4, 1, 2), (2, 1, 3), (2, 1, 4), (2, 1, 5), (2, 1, 6), (3, 1, 7), (4, 1, 7), (5, 1, 7)]
    item = (_mid(chem, "soil"), 25, 2, 0, True)

    def scene(pos):
        return _bodies(pos, facing=[0, 2] + [0] * 7, alive=[True] * 8 + [False], inv=[None] * 5 + [item] + [None] * 3)

    chain = [(1 + 7 * (i % 5), 1, 2 + 10 * (i // 5)) for i in range(9)]
    bodies = tree_stack([scene(positions) for positions in (spread, crowd, chain)])
    specs = [{"signal": 0.213 + i * 0.073} for i in range(9)]
    specs[6]["move_forward"] = 1.0
    actions = _logits(specs, [DIG, DIG, EAT, PUSH, PICK_UP, PLACE, NONE, NONE, NONE])
    return tree_stack([cells] * 3), bodies, actions


@pytest.mark.parametrize("channels", [0, 3])
def test_rounds_match_sequential(chem, channels, mixed_batch):
    cells, bodies, actions = mixed_batch

    cfg = BodyConfig(signal_channels=channels)
    parallel = BodyConfig(signal_channels=channels, parallel_actions=True)
    actions = torch.nn.functional.pad(actions, (0, max(0, channels - 1)))
    for seed in range(12):
        logits = (
            actions
            if seed < 4
            else torch.tensor(np.random.default_rng(seed).normal(size=actions.shape), dtype=torch.float32)
        )
        args = cells, bodies, logits.expand(3, -1, -1), chem
        want = _run(*args, cfg, seed=seed, record_events=True)
        got = _run(*args, parallel, seed=seed, record_events=True)
        if seed < 4:
            assert int(got[3][0][1].sum()) == 1
            assert int(got[0].material[1, 3, 1, 2]) == _mid(chem, "air")
        _assert_identical(want, got)
