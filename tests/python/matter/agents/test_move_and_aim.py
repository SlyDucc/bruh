"""Check every move and aim rule of one body against a table of expected cells, costs, and sounds."""

import jax.numpy as jnp
import numpy as np
import pytest
from _bodies_helpers import NONE, PICK_UP, _bodies, _cells, _logits, _mid, _pos, _run

from evolutionary_neural_networks.matter.agents.bodies import BodyConfig

pytestmark = pytest.mark.xdist_group("passes")

START = (3, 1, 3)
AIR = (3, 3, 3)  # Nothing below it holds a body up.
FORWARD, JUMP = {"move_forward": 1.0}, {"jump_climb": 1.0}


def _case(start, facing, logits, end, rocks=(), other=None, dead=False):
    """Name the rock cells and the cell of a second body only where a case needs them."""
    return start, facing, logits, end, rocks, other, dead


MOVES = {
    "forward": _case(START, 0, FORWARD, (4, 1, 3)),
    "backward": _case(START, 0, {"move_forward": -1.0}, (2, 1, 3)),
    "left": _case(START, 0, {"move_side": -1.0}, (3, 1, 2)),
    "forward wins a tie": _case(START, 0, {"move_forward": 1.0, "move_side": 1.0}, (4, 1, 3)),
    "strong backward beats weak right": _case(START, 0, {"move_forward": -1.0, "move_side": 0.5}, (2, 1, 3)),
    "weak intent": _case(START, 0, {"move_forward": 0.3, "move_side": -0.3}, START),
    "low x edge": _case((1, 1, 3), 2, FORWARD, (1, 1, 3)),
    "high x edge": _case((6, 1, 3), 0, FORWARD, (6, 1, 3)),
    "low z edge": _case((3, 1, 1), 3, FORWARD, (3, 1, 1)),
    "high z edge": _case((3, 1, 6), 1, FORWARD, (3, 1, 6)),
    "top edge": _case((3, 6, 3), 0, JUMP, (3, 6, 3), [(3, 5, 3)]),
    "fall to the floor": _case((3, 2, 3), 0, {}, START),
    "no step in the air": _case(AIR, 0, FORWARD, (3, 2, 3)),
    "no jump in the air": _case(AIR, 0, JUMP, (3, 2, 3)),
    "no climb in the air": _case(AIR, 0, FORWARD | JUMP, (3, 2, 3), [(4, 3, 3)]),
    "jump forward without a ledge goes up": _case(START, 0, FORWARD | JUMP, (3, 2, 3)),
    "jump under a roof": _case(START, 0, JUMP, START, [(3, 2, 3)]),
    "climb under a roof": _case(START, 0, FORWARD | JUMP, START, [(4, 1, 3), (3, 2, 3)]),
    "stand on a body": _case((3, 2, 3), 0, FORWARD, (4, 2, 3), other=START),
    "blocked by a body": _case(START, 0, FORWARD, START, other=(4, 1, 3)),
    "not blocked by a dead body": _case(START, 0, FORWARD, (4, 1, 3), other=(4, 1, 3), dead=True),
}


@pytest.mark.parametrize("name", MOVES)
def test_move(chem, canonical_pass_jits, name) -> None:
    start, facing, logits, end, rocks, other, dead = MOVES[name]
    cells = _cells(chem)
    cells = cells.replace(material=cells.material * 0)  # Air also in the outer shell, which only the bounds protect.
    for rock in rocks:
        cells = cells.replace(material=cells.material.at[rock].set(_mid(chem, "rock")))
    bodies = _bodies([start, other or (6, 1, 6)], facing=[facing, 0], alive=[True, bool(other) and not dead])
    after, bodies, cost = _run(
        cells, bodies, _logits([logits, {}], [NONE, NONE]), chem, runner=canonical_pass_jits["apply_actions"]
    )
    cfg, moved = BodyConfig(), end != start
    assert _pos(bodies, 0) == end
    assert float(cost[0]) == pytest.approx(cfg.life_cost + cfg.move_cost * moved)
    sound = np.zeros(after.sound.shape, np.float32)
    sound[tuple(v // 2 for v in end)] = cfg.passive_move_sound * moved
    np.testing.assert_allclose(np.asarray(after.sound, np.float32), sound, rtol=0.01)


@pytest.mark.parametrize(("turn", "facing"), [(1.0, 1), (0.3, 0), (-0.3, 0), (-1.0, 3)])
def test_turn(chem, canonical_pass_jits, turn, facing) -> None:
    bodies = _bodies([START])
    _, bodies, cost = _run(
        _cells(chem), bodies, _logits([{"turn": turn}], [NONE]), chem, runner=canonical_pass_jits["apply_actions"]
    )
    cfg = BodyConfig()
    assert int(bodies.facing[0]) == facing
    assert float(cost[0]) == pytest.approx(cfg.life_cost + cfg.turn_cost * (facing != 0))


@pytest.mark.parametrize(
    ("pitch", "yaw", "aim"),
    [
        (0.0, 0.0, (1, 0, 0)),
        (0.0, 1.0, (0, 0, 1)),
        (0.0, -1.0, (0, 0, -1)),
        (0.3, 0.3, (1, 0, 0)),
        (1.0, 0.0, (0, 1, 0)),
        (-1.0, 0.0, (0, -1, 0)),
        (1.0, 1.0, (0, 1, 1)),
        (-1.0, -1.0, (0, -1, -1)),
        (-1.0, 0.3, (1, -1, 0)),  # Yaw between 0.25 and 0.33 aims a pitch ahead, not straight down.
        (1.0, -0.2, (0, 1, 0)),
    ],
)
def test_aim(chem, canonical_pass_jits, pitch, yaw, aim) -> None:
    """A body with fruit on all sides picks up only the fruit that it aims at."""
    pos = (3, 2, 3)
    around = np.stack(np.meshgrid(*[np.arange(-1, 2)] * 3), axis=-1).reshape(-1, 3) + pos
    cells = _cells(chem, {tuple(map(int, cell)): "fruit" for cell in around if tuple(cell) != pos})
    logits = _logits([{"aim_pitch": pitch, "aim_yaw": yaw}], [PICK_UP])
    after, bodies, _ = _run(cells, _bodies([pos]), logits, chem, runner=canonical_pass_jits["apply_actions"])
    changed = np.argwhere(np.asarray(after.material != cells.material))
    assert changed.tolist() == [[p + a for p, a in zip(pos, aim, strict=True)]]
    assert bool(jnp.all(bodies.inv_has))
