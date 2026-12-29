"""Build scenes and probes for the native action and sensor tests."""

import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.scenarios.world import act_step
from evolutionary_neural_networks.sim_adapter.agents import N_ACTIONS, Bodies, BodyConfig, sense_all
from evolutionary_neural_networks.sim_adapter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry
from evolutionary_neural_networks.tensors import updated

CFG = BodyConfig()
NEAR_CENTER = 13
NEAR_AHEAD = 22
FAR_BAND = (0, 0, 0, 0, 1, 2, 2, 2, 2)
NONE, EAT, PICK_UP, PLACE, DIG, PUSH = 0, 1, 2, 3, 4, 5
_LOGIT_INDEX = {
    "turn": 0,
    "move_forward": 1,
    "move_side": 2,
    "jump_climb": 3,
    "aim_pitch": 4,
    "aim_yaw": 5,
    "signal": 6,
}


def _mid(chem: Chemistry, name: str) -> int:
    return chem.names.index(name)


def _cells(chem, placements=None, temps=None, burns=None, ages=None, size=8) -> Cells:
    cells = initial_cells(Config(size, size, size), chem)
    for coord, name in (placements or {}).items():
        cells.material[coord] = _mid(chem, name)
    for field, values in ((cells.temp, temps), (cells.burn, burns), (cells.age, ages)):
        for coord, value in (values or {}).items():
            field[coord] = value
    return cells


def _bodies(positions, facing=None, energy=None, health=None, temps=None, alive=None, inv=None, slots=1) -> Bodies:
    count = len(positions)
    shape = (count, slots)
    bodies = Bodies(
        pos=torch.tensor(positions, dtype=torch.int32),
        facing=torch.tensor(facing or [0] * count, dtype=torch.int32),
        energy=torch.tensor(energy or [100.0] * count, dtype=torch.float32),
        health=torch.tensor(health or [100.0] * count, dtype=torch.float32),
        body_temp=torch.tensor(temps or [20.0] * count, dtype=torch.float32),
        grounded=torch.zeros(count, dtype=torch.bool),
        inv_mat=torch.zeros(shape, dtype=torch.uint8),
        inv_temp=torch.zeros(shape, dtype=torch.bfloat16),
        inv_age=torch.zeros(shape, dtype=torch.uint8),
        inv_burn=torch.zeros(shape, dtype=torch.uint8),
        inv_has=torch.zeros(shape, dtype=torch.bool),
        alive=torch.tensor(alive or [True] * count, dtype=torch.bool),
    )
    for i, item in enumerate(inv or []):
        if item is None:
            continue
        mat, temp, age, burn, has = item
        bodies.inv_mat[i, 0] = mat
        bodies.inv_temp[i, 0] = temp
        bodies.inv_age[i, 0] = age
        bodies.inv_burn[i, 0] = burn
        bodies.inv_has[i, 0] = has
    return bodies


def _logits(specs, choices=None):
    """Give the named controls and a single preferred interaction per body."""
    arr = torch.zeros((len(specs), N_ACTIONS))
    for i, spec in enumerate(specs):
        for name, value in spec.items():
            arr[i, _LOGIT_INDEX[name]] = value
        if choices is not None:
            arr[i, 7:13] = -1.0
            arr[i, 7 + choices[i]] = 1.0
    return arr


def _run(cells, bodies, logits, chem, cfg=CFG, *, seed=0, record_events=False):
    key = rng.key(seed).expand(*bodies.alive.shape[:-1], 2)
    return act_step(cells, bodies, logits, chem, cfg, key, record_events=record_events).resolved


def _pos(bodies: Bodies, i: int) -> tuple[int, int, int]:
    return tuple(bodies.pos[i].tolist())


def _mat(cells: Cells, chem: Chemistry, coord) -> str:
    return chem.names[int(cells.material[coord])]


def _count(cells: Cells, chem: Chemistry, name: str) -> int:
    return int((cells.material == _mid(chem, name)).sum())


def _with_charge(cells: Cells, charges) -> Cells:
    charge = cells.charge.clone()
    for coord, value in charges.items():
        charge[coord] = value
    return cells.replace(charge=charge)


def _lv_world(chem, edits):
    """Build a world with a soil floor and the supplied material edits."""
    cells = initial_cells(Config(16, 10, 16), chem)
    cells.material[1:-1, 1:3, 1:-1] = chem.names.index("soil")
    for coord, name in edits.items():
        cells.material[coord] = chem.names.index(name)
    return cells


def _lv_sense(chem, edits, bodies=None):
    cells = _lv_world(chem, edits)
    if bodies is None:
        bodies = _bodies([(8, 3, 8)], facing=[0])
    return sense_all(cells, bodies, chem, CFG)


def _los_probe_scenes(chem: Chemistry, delta, blocker):
    """Light a single cell and measure visibility before and after swapping the eye and target."""
    origin = (4, 6, 6)
    target = tuple(origin[c] + delta[c] for c in range(3))
    base = _cells(chem, size=12)
    if blocker is not None:
        bcoord = tuple(origin[c] + blocker[c] for c in range(3))
        base.material[bcoord] = chem.names.index("rock")

    def visible(lit, patch_cell, bodies):
        cells = base.replace(light=updated(base.light, lit, 1.0))
        spatial = sense_all(cells, bodies, chem, CFG)[0][0]
        f, u, r = patch_cell
        if 1 <= f <= 3 and 3 <= u <= 5 and 3 <= r <= 5:
            return float(spatial[(f - 1) * 9 + (u - 3) * 3 + (r - 3), 6]) != 0.0
        block = 27 + (f // 3) * 9 + (u // 3) * 3 + FAR_BAND[r]
        return float(spatial[block, 6]) != 0.0

    forward = visible(target, (2 + delta[0], 4 + delta[1], 4 + delta[2]), _bodies([origin], facing=[0]))
    reversed_seen = visible(origin, (2 + delta[0], 4 - delta[1], 4 + delta[2]), _bodies([target], facing=[2]))
    return forward, reversed_seen


def _rays(cells, bodies, chem, vision_range):
    """Read the 27 long-range tiles in place of the pooled far patch."""
    cfg = BodyConfig(vision_rays=True, vision_range=vision_range)
    return sense_all(cells, bodies, chem, cfg)[0][..., 27:, :]
