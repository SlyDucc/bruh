"""Contract tests for headless sandbox ray picking, inspection, and agent vision."""

import math
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch
from _sandbox_core_helpers import (
    SIZE,
    _assert_hit,
    _bf16,
    _empty_id,
    _id,
    _modified,
    _ray_grid,
)
from _scene_assertions import assert_record_equal

from evolutionary_neural_networks.sim_adapter.agents.bodies import BodyConfig
from evolutionary_neural_networks.sim_adapter.agents.senses import sense_all
from evolutionary_neural_networks.sim_adapter.cells import Config, initial_cells
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry
from evolutionary_neural_networks.sim_adapter.step import DEFAULT_PASSES
from evolutionary_neural_networks.tensors import as_numpy, updated
from evolutionary_neural_networks.viewer.sandbox import scene_io as sandbox
from evolutionary_neural_networks.viewer.sandbox.scene_io import (
    agent_vision_mask,
    apply_edit,
    decode_action_logits,
    empty_bodies,
    inspect_cell,
    ray_pick_voxel,
)

pytestmark = pytest.mark.xdist_group("passes")


def test_ray_pick_voxel_all_six_faces_diagonal_cutaway_and_hidden_materials(chem: Chemistry) -> None:
    """Exact DDA hits on six faces, diagonal, cut, hidden, shell, miss, inside.

    Each face case pins the exact hit cell, the unit normal out of
    the entered face, and adjacent = hit + normal, all with
    kind="voxel". Clipped (cut) and hidden-material cells are
    passed through. Shell cells are pickable only with
    show_shell=True. A miss returns None. An origin inside a
    pickable cell gives normal (0, 0, 0) and adjacent None.
    """
    voxel = (4, 3, 3)
    material, empty_mask = _ray_grid(chem, placements={voxel: "rock"})
    faces = [
        ((10.0, 3.5, 3.5), (-1.0, 0.0, 0.0), (1, 0, 0), (5, 3, 3)),
        ((-2.0, 3.5, 3.5), (1.0, 0.0, 0.0), (-1, 0, 0), (3, 3, 3)),
        ((4.5, 10.0, 3.5), (0.0, -1.0, 0.0), (0, 1, 0), (4, 4, 3)),
        ((4.5, -2.0, 3.5), (0.0, 1.0, 0.0), (0, -1, 0), (4, 2, 3)),
        ((4.5, 3.5, 10.0), (0.0, 0.0, -1.0), (0, 0, 1), (4, 3, 4)),
        ((4.5, 3.5, -2.0), (0.0, 0.0, 1.0), (0, 0, -1), (4, 3, 2)),
    ]
    for origin, direction, normal, adjacent in faces:
        hit = ray_pick_voxel(origin, direction, material, empty_mask)
        _assert_hit(hit, voxel, normal, adjacent, "voxel")

    # Diagonal through air: enters (3, 3, 3) along +x after a y step.
    material, empty_mask = _ray_grid(chem, placements={(3, 3, 3): "rock"})
    hit = ray_pick_voxel((0.5, 2.5, 3.5), (1.0, 0.25, 0.0), material, empty_mask)
    _assert_hit(hit, (3, 3, 3), (-1, 0, 0), (2, 3, 3), "voxel")

    # Cut clipping: the rock beyond the cut does not shadow the front rock.
    material, empty_mask = _ray_grid(chem, placements={(3, 3, 3): "rock", (6, 3, 3): "rock"})
    hit = ray_pick_voxel((-2.0, 3.5, 3.5), (1.0, 0.0, 0.0), material, empty_mask, cut=(5, SIZE - 1, SIZE - 1))
    _assert_hit(hit, (3, 3, 3), (-1, 0, 0), (2, 3, 3), "voxel")

    # Hidden materials are passed through to the visible voxel behind.
    material, empty_mask = _ray_grid(chem, placements={(3, 3, 3): "rock", (5, 3, 3): "clay"})
    hidden = np.zeros(len(chem.names), dtype=bool)
    hidden[_id(chem, "rock")] = True
    hit = ray_pick_voxel((-2.0, 3.5, 3.5), (1.0, 0.0, 0.0), material, empty_mask, hidden_mask=hidden)
    _assert_hit(hit, (5, 3, 3), (-1, 0, 0), (4, 3, 3), "voxel")

    # Shell visibility: hidden by default, pickable with show_shell.
    material, empty_mask = _ray_grid(chem, placements={(0, 3, 3): "rock", (4, 3, 3): "rock"})
    hit = ray_pick_voxel((-2.0, 3.5, 3.5), (1.0, 0.0, 0.0), material, empty_mask, show_shell=False)
    _assert_hit(hit, (4, 3, 3), (-1, 0, 0), (3, 3, 3), "voxel")
    hit = ray_pick_voxel((-2.0, 3.5, 3.5), (1.0, 0.0, 0.0), material, empty_mask, show_shell=True)
    _assert_hit(hit, (0, 3, 3), (-1, 0, 0), None, "voxel")
    material, empty_mask = _ray_grid(chem, placements={(0, 3, 3): "rock"})
    assert ray_pick_voxel((-2.0, 3.5, 3.5), (1.0, 0.0, 0.0), material, empty_mask) is None

    # Misses: empty grid, and a ray pointing away from the only voxel.
    material, empty_mask = _ray_grid(chem)
    assert ray_pick_voxel((-2.0, 3.5, 3.5), (1.0, 0.0, 0.0), material, empty_mask) is None
    material, empty_mask = _ray_grid(chem, placements={(4, 3, 3): "rock"})
    assert ray_pick_voxel((10.0, 3.5, 3.5), (1.0, 0.0, 0.0), material, empty_mask) is None

    # Origin inside a pickable cell: zero normal, no adjacent cell.
    material, empty_mask = _ray_grid(chem, placements={(3, 3, 3): "rock"})
    hit = ray_pick_voxel((3.5, 3.5, 3.5), (1.0, 0.0, 0.0), material, empty_mask)
    _assert_hit(hit, (3, 3, 3), (0, 0, 0), None, "voxel")


def test_ray_pick_plane_all_axes(chem: Chemistry) -> None:
    """Amendment 2: a ray through empty air lands on the plane cell, kind plane.

    For each axis the ray travels through air and reaches the
    plane layer (axis, index) before any voxel. The returned cell
    is the plane cell itself at that index, with the entered-face
    normal and adjacent = hit + normal. A reverse-direction ray
    along x pins the normal sign from the other side.
    """
    material, empty_mask = _ray_grid(chem)
    cases = [
        ((-2.0, 3.5, 3.5), (1.0, 0.0, 0.0), (0, 5), (5, 3, 3), (-1, 0, 0), (4, 3, 3)),
        ((3.5, -2.0, 3.5), (0.0, 1.0, 0.0), (1, 4), (3, 4, 3), (0, -1, 0), (3, 3, 3)),
        ((3.5, 3.5, -2.0), (0.0, 0.0, 1.0), (2, 6), (3, 3, 6), (0, 0, -1), (3, 3, 5)),
        ((10.0, 3.5, 3.5), (-1.0, 0.0, 0.0), (0, 2), (2, 3, 3), (1, 0, 0), (3, 3, 3)),
    ]
    for origin, direction, plane, coord, normal, adjacent in cases:
        hit = ray_pick_voxel(origin, direction, material, empty_mask, plane=plane)
        _assert_hit(hit, coord, normal, adjacent, "plane")


def test_ray_pick_voxel_in_front_of_plane_wins(chem: Chemistry) -> None:
    """Amendment 2: a pickable voxel nearer than the plane wins, kind voxel."""
    material, empty_mask = _ray_grid(chem, placements={(3, 3, 3): "rock"})
    hit = ray_pick_voxel((-2.0, 3.5, 3.5), (1.0, 0.0, 0.0), material, empty_mask, plane=(0, 5))
    _assert_hit(hit, (3, 3, 3), (-1, 0, 0), (2, 3, 3), "voxel")


def test_ray_pick_plane_off_empty_air_is_none(chem: Chemistry) -> None:
    """Amendments 2 and 6: no plane, a missed plane layer, or a shell plane is None.

    With plane=None an empty-air ray misses. A plane on a layer
    the ray never enters also misses. A plane index on the shell
    is never returned while show_shell is False.
    """
    material, empty_mask = _ray_grid(chem)
    assert ray_pick_voxel((-2.0, 3.5, 3.5), (1.0, 0.0, 0.0), material, empty_mask, plane=None) is None
    assert ray_pick_voxel((-2.0, 3.5, 3.5), (1.0, 0.0, 0.0), material, empty_mask, plane=(1, 5)) is None
    assert ray_pick_voxel((-2.0, 3.5, 3.5), (1.0, 0.0, 0.0), material, empty_mask, plane=(0, 0)) is None


def test_ray_pick_cut_face_target(chem: Chemistry) -> None:
    """Amendment 3: entering the cut boundary targets the first cell past it.

    With cut x at 4 the rock at x=6 is clipped away. The ray
    reaches no voxel inside the cut region, so it returns the
    first cell past the cut (5, 3, 3) with kind="cut". A rock
    inside the cut region in front of the boundary still wins
    as a normal voxel hit.
    """
    material, empty_mask = _ray_grid(chem, placements={(6, 3, 3): "rock"})
    hit = ray_pick_voxel((-2.0, 3.5, 3.5), (1.0, 0.0, 0.0), material, empty_mask, cut=(4, SIZE - 1, SIZE - 1))
    _assert_hit(hit, (5, 3, 3), (-1, 0, 0), (4, 3, 3), "cut")
    material, empty_mask = _ray_grid(chem, placements={(2, 3, 3): "rock", (6, 3, 3): "rock"})
    hit = ray_pick_voxel((-2.0, 3.5, 3.5), (1.0, 0.0, 0.0), material, empty_mask, cut=(4, SIZE - 1, SIZE - 1))
    _assert_hit(hit, (2, 3, 3), (-1, 0, 0), (1, 3, 3), "voxel")


def test_ray_pick_goes_through_hidden_cells_to_the_cut_face(chem: Chemistry) -> None:
    material, empty_mask = _ray_grid(chem, placements={(3, 3, 3): "rock", (6, 3, 3): "rock"})
    ray = ((SIZE + 2.0, 3.5, 3.5), (-1.0, 0.0, 0.0), material, empty_mask)
    _assert_hit(ray_pick_voxel(*ray, cut=(4, SIZE - 1, SIZE - 1)), (3, 3, 3), (1, 0, 0), (4, 3, 3), "voxel")
    assert ray_pick_voxel(*ray, cut=(2, SIZE - 1, SIZE - 1)) is None


def _hot_clay_cells(chem: Chemistry):
    """Return clay/fire cells at 800 degrees plus catalog ids and the clay-fire slot."""
    clay, fire, brick = _id(chem, "clay"), _id(chem, "fire"), _id(chem, "brick")
    slot = int(np.argmax(as_numpy(chem.chance)[clay, fire] > 0))
    assert float(chem.chance[clay, fire, slot]) > 0
    cells = _modified(
        chem,
        materials={(3, 3, 3): "clay", (4, 3, 3): "fire", (3, 4, 3): "water"},
        temps={(3, 3, 3): 800.0, (4, 3, 3): 800.0, (3, 4, 3): 20.0},
        charges={(3, 3, 3): 12},
        burns={(3, 3, 3): 0, (4, 3, 3): 5},
        ages={(3, 3, 3): 6, (4, 3, 3): 2},
        lights={(3, 3, 3): 0.5},
    )
    odor = np.zeros(cells.odor.shape, dtype=np.float32)
    odor[1, 1, 1] = 0.75
    sound = np.zeros(cells.sound.shape, dtype=np.float32)
    sound[1, 1, 1] = 2.5
    cells = cells.replace(
        odor=torch.as_tensor(odor, dtype=torch.bfloat16),
        sound=torch.as_tensor(sound, dtype=torch.bfloat16),
    )
    return cells, clay, fire, brick, slot


def test_inspect_cell_fields(chem: Chemistry) -> None:
    """inspect_cell returns every cell field and in-bounds neighbor directions."""
    cells, clay, _fire, _brick, _slot = _hot_clay_cells(chem)
    info = inspect_cell(cells, chem, 3, 3, 3)
    expected_keys = {
        "x",
        "y",
        "z",
        "material",
        "material_name",
        "state",
        "temp",
        "charge",
        "burn",
        "age",
        "light",
        "odor",
        "sound",
        "reactions",
    }
    assert expected_keys <= set(info.keys())
    assert (info["x"], info["y"], info["z"]) == (3, 3, 3)
    assert int(info["material"]) == clay and info["material_name"] == "clay"
    assert int(info["state"]) == int(chem.state[clay])
    assert float(info["temp"]) == _bf16(800.0)
    assert int(info["charge"]) == 12 and int(info["burn"]) == 0 and int(info["age"]) == 6
    assert float(info["light"]) == _bf16(0.5)
    assert float(info["odor"]) == _bf16(0.75) and float(info["sound"]) == _bf16(2.5)
    for reaction in info["reactions"]:
        offset = (reaction["nx"] - 3, reaction["ny"] - 3, reaction["nz"] - 3)
        assert tuple(reaction["dir"]) == offset
        assert all(0 <= c < SIZE for c in (reaction["nx"], reaction["ny"], reaction["nz"]))


def test_inspect_cell_neighbor_reactions_and_bounds(chem: Chemistry) -> None:
    cells, clay, fire, brick, slot = _hot_clay_cells(chem)
    info = inspect_cell(cells, chem, 3, 3, 3)
    hot = [r for r in info["reactions"] if (r["nx"], r["ny"], r["nz"]) == (4, 3, 3)]
    assert len(hot) == 1
    reaction = hot[0]
    assert int(reaction["neighbor_material"]) == fire and reaction["neighbor_name"] == "fire"
    assert int(reaction["prod_self"]) == int(chem.prod_a[clay, fire, slot])
    assert int(reaction["prod_self"]) == brick
    assert int(reaction["prod_neighbor"]) == int(chem.prod_b[clay, fire, slot])
    assert float(reaction["chance"]) == pytest.approx(float(chem.chance[clay, fire, slot]))
    assert float(reaction["temp_lo"]) == float(chem.temp_lo[clay, fire, slot])
    assert math.isinf(float(reaction["temp_hi"]))
    assert bool(reaction["eligible_now"]) is True

    cold = _modified(
        chem,
        materials={(3, 3, 3): "clay", (4, 3, 3): "fire"},
        temps={(3, 3, 3): 20.0, (4, 3, 3): 800.0},
    )
    cold_reactions = inspect_cell(cold, chem, 3, 3, 3)["reactions"]
    cold_hot = [r for r in cold_reactions if (r["nx"], r["ny"], r["nz"]) == (4, 3, 3)]
    assert len(cold_hot) == 1 and bool(cold_hot[0]["eligible_now"]) is False
    assert not any(bool(r["eligible_now"]) and int(r["prod_self"]) == brick for r in cold_reactions)

    # A shell corner has only in-bounds neighbors, and stays inspectable.
    corner = inspect_cell(cells, chem, 0, 0, 0)
    assert corner["material_name"] == "bedrock"
    assert all((r["nx"], r["ny"], r["nz"]) in {(1, 0, 0), (0, 1, 0), (0, 0, 1)} for r in corner["reactions"])
    for coord in ((-1, 3, 3), (SIZE, 3, 3), (3, -1, 3), (3, 3, SIZE)):
        with pytest.raises(ValueError):
            inspect_cell(cells, chem, *coord)


@pytest.mark.parametrize("wrong", ["temp", "charge", "burn"])
@pytest.mark.parametrize("cell", [(3, 3, 3), (4, 3, 3)])
def test_a_reaction_needs_heat_charge_and_burning_in_both_cells(chem: Chemistry, wrong: str, cell: tuple) -> None:
    pair = (_id(chem, "clay"), _id(chem, "fire"))
    # The catalog has no reaction that needs all three.
    chem = chem.replace(charged_req=updated(chem.charged_req, pair, 1), burning_req=updated(chem.burning_req, pair, 1))
    both = ((3, 3, 3), (4, 3, 3))
    fields = {name: dict.fromkeys(both, value) for name, value in (("temp", 800.0), ("charge", 1), ("burn", 1))}

    def eligible():
        cells = _modified(
            chem,
            materials=dict(zip(both, ("clay", "fire"), strict=True)),
            temps=fields["temp"],
            charges=fields["charge"],
            burns=fields["burn"],
        )
        (reaction,) = [r for r in inspect_cell(cells, chem, 3, 3, 3)["reactions"] if r["dir"] == (1, 0, 0)]
        return reaction["eligible_now"]

    assert eligible()
    fields[wrong][cell] = 0
    assert not eligible()


@pytest.mark.parametrize("facing, wall", [(1, (4, 4, 6)), (2, (2, 4, 4)), (3, (4, 4, 2))])
def test_agent_vision_mask_turns_with_the_body(chem: Chemistry, facing: int, wall: tuple) -> None:
    """A block two cells ahead hides the cell behind it, in the frame of the body."""
    cfg = BodyConfig()
    bodies = empty_bodies(1, cfg)
    bodies = bodies.replace(pos=updated(bodies.pos, 0, 4), facing=updated(bodies.facing, 0, facing))
    seen = [
        agent_vision_mask(_modified(chem, size=10, materials=blocks), bodies, chem, cfg, 0)["visible_cells"]
        for blocks in ({}, {wall: "rock"})
    ]
    assert seen[0][5, 4, 4] and not seen[1][5, 4, 4]
    assert seen[1][3, 4, 4] and seen[1][4, 4, 4]


@pytest.mark.parametrize("facing, dx, dz", [(0, 1, 0), (1, 0, 1), (2, -1, 0), (3, 0, -1)])
def test_agent_vision_mask_occlusion_and_scalar(chem: Chemistry, facing, dx, dz) -> None:
    """Vision mask shape, occlusion by a rock wall, and the 16-value scalar matching senses."""
    size = 10
    wall = {(6 + 2 * dx - side * dz, y, 6 + 2 * dz + side * dx): "rock" for y in range(4, 9) for side in range(-2, 3)}
    cells = _modified(chem, size=size, materials=wall)
    cfg = BodyConfig()
    bodies = empty_bodies(2, cfg).replace(
        pos=torch.as_tensor([[6, 6, 6], [2, 2, 2]], dtype=torch.int32),
        facing=torch.as_tensor([facing, 3], dtype=torch.int32),
        energy=torch.full((2,), 100.0, dtype=torch.float32),
        health=torch.full((2,), 100.0, dtype=torch.float32),
        body_temp=torch.full((2,), 20.0, dtype=torch.float32),
        alive=torch.as_tensor([True, False]),
    )
    mask = agent_vision_mask(cells, bodies, chem, cfg, 0)
    for key in ("slot", "alive", "pos", "facing", "aim_pos", "visible_cells", "touch_cells", "scalar"):
        assert key in mask
    assert int(mask["slot"]) == 0 and bool(mask["alive"]) is True
    assert tuple(int(v) for v in mask["pos"]) == (6, 6, 6)
    assert int(mask["facing"]) == facing
    assert tuple(int(v) for v in mask["aim_pos"]) == (6 + dx, 6, 6 + dz)
    visible = np.asarray(mask["visible_cells"])
    touch = np.asarray(mask["touch_cells"])
    assert visible.shape == (9, 9, 9) and visible.dtype == bool
    assert touch.shape == (9, 9, 9) and touch.dtype == bool
    assert bool(np.all(~visible | touch))
    assert bool(visible[2, 4, 4]) and bool(visible[3, 4, 4]) and bool(visible[4, 4, 4])
    assert not bool(visible[5, 4, 4])
    assert not bool(np.any(visible[0])) and not bool(np.any(visible[1]))
    _, scalar_all, _ = sense_all(cells, bodies, chem, cfg)
    scalar = np.asarray(mask["scalar"])
    assert scalar.shape == (16,)
    np.testing.assert_array_equal(scalar, as_numpy(scalar_all[0]))


def test_agent_vision_mask_dead_agent(chem: Chemistry) -> None:
    size = 10  # fewer cells; every asserted coordinate below is unchanged
    wall = {(8, y, z): "rock" for y in range(4, 9) for z in range(4, 9)}
    cells = _modified(chem, size=size, materials=wall)
    cfg = BodyConfig()
    bodies = empty_bodies(2, cfg).replace(
        pos=torch.as_tensor([[6, 6, 6], [2, 2, 2]], dtype=torch.int32),
        facing=torch.as_tensor([0, 3], dtype=torch.int32),
        energy=torch.full((2,), 100.0, dtype=torch.float32),
        health=torch.full((2,), 100.0, dtype=torch.float32),
        body_temp=torch.full((2,), 20.0, dtype=torch.float32),
        alive=torch.as_tensor([True, False]),
    )
    dead = agent_vision_mask(cells, bodies, chem, cfg, 1)
    assert int(dead["slot"]) == 1 and bool(dead["alive"]) is False
    assert tuple(int(v) for v in dead["pos"]) == (2, 2, 2) and int(dead["facing"]) == 3
    assert np.asarray(dead["scalar"]).shape == (16,)
    assert bool(np.all(np.asarray(dead["scalar"]) == 0))


def test_decode_action_logits_order_and_ties(chem: Chemistry) -> None:
    assert sandbox.PASS_NAMES == ("move", "support", "react", "heat", "fire", "charge", "life", "fields", "moisture")
    assert sandbox.PASS_NAMES == DEFAULT_PASSES
    assert sandbox.INTERACT_NAMES == ("none", "eat", "pick_up", "place", "dig", "push")
    logits = np.asarray([0.5, -0.25, 0.75, 1.0, -0.5, 0.25, 0.9, -1.0, -1.0, 2.0, -1.0, -1.0, -1.0], dtype=np.float32)
    decoded = decode_action_logits(logits)
    assert float(decoded["turn"]) == pytest.approx(0.5)
    assert float(decoded["move_forward"]) == pytest.approx(-0.25)
    assert float(decoded["move_side"]) == pytest.approx(0.75)
    assert float(decoded["jump_climb"]) == pytest.approx(1.0)
    assert float(decoded["aim_pitch"]) == pytest.approx(-0.5)
    assert float(decoded["aim_yaw"]) == pytest.approx(0.25)
    assert float(decoded["signal"]) == pytest.approx(0.9)
    assert decoded["interact"] == "pick_up"
    np.testing.assert_array_equal(np.asarray(decoded["logits"]), logits)
    tied = decode_action_logits(torch.as_tensor(np.zeros(13, dtype=np.float32)))
    assert tied["interact"] == "none"
    assert float(tied["turn"]) == pytest.approx(0.0)


def test_sandbox_names_no_material(chem: Chemistry) -> None:
    for module_path in sorted(Path(sandbox.__file__).parent.glob("*.py")):
        text = module_path.read_text()
        for name in chem.names:
            assert f'"{name}"' not in text, module_path.name
            assert f"'{name}'" not in text, module_path.name


def test_box_from_plane_corners_and_height_volume(chem: Chemistry) -> None:
    """Amendment 6: a box from two plane corners plus height fills its volume.

    Two downward rays land on the y=2 work plane at (3, 2, 3) and
    (5, 2, 4) with normal (0, 1, 0). Extending the second corner
    by height 3 along the normal gives the far corner (5, 4, 4).
    The box edit between those corners changes exactly the
    inclusive volume x 3..5, y 2..4, z 3..4, and swapping the
    corners gives the identical result.
    """
    material, empty_mask = _ray_grid(chem)
    hit_a = ray_pick_voxel((3.5, 10.0, 3.5), (0.0, -1.0, 0.0), material, empty_mask, plane=(1, 2))
    hit_b = ray_pick_voxel((5.5, 10.0, 4.5), (0.0, -1.0, 0.0), material, empty_mask, plane=(1, 2))
    _assert_hit(hit_a, (3, 2, 3), (0, 1, 0), (3, 3, 3), "plane")
    _assert_hit(hit_b, (5, 2, 4), (0, 1, 0), (5, 3, 4), "plane")
    normal = tuple(hit_a["normal"])
    height = 3
    corner_a = (hit_a["x"], hit_a["y"], hit_a["z"])
    corner_b = (hit_b["x"], hit_b["y"], hit_b["z"])
    far_b = tuple(corner_b[a] + normal[a] * (height - 1) for a in range(3))
    assert far_b == (5, 4, 4)
    rock = _id(chem, "rock")
    empty_id = _empty_id(chem)

    def box_edit(first: tuple, second: tuple) -> dict:
        """Return a box edit dict between two corner cells."""
        return {
            "op": "box",
            "x0": first[0],
            "y0": first[1],
            "z0": first[2],
            "x1": second[0],
            "y1": second[1],
            "z1": second[2],
            "material": rock,
        }

    cells = initial_cells(Config(SIZE, SIZE, SIZE), chem)
    snap = deepcopy(cells)
    out = apply_edit(cells, box_edit(corner_a, far_b), chem)
    assert_record_equal(cells, snap)
    expected = np.array(as_numpy(snap.material))
    expected[3:6, 2:5, 3:5] = rock
    np.testing.assert_array_equal(as_numpy(out.material), expected)
    for outside in ((2, 2, 3), (6, 2, 3), (3, 1, 3), (3, 5, 3), (3, 2, 2), (3, 2, 5)):
        assert int(out.material[outside]) == empty_id
    swapped = apply_edit(initial_cells(Config(SIZE, SIZE, SIZE), chem), box_edit(far_b, corner_a), chem)
    assert_record_equal(out, swapped)
