"""Tests for the matter viewer payload encoder."""

import base64
import json

import numpy as np
import torch

from evolutionary_neural_networks.scenarios.world import WorldState
from evolutionary_neural_networks.sim_adapter.agents.bodies import Bodies
from evolutionary_neural_networks.sim_adapter.cells import Config, initial_cells
from evolutionary_neural_networks.sim_adapter.chemistry import GAS, LIQUID, POWDER, SOLID, Chemistry
from evolutionary_neural_networks.tensors import as_numpy, updated
from evolutionary_neural_networks.viewer.render import (
    OVERLAY_NAMES,
    STATE_NAMES,
    encode_agents,
    encode_host_snapshot,
    encode_snapshot,
    metrics_row,
    palette_info,
    quantize_field,
    top_view,
)


def _bodies(rock_id: int, inventory_size: int = 1) -> Bodies:
    count = 3
    inv_has = np.zeros((count, inventory_size), dtype=bool)
    inv_mat = np.zeros((count, inventory_size), dtype=np.uint8)
    if inventory_size > 0:
        inv_has[0, 0] = True
        inv_mat[0, 0] = rock_id
    return Bodies(
        pos=torch.as_tensor([[1, 1, 1], [2, 1, 2], [2, 2, 1]], dtype=torch.int32),
        facing=torch.as_tensor([2, 0, 1], dtype=torch.int32),
        energy=torch.as_tensor([np.nan, 0.0, 12.34567], dtype=torch.float32),
        health=torch.as_tensor([80.0, 0.0, 99.999], dtype=torch.float32),
        body_temp=torch.as_tensor([20.5, 20.0, 37.25], dtype=torch.float32),
        grounded=torch.as_tensor([True, False, False], dtype=torch.bool),
        inv_mat=torch.as_tensor(inv_mat),
        inv_temp=torch.zeros((count, inventory_size), dtype=torch.bfloat16),
        inv_age=torch.zeros((count, inventory_size), dtype=torch.uint8),
        inv_burn=torch.zeros((count, inventory_size), dtype=torch.uint8),
        inv_has=torch.as_tensor(inv_has),
        alive=torch.as_tensor([True, False, True], dtype=torch.bool),
    )


def _state(chem: Chemistry, temp_at_212: float = 40.0) -> WorldState:
    cells = initial_cells(Config(4, 4, 4), chem)
    rock_id = chem.names.index("rock")
    sand_id = chem.names.index("sand")
    material = cells.material.clone()
    material[1, 2, 1], material[2, 2, 2] = rock_id, sand_id
    temp = torch.zeros_like(cells.temp)
    odor, sound = torch.zeros_like(cells.odor), torch.zeros_like(cells.sound)
    temp[2, 1, 2], odor[1, 0, 1], sound[0, 1, 0] = temp_at_212, 0.8, 0.4
    cells = cells.replace(material=material, temp=temp, odor=odor, sound=sound)
    return WorldState(
        cells=cells,
        bodies=_bodies(rock_id),
        brain_carry=torch.zeros((3,), dtype=torch.float32),
        last_reward_delta=torch.zeros((3,), dtype=torch.float32),
        tick=torch.as_tensor(7, dtype=torch.int32),
        step=torch.as_tensor(5, dtype=torch.int32),
        key=torch.zeros(2, dtype=torch.int32),
    )


def _decode(payload: str, shape: tuple[int, ...]) -> np.ndarray:
    """Decode a base64 uint8 payload back into an array of `shape`."""
    return np.frombuffer(base64.b64decode(payload), dtype=np.uint8).reshape(shape)


def test_palette_info(chem: Chemistry) -> None:
    info = palette_info(chem)
    count = len(chem.names)
    assert info["names"] == list(chem.names)
    assert len(info["colors"]) == count
    assert all(len(rgb) == 3 and all(0 <= c <= 255 for c in rgb) for rgb in info["colors"])
    assert len(info["states"]) == count
    assert all(code in (0, 1, 2, 3) for code in info["states"])
    assert len(info["empty"]) == count
    assert all(isinstance(flag, bool) for flag in info["empty"])
    assert STATE_NAMES == ("solid", "powder", "liquid", "gas")
    assert STATE_NAMES[SOLID] == "solid"
    assert STATE_NAMES[POWDER] == "powder"
    assert STATE_NAMES[LIQUID] == "liquid"
    assert STATE_NAMES[GAS] == "gas"
    json.dumps(info, allow_nan=False)


def test_quantize_field_ranges() -> None:
    values, lo, hi = quantize_field(np.array([0.0, 1.0, 4.0]))
    assert (lo, hi) == (0.0, 4.0)
    assert values.dtype == np.uint8
    assert values.tolist() == [0, 64, 255]

    flat, flo, fhi = quantize_field(np.array([3.0, 3.0]))
    assert (flo, fhi) == (3.0, 3.0)
    assert flat.tolist() == [0, 0]

    all_nan, nlo, nhi = quantize_field(np.array([np.nan, np.inf, -np.inf]))
    assert (nlo, nhi) == (0.0, 0.0)
    assert all_nan.tolist() == [0, 0, 0]

    mixed, _, _ = quantize_field(np.array([np.nan, np.inf, -np.inf, 2.0, 6.0]))
    assert mixed.tolist() == [0, 0, 0, 0, 255]


def test_quantize_field_bfloat16_and_clamping() -> None:
    """Quantize reads bfloat16 input and clamps to explicit bounds."""
    values, lo, hi = quantize_field(torch.as_tensor([0.0, 0.5, 1.0], dtype=torch.bfloat16))
    assert (lo, hi) == (0.0, 1.0)
    assert values.dtype == np.uint8
    assert values.tolist() == [0, 128, 255]

    clamped, clo, chi = quantize_field(np.array([-50.0, 50.0, 150.0]), lo=0.0, hi=100.0)
    assert (clo, chi) == (0.0, 100.0)
    assert clamped.tolist() == [0, 128, 255]


def test_top_view_ceiling_and_fallback() -> None:
    material = np.zeros((2, 4, 2), dtype=np.uint8)
    material[:, 3, :] = 1
    material[0, 2, 0] = 1
    material[1, 1, 0] = 1
    material[1, 0, 1] = 1
    empty_mask = np.array([True, False])
    top_material, top_y = top_view(material, empty_mask)
    assert top_material.shape == (2, 2)
    assert top_y.shape == (2, 2)
    assert top_y.dtype == np.uint8
    assert int(top_y[0, 0]) == 2 and int(top_material[0, 0]) == 1
    assert int(top_y[1, 0]) == 1 and int(top_material[1, 0]) == 1
    assert int(top_y[0, 1]) == 0 and int(top_material[0, 1]) == 0
    assert int(top_y[1, 1]) == 0 and int(top_material[1, 1]) == 1


def test_burning_mask_uses_material_wire_order_and_omits_unlit_frames(chem: Chemistry) -> None:
    state = _state(chem)
    state.cells.burn.zero_()
    assert "burning" not in encode_snapshot(state, chem)
    state.cells.burn[2, 1, 0] = 200
    state.cells.burn[1, 3, 2] = 1
    mask = base64.b64decode(encode_snapshot(state, chem)["burning"])
    assert mask == bytes([1 << 6, 0, 0, 0, 0, 1 << 5, 0, 0])


def test_encode_snapshot_decode(chem: Chemistry) -> None:
    state = _state(chem)
    snap = encode_snapshot(state, chem)
    json.dumps(snap, allow_nan=False)
    assert snap["step"] == 5
    assert snap["tick"] == 7
    assert snap["shape"] == [4, 4, 4]
    assert set(snap["overlays"]) == set(OVERLAY_NAMES)

    rock_id = chem.names.index("rock")
    sand_id = chem.names.index("sand")
    bedrock_id = chem.names.index("bedrock")
    original = as_numpy(state.cells.material, dtype=np.uint8)
    decoded = _decode(snap["material"], (4, 4, 4))
    assert np.array_equal(decoded, np.transpose(original, (2, 1, 0)))
    assert int(decoded[1, 2, 1]) == rock_id
    assert int(decoded[2, 2, 2]) == sand_id

    top_material = _decode(snap["top_material"], (4, 4))
    top_y = _decode(snap["top_y"], (4, 4))
    assert int(top_y[1, 1]) == 2 and int(top_material[1, 1]) == rock_id
    assert int(top_y[2, 2]) == 2 and int(top_material[2, 2]) == sand_id
    assert int(top_y[2, 1]) == 0 and int(top_material[2, 1]) == bedrock_id

    temp = snap["overlays"]["temp"]
    assert temp["lo"] == 0.0 and temp["hi"] == 100.0
    temp_decoded = _decode(temp["data"], (4, 4, 4))
    assert int(temp_decoded[2, 1, 2]) == 102

    odor = snap["overlays"]["odor"]
    assert odor["shape"] == [2, 2, 2]
    odor_decoded = _decode(odor["data"], (2, 2, 2))
    assert int(odor_decoded[1, 0, 1]) == 204
    assert int(odor_decoded[0, 0, 0]) == 0

    sound = snap["overlays"]["sound"]
    assert sound["shape"] == [2, 2, 2]
    sound_decoded = _decode(sound["data"], (2, 2, 2))
    assert int(sound_decoded[0, 1, 0]) == 102

    light = snap["overlays"]["light"]
    assert light["lo"] == 0.0 and light["hi"] == 1.0
    assert int(_decode(light["data"], (4, 4, 4)).sum()) == 0


def test_encode_snapshot_agents(chem: Chemistry) -> None:
    snap = encode_snapshot(_state(chem), chem)
    agents = snap["agents"]
    json.dumps(agents, allow_nan=False)
    rock_id = chem.names.index("rock")
    assert agents["slot"] == [0, 1, 2]
    assert agents["alive"] == [True, False, True]
    assert agents["x"] == [1, 2, 2]
    assert agents["y"] == [1, 1, 2]
    assert agents["z"] == [1, 2, 1]
    assert agents["facing"] == [2, 0, 1]
    assert agents["energy"] == [0.0, 0.0, 12.35]
    assert agents["health"] == [80.0, 0.0, 100.0]
    assert agents["body_temp"] == [20.5, 20.0, 37.25]
    assert agents["grounded"] == [True, False, False]
    assert agents["inv_has"] == [True, False, False]
    assert agents["inv_mat"] == [rock_id, 0, 0]


def test_encode_agents_empty_inventory() -> None:
    bodies = _bodies(rock_id=1, inventory_size=0)
    agents = encode_agents(bodies)
    json.dumps(agents, allow_nan=False)
    assert agents["inv_has"] == [False, False, False]
    assert agents["inv_mat"] == [0, 0, 0]
    assert agents["alive"] == [True, False, True]


def test_encode_agents_shows_the_top_item_the_count_and_the_oxygen() -> None:
    bodies = _bodies(rock_id=1, inventory_size=3)
    bodies = bodies.replace(
        inv_has=torch.as_tensor([[True, True, False], [False] * 3, [True] * 3]),
        inv_mat=torch.as_tensor([[1, 2, 9], [9, 9, 9], [3, 4, 5]], dtype=torch.uint8),
        oxygen=torch.as_tensor([0.25, 0.0, 1.0], dtype=torch.float32),
    )
    agents = encode_agents(bodies)
    assert (agents["inv_count"], agents["inv_mat"][0], agents["inv_mat"][2]) == ([2, 0, 3], 2, 5)
    assert agents["oxygen"] == [0.25, 0.0, 1.0]


def test_top_view_rows_run_along_z(chem: Chemistry) -> None:
    state = _state(chem)
    cells = state.cells.replace(material=updated(state.cells.material, (2, 2, 1), chem.names.index("sand")))
    snap = encode_host_snapshot(0, 0, cells, state.bodies, as_numpy(chem.empty))
    assert _decode(snap["top_y"], (4, 4))[1:3, 1:3].tolist() == [[2, 2], [0, 2]]


def test_encode_host_snapshot_negative_temp(chem: Chemistry) -> None:
    state = _state(chem, temp_at_212=-20.0)
    snap = encode_host_snapshot(0, 0, state.cells, state.bodies, as_numpy(chem.empty))
    temp = snap["overlays"]["temp"]
    assert temp["lo"] == -20.0
    assert temp["hi"] == 100.0
    decoded = _decode(temp["data"], (4, 4, 4))
    assert int(decoded[2, 1, 2]) == 0
    json.dumps(snap, allow_nan=False)


def test_metrics_row() -> None:
    row = metrics_row(
        3,
        9,
        {"alive_count": torch.as_tensor(2), "energy_mean": float("nan"), "health_mean": float("inf")},
    )
    assert row == {"step": 3, "tick": 9, "alive_count": 2, "energy_mean": None, "health_mean": None}
    json.dumps(row, allow_nan=False)

    normal = metrics_row(4, 10, {"alive_count": 1, "energy_mean": 12.5, "health_mean": 80.0})
    assert normal == {"step": 4, "tick": 10, "alive_count": 1, "energy_mean": 12.5, "health_mean": 80.0}
    json.dumps(normal, allow_nan=False)

    missing = metrics_row(0, 0, None)
    assert missing == {"step": 0, "tick": 0, "alive_count": 0, "energy_mean": None, "health_mean": None}
    json.dumps(missing, allow_nan=False)
