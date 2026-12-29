"""Shared builders and assertions for the headless sandbox core test modules."""

import dataclasses
import io
import json

import numpy as np
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.sim_adapter.agents.bodies import BodyConfig
from evolutionary_neural_networks.sim_adapter.cells import Config, initial_cells
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry
from evolutionary_neural_networks.sim_adapter.step import run_tick
from evolutionary_neural_networks.tensors import as_numpy
from evolutionary_neural_networks.viewer.sandbox.scene_io import Scene, empty_bodies

SIZE = 8


def _step_scene_canonical(scene, chem, n_ticks: int):
    """Repeat one-tick calls with the mixed scene's enabled passes and its implicit moisture default."""
    cells, start = scene.cells, scene.tick
    passes = ("move", "support", "heat", "fire", "fields", "moisture")
    rates = (1, 8, 2, 2, 2, 1)
    for tick in range(start, start + n_ticks):
        cells = run_tick(cells, chem, scene.rng_key, tick, passes=passes, rates=rates)
    return dataclasses.replace(scene, cells=cells, tick=start + n_ticks)


def _id(chem: Chemistry, name: str) -> int:
    """Return the material id for a name in a compiled catalog."""
    return chem.names.index(name)


def _empty_id(chem: Chemistry) -> int:
    """Return the first material id tagged empty in the catalog."""
    return int(np.argmax(as_numpy(chem.empty)))


def _bf16(value: float) -> float:
    """Return a float rounded through bfloat16, as cells store it."""
    return float(torch.tensor(value, dtype=torch.bfloat16))


def _modified(
    chem: Chemistry,
    size: int = SIZE,
    materials: dict | None = None,
    temps: dict | None = None,
    charges: dict | None = None,
    burns: dict | None = None,
    ages: dict | None = None,
    lights: dict | None = None,
) -> object:
    """Return initial cells with named materials and fields placed."""
    cells = initial_cells(Config(size, size, size), chem)
    material = as_numpy(cells.material).copy()
    for coord, name in (materials or {}).items():
        material[coord] = _id(chem, name)
    temp = as_numpy(cells.temp).copy()
    for coord, value in (temps or {}).items():
        temp[coord] = value
    charge = np.zeros(material.shape, dtype=np.int8)
    for coord, value in (charges or {}).items():
        charge[coord] = value
    burn = np.zeros(material.shape, dtype=np.uint8)
    for coord, value in (burns or {}).items():
        burn[coord] = value
    age = np.zeros(material.shape, dtype=np.uint8)
    for coord, value in (ages or {}).items():
        age[coord] = value
    light = np.zeros(material.shape, dtype=np.float32)
    for coord, value in (lights or {}).items():
        light[coord] = value
    return cells.replace(
        material=torch.as_tensor(material, dtype=torch.uint8),
        temp=torch.as_tensor(temp, dtype=torch.bfloat16),
        charge=torch.as_tensor(charge, dtype=torch.int8),
        burn=torch.as_tensor(burn, dtype=torch.uint8),
        age=torch.as_tensor(age, dtype=torch.uint8),
        light=torch.as_tensor(light, dtype=torch.bfloat16),
    )


def _brush_cells(center: tuple, radius: int, shape_name: str, size: int, include_shell: bool) -> set:
    """Return the cell set a cube or sphere brush touches under the shell guard."""
    found = set()
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            for dz in range(-radius, radius + 1):
                if shape_name == "sphere" and dx * dx + dy * dy + dz * dz > radius * radius:
                    continue
                cell = (center[0] + dx, center[1] + dy, center[2] + dz)
                if not all(0 <= c < size for c in cell):
                    continue
                if not include_shell and not all(1 <= c <= size - 2 for c in cell):
                    continue
                found.add(cell)
    return found


def _ray_grid(chem: Chemistry, size: int = SIZE, placements: dict | None = None):
    """Return a synthetic (material, empty_mask) pair for ray_pick_voxel."""
    material = np.full((size, size, size), _empty_id(chem), dtype=np.uint8)
    for coord, name in (placements or {}).items():
        material[coord] = _id(chem, name)
    return material, as_numpy(chem.empty)


def _assert_hit(hit, coord: tuple, normal: tuple, adjacent, kind: str) -> None:
    assert hit is not None
    assert (hit["x"], hit["y"], hit["z"]) == coord
    assert tuple(hit["normal"]) == normal
    assert (None if hit["adjacent"] is None else tuple(hit["adjacent"])) == adjacent
    assert hit["kind"] == kind


def _mixed_scene(chem: Chemistry) -> Scene:
    """Return a small mixed-field scene built on the empty_bodies helper."""
    cells = _modified(
        chem,
        size=6,
        materials={(2, 2, 2): "rock", (3, 3, 3): "water", (4, 4, 4): "fire", (5, 5, 5): "clay"},
        temps={(3, 3, 3): 90.0, (4, 4, 4): 800.0, (5, 5, 5): 33.5},
        charges={(2, 2, 2): -7, (5, 5, 5): 19},
        burns={(4, 4, 4): 5, (5, 5, 5): 3},
        ages={(2, 2, 2): 11, (5, 5, 5): 4},
        lights={(3, 3, 3): 1.5},
    )
    odor = np.zeros(cells.odor.shape, dtype=np.float32)
    odor[1, 2, 1] = 0.75
    sound = np.zeros(cells.sound.shape, dtype=np.float32)
    sound[2, 1, 2] = 2.25
    cells = cells.replace(
        odor=torch.as_tensor(odor, dtype=torch.bfloat16),
        sound=torch.as_tensor(sound, dtype=torch.bfloat16),
    )
    cfg = BodyConfig()
    bodies = empty_bodies(2, cfg)
    assert bodies.pos.shape == (2, 3) and bodies.alive.shape == (2,)
    assert not bool(np.any(as_numpy(bodies.alive)))
    bodies = bodies.replace(
        pos=torch.as_tensor([[3, 4, 3], [5, 5, 5]], dtype=torch.int32),
        facing=torch.as_tensor([1, 2], dtype=torch.int32),
        energy=torch.as_tensor([88.5, 42.25], dtype=torch.float32),
        health=torch.as_tensor([77.5, 3.25], dtype=torch.float32),
        body_temp=torch.as_tensor([21.5, -3.25], dtype=torch.float32),
        grounded=torch.as_tensor([True, False]),
        inv_mat=torch.as_tensor([[_id(chem, "water")], [_id(chem, "rock")]], dtype=torch.uint8),
        inv_temp=torch.as_tensor([[33.5], [-10.5]], dtype=torch.bfloat16),
        inv_age=torch.as_tensor([[4], [9]], dtype=torch.uint8),
        inv_burn=torch.as_tensor([[2], [1]], dtype=torch.uint8),
        inv_moisture=torch.as_tensor([[7], [0]], dtype=torch.uint8),
        inv_has=torch.as_tensor([[True], [False]]),
        alive=torch.as_tensor([True, False]),
    )
    return Scene(
        cells=cells,
        bodies=bodies,
        seed=42,
        tick=7,
        step=3,
        pass_enabled=(True, True, False, True, True, True, False, True),
        pass_rates=(1, 8, 2, 2, 2, 2, 8, 2),
        agent_kinds=("random", "fixed"),
        physics_ticks=4,
        rng_key=rng.key(12345),
        preset="contract_test",
    )


def _npz_dict(payload: bytes) -> dict:
    """Return a plain dict of arrays from npz bytes (no pickle)."""
    with np.load(io.BytesIO(payload), allow_pickle=False) as zipped:
        return {name: np.array(zipped[name]) for name in zipped.files}


def _meta_of(arrays: dict) -> dict:
    """Return the decoded meta_json object from stored scene arrays."""
    return json.loads(bytes(np.asarray(arrays["meta_json"], dtype=np.uint8)).decode("utf-8"))
