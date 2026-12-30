"""Contract tests for headless sandbox scene save, load, replay, and catalog remapping."""

import dataclasses
import io
import json

import numpy as np
import pytest
import torch
from _sandbox_core_helpers import (
    _id,
    _meta_of,
    _mixed_scene,
    _npz_dict,
    _step_scene_canonical,
)
from _scene_assertions import assert_record_equal, assert_scene_equal

from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry
from evolutionary_neural_networks.tensors import updated
from evolutionary_neural_networks.viewer.sandbox import scene_io as sandbox
from evolutionary_neural_networks.viewer.sandbox.scene_io import load_scene, save_scene, step_scene_ticks

pytestmark = pytest.mark.xdist_group("passes")


MIXED_SCENE_KEYS = {
    "format_version",
    "seed",
    "tick",
    "step",
    "physics_ticks",
    "rng_key",
    "pass_enabled",
    "pass_rates",
    "meta_json",
    "material",
    "temp",
    "charge",
    "burn",
    "age",
    "light",
    "odor",
    "sound",
    "dig_progress",
    "moisture",
    "pos",
    "facing",
    "energy",
    "health",
    "body_temp",
    "grounded",
    "oxygen",
    "alive",
    "inv_mat",
    "inv_temp",
    "inv_age",
    "inv_burn",
    "inv_moisture",
    "inv_has",
}


def test_scene_comparison_detects_each_changed_tensor(chem):
    scene = _mixed_scene(chem)
    for group in ("cells", "bodies"):
        record = getattr(scene, group)
        for field in dataclasses.fields(record):
            original = getattr(record, field.name)
            if original is None:
                changed = torch.zeros(1)
            else:
                changed = original.clone()
                changed.view(torch.uint8).flatten()[0] ^= 1
            other = dataclasses.replace(scene, **{group: record.replace(**{field.name: changed})})
            with pytest.raises(AssertionError, match=field.name):
                assert_scene_equal(scene, other)


def test_scene_save_load_bit_identical_and_replay_identical(chem: Chemistry, tmp_path) -> None:
    """Save/load bit-identical; 2-tick replay deterministic; production 0-tick unchanged.
    Every Cells/Bodies field (bfloat16 bits), seed, tick, step, physics_ticks, rng_key, pass arrays, agent_kinds, and
    preset survive. Replay steps both 2 ticks via `_step_scene_canonical`."""
    assert sandbox.SCENE_FORMAT_VERSION == 2
    scene = _mixed_scene(chem)
    buf = io.BytesIO()
    save_scene(buf, scene, chem)
    payload = buf.getvalue()
    stored = _npz_dict(payload)
    assert MIXED_SCENE_KEYS <= stored.keys()
    assert int(np.asarray(stored["format_version"]).item()) == 2
    meta = _meta_of(stored)
    assert tuple(meta["material_names"]) == chem.names
    assert tuple(meta["agent_kinds"]) == scene.agent_kinds
    assert meta["preset"] == scene.preset
    loaded = load_scene(io.BytesIO(payload), chem)
    assert_scene_equal(scene, loaded)
    save_scene(tmp_path / "scene.npz", scene, chem)
    assert_scene_equal(scene, load_scene(tmp_path / "scene.npz", chem))

    bare = dataclasses.replace(scene, rng_key=None, preset=None)
    buf = io.BytesIO()
    save_scene(buf, bare, chem)
    loaded_bare = load_scene(io.BytesIO(buf.getvalue()), chem)
    assert loaded_bare.rng_key is None and loaded_bare.preset is None
    assert_scene_equal(bare, loaded_bare)

    stepped = _step_scene_canonical(scene, chem, 2)
    replayed = _step_scene_canonical(loaded, chem, 2)
    assert_scene_equal(stepped, replayed)
    prod = step_scene_ticks(scene, chem, 0)
    assert_scene_equal(scene, prod)  # tick, step, bodies, and cells unchanged at 0 ticks
    before_temp = scene.cells.temp.view(torch.uint16)
    after_temp = stepped.cells.temp.view(torch.uint16)
    assert not torch.equal(before_temp, after_temp)


def test_step_scene_ticks_matches_canonical_two_ticks(chem: Chemistry) -> None:
    """Production 2-tick `step_scene_ticks` matches `_step_scene_canonical` bit for bit."""
    scene = _mixed_scene(chem)
    assert_scene_equal(step_scene_ticks(scene, chem, 2), _step_scene_canonical(scene, chem, 2))


def test_scene_load_remaps_reordered_catalog_and_rejects_missing(chem: Chemistry) -> None:
    """Reordered stored material ids remap by name; a missing used name raises.

    The saved npz is tampered directly: the rock and water names swap in meta_json and their ids swap in material and
    inv_mat. Only the numbering changed, so loading against the original catalog must reproduce the scene bit for bit.
    A used material renamed to a name absent from the catalog must raise ValueError.
    """
    scene = _mixed_scene(chem)
    buf = io.BytesIO()
    save_scene(buf, scene, chem)
    stored = _npz_dict(buf.getvalue())
    rock, water = _id(chem, "rock"), _id(chem, "water")

    def swapped_ids(values: np.ndarray) -> np.ndarray:
        """Return ids with rock and water swapped."""
        out = np.array(values)
        was_rock, was_water = out == rock, out == water
        out[was_rock], out[was_water] = water, rock
        return out

    meta = _meta_of(stored)
    names = list(meta["material_names"])
    i, j = names.index("rock"), names.index("water")
    names[i], names[j] = names[j], names[i]
    meta["material_names"] = names
    stored["meta_json"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    stored["material"] = swapped_ids(stored["material"])
    stored["inv_mat"] = swapped_ids(stored["inv_mat"])
    tampered = io.BytesIO()
    np.savez(tampered, **stored)
    tampered.seek(0)
    loaded = load_scene(tampered, chem)
    assert_record_equal(scene.cells, loaded.cells)
    assert_record_equal(scene.bodies, loaded.bodies)

    buf = io.BytesIO()
    save_scene(buf, scene, chem)
    stored = _npz_dict(buf.getvalue())
    meta = _meta_of(stored)
    names = list(meta["material_names"])
    names[names.index("rock")] = "rock_missing_xyz"
    meta["material_names"] = names
    stored["meta_json"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    missing = io.BytesIO()
    np.savez(missing, **stored)
    missing.seek(0)
    with pytest.raises(ValueError):
        load_scene(missing, chem)


def test_survival_fields_round_trip_and_legacy_defaults(chem):
    scene = _mixed_scene(chem)
    scene = dataclasses.replace(
        scene,
        cells=scene.cells.replace(
            dig_progress=updated(scene.cells.dig_progress, (5, 5, 5), 2),
            moisture=updated(scene.cells.moisture, (2, 2, 2), 9),
        ),
        bodies=scene.bodies.replace(oxygen=updated(scene.bodies.oxygen, 0, 0.25)),
    )
    output = io.BytesIO()
    save_scene(output, scene, chem)
    restored = load_scene(io.BytesIO(output.getvalue()), chem)
    assert torch.equal(restored.cells.dig_progress, scene.cells.dig_progress)
    assert torch.equal(restored.cells.moisture, scene.cells.moisture)
    assert torch.equal(restored.bodies.oxygen, scene.bodies.oxygen)
    old = _npz_dict(output.getvalue())
    del old["oxygen"], old["dig_progress"], old["inv_moisture"]
    legacy = io.BytesIO()
    np.savez(legacy, **old)
    loaded = load_scene(io.BytesIO(legacy.getvalue()), chem)
    assert not loaded.cells.dig_progress.any() and not loaded.bodies.inv_moisture.any()
    assert (loaded.bodies.oxygen == 1).all()


def test_scene_preserves_unsigned_key_words_and_bfloat16_payload(chem):
    scene = _mixed_scene(chem)
    raw = scene.cells.temp.view(torch.uint16).clone()
    raw[2, 2, 2] = 0x7FC1
    cells = scene.cells.replace(temp=raw.view(torch.bfloat16))
    scene = dataclasses.replace(scene, cells=cells, rng_key=torch.tensor([-1, -2147483648], dtype=torch.int32))
    output = io.BytesIO()
    save_scene(output, scene, chem)
    stored = _npz_dict(output.getvalue())
    assert stored["rng_key"].dtype == np.uint32
    assert stored["rng_key"].tolist() == [0xFFFFFFFF, 0x80000000]
    assert stored["temp"].dtype == np.uint16 and stored["temp"][2, 2, 2] == 0x7FC1
    restored = load_scene(io.BytesIO(output.getvalue()), chem)
    assert restored.rng_key.dtype == torch.int32
    assert_scene_equal(scene, restored)
