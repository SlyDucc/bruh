"""Contract tests for headless sandbox scene save, load, replay, and catalog remapping."""

import dataclasses
import io
import json

import numpy as np
import pytest
from _sandbox_core_helpers import (
    BODIES_FIELDS,
    CELLS_FIELDS,
    _assert_bodies_bit_equal,
    _assert_cells_bit_equal,
    _assert_scene_equal,
    _id,
    _meta_of,
    _mixed_scene,
    _npz_dict,
    _step_scene_canonical,
)

from evolutionary_neural_networks.matter import sandbox
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.sandbox import load_scene, save_scene, step_scene_ticks

pytestmark = pytest.mark.xdist_group("passes")


def test_scene_save_load_bit_identical_and_replay_identical(chem: Chemistry, canonical_pass_jits, tmp_path) -> None:
    """Save/load bit-identical; 2-tick replay deterministic; production 0-tick unchanged.
    Every Cells/Bodies field (bfloat16 bits), seed, tick, step, physics_ticks, rng_key, pass arrays, agent_kinds, and
    preset survive. Replay steps both 2 ticks via `_step_scene_canonical`."""
    assert sandbox.SCENE_FORMAT_VERSION == 2
    scene = _mixed_scene(chem)
    buf = io.BytesIO()
    save_scene(buf, scene, chem)
    payload = buf.getvalue()
    stored = _npz_dict(payload)
    expected_keys = {
        "format_version",
        "seed",
        "tick",
        "step",
        "physics_ticks",
        "rng_key",
        "pass_enabled",
        "pass_rates",
        "meta_json",
        *CELLS_FIELDS,
        *BODIES_FIELDS,
    }
    assert expected_keys <= set(stored.keys())
    assert int(np.asarray(stored["format_version"]).item()) == 2
    meta = _meta_of(stored)
    assert tuple(meta["material_names"]) == chem.names
    assert tuple(meta["agent_kinds"]) == scene.agent_kinds
    assert meta["preset"] == scene.preset
    loaded = load_scene(io.BytesIO(payload), chem)
    _assert_scene_equal(scene, loaded)
    save_scene(tmp_path / "scene.npz", scene, chem)
    _assert_scene_equal(scene, load_scene(tmp_path / "scene.npz", chem))

    bare = dataclasses.replace(scene, rng_key=None, preset=None)
    buf = io.BytesIO()
    save_scene(buf, bare, chem)
    loaded_bare = load_scene(io.BytesIO(buf.getvalue()), chem)
    assert loaded_bare.rng_key is None and loaded_bare.preset is None
    _assert_scene_equal(bare, loaded_bare)

    stepped = _step_scene_canonical(scene, canonical_pass_jits, 2)
    replayed = _step_scene_canonical(loaded, canonical_pass_jits, 2)
    _assert_scene_equal(stepped, replayed)
    prod = step_scene_ticks(scene, chem, 0)
    _assert_scene_equal(scene, prod)  # tick, step, bodies, and cells unchanged at 0 ticks
    before_temp = np.asarray(scene.cells.temp).view(np.uint16)
    after_temp = np.asarray(stepped.cells.temp).view(np.uint16)
    assert not np.array_equal(before_temp, after_temp)


@pytest.mark.slow
def test_step_scene_ticks_matches_canonical_two_ticks(chem: Chemistry, canonical_pass_jits) -> None:
    """Production 2-tick `step_scene_ticks` matches `_step_scene_canonical` bit for bit (slow)."""
    scene = _mixed_scene(chem)
    _assert_scene_equal(step_scene_ticks(scene, chem, 2), _step_scene_canonical(scene, canonical_pass_jits, 2))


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
    _assert_cells_bit_equal(scene.cells, loaded.cells)
    _assert_bodies_bit_equal(scene.bodies, loaded.bodies)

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
            dig_progress=scene.cells.dig_progress.at[5, 5, 5].set(2),
            moisture=scene.cells.moisture.at[2, 2, 2].set(9),
        ),
        bodies=scene.bodies.replace(oxygen=scene.bodies.oxygen.at[0].set(0.25)),
    )
    output = io.BytesIO()
    save_scene(output, scene, chem)
    restored = load_scene(io.BytesIO(output.getvalue()), chem)
    np.testing.assert_array_equal(restored.cells.dig_progress, scene.cells.dig_progress)
    np.testing.assert_array_equal(restored.cells.moisture, scene.cells.moisture)
    np.testing.assert_array_equal(restored.bodies.oxygen, scene.bodies.oxygen)
    old = _npz_dict(output.getvalue())
    del old["oxygen"], old["dig_progress"], old["inv_moisture"]
    legacy = io.BytesIO()
    np.savez(legacy, **old)
    loaded = load_scene(io.BytesIO(legacy.getvalue()), chem)
    assert not np.any(loaded.cells.dig_progress) and not np.any(loaded.bodies.inv_moisture)
    assert np.all(np.asarray(loaded.bodies.oxygen) == 1)
