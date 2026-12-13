"""Shared helpers for the sandbox presets tests: scene asserts and a canonical subset stepper."""

import dataclasses

import jax
import numpy as np

from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES, DEFAULT_PASSES, run_ticks

CELLS_FIELDS = ("material", "temp", "charge", "burn", "age", "light", "odor", "sound")
BODIES_FIELDS = (
    "pos",
    "facing",
    "energy",
    "health",
    "body_temp",
    "grounded",
    "inv_mat",
    "inv_temp",
    "inv_age",
    "inv_burn",
    "inv_has",
    "alive",
)

_SHELL_MASKS: dict[tuple[int, int, int], np.ndarray] = {}


def apply_once_jitted(brain, params, carry, obs):
    """Apply `brain` once under a single jit and return its action.

    Mail 386 item 6: eager ``apply`` calls compile one kernel per op
    (the two builder kinds cost 99 compiles in round 3); one jit per
    brain folds the whole apply into a single compile.
    """
    action, _carry = jax.jit(brain.apply)(params, carry, obs)
    return action


def _mid(chem, name: str) -> int:
    """Return the catalog id for `name`."""
    return chem.names.index(name)


def _as_int(value) -> int:
    """Return a plain int from a scalar scene field."""
    return int(np.asarray(value))


def _counts(material, chem) -> np.ndarray:
    """Return per-material cell counts indexed by catalog id."""
    return np.bincount(np.asarray(material).ravel(), minlength=len(chem.names))


def _count(counts: np.ndarray, chem, name: str) -> int:
    """Return the cell count for material `name` from a counts array."""
    return int(counts[_mid(chem, name)])


def _centroid_y(material, material_id: int) -> float | None:
    """Return the mean y of cells holding `material_id`, or None when absent."""
    ys = np.nonzero(np.asarray(material) == material_id)[1]
    return float(ys.mean()) if ys.size else None


def _shell_mask(grid, chem) -> np.ndarray:
    """Return the shell cells of `grid` as `initial_cells` defines them."""
    from evolutionary_neural_networks.matter.cells import initial_cells

    key = (grid.size_x, grid.size_y, grid.size_z)
    if key not in _SHELL_MASKS:
        reference = initial_cells(grid, chem)
        _SHELL_MASKS[key] = np.asarray(reference.material) == _mid(chem, "bedrock")
    return _SHELL_MASKS[key]


def assert_shell_intact(material, grid, chem, label: str) -> None:
    """Assert every shell cell of `grid` still holds bedrock."""
    shell = _shell_mask(grid, chem)
    got = np.asarray(material)[shell]
    assert bool(np.all(got == _mid(chem, "bedrock"))), label


def _bits(arr) -> np.ndarray:
    """Return raw comparable bits, viewing 2-byte floats as uint16."""
    out = np.asarray(arr)
    if out.dtype.itemsize == 2:  # bfloat16 fields (temp, light, odor, sound, inv_temp)
        return out.view(np.uint16)
    return out


def _assert_bits_equal(first, second, label: str) -> None:
    """Assert two arrays match in shape, dtype, and raw bits."""
    first_arr = np.asarray(first)
    second_arr = np.asarray(second)
    assert first_arr.shape == second_arr.shape, label
    assert first_arr.dtype == second_arr.dtype, label
    np.testing.assert_array_equal(_bits(first_arr), _bits(second_arr), err_msg=label)


def assert_scene_roundtrip(scene, loaded, name: str) -> None:
    """Assert a saved and reloaded scene matches the original field by field."""
    for field in CELLS_FIELDS:
        _assert_bits_equal(getattr(scene.cells, field), getattr(loaded.cells, field), f"{name}: cells.{field}")
    for field in BODIES_FIELDS:
        _assert_bits_equal(getattr(scene.bodies, field), getattr(loaded.bodies, field), f"{name}: bodies.{field}")
    assert _as_int(loaded.seed) == _as_int(scene.seed), f"{name}: seed"
    assert _as_int(loaded.tick) == _as_int(scene.tick), f"{name}: tick"
    assert _as_int(loaded.step) == _as_int(scene.step), f"{name}: step"
    assert _as_int(loaded.physics_ticks) == _as_int(scene.physics_ticks), f"{name}: physics_ticks"
    assert loaded.preset == scene.preset, f"{name}: preset"
    assert list(loaded.agent_kinds) == list(scene.agent_kinds), f"{name}: agent_kinds"
    np.testing.assert_array_equal(
        np.asarray(loaded.pass_enabled), np.asarray(scene.pass_enabled), err_msg=f"{name}: pass_enabled"
    )
    np.testing.assert_array_equal(
        np.asarray(loaded.pass_rates), np.asarray(scene.pass_rates), err_msg=f"{name}: pass_rates"
    )
    if scene.rng_key is not None:
        _assert_bits_equal(scene.rng_key, loaded.rng_key, f"{name}: rng_key")


def stepped_subset(scene, chem, n_ticks: int, idxs: tuple[int, ...]):
    """Step `scene` with passes `idxs` at the shipped rates, calling `run_ticks` directly.

    This loops in Python over `run_ticks` with no compile; the presets
    tests step through `canonical_pass_jits` instead (mail 385).
    """
    passes = tuple(DEFAULT_PASSES[i] for i in idxs)
    rates = tuple(DEFAULT_PASS_RATES[i] for i in idxs)
    key = scene.rng_key if scene.rng_key is not None else jax.random.PRNGKey(int(scene.seed))
    new_cells = run_ticks(scene.cells, chem, key, int(scene.tick), n_ticks, passes, rates)
    return dataclasses.replace(scene, cells=new_cells, tick=int(scene.tick) + n_ticks)


def check_water_cycle(chem, scene, stepped) -> None:
    """Assert the water cycle turned: evaporation, condensation, or freezing."""
    before = _counts(scene.cells.material, chem)
    after = _counts(stepped.cells.material, chem)
    assert _count(before, chem, "water") > 0, "water_cycle: no water placed"
    evaporated = _count(after, chem, "vapor") > _count(before, chem, "vapor") or _count(after, chem, "steam") > _count(
        before, chem, "steam"
    )
    condensed = _count(after, chem, "water") > _count(before, chem, "water") and (
        _count(before, chem, "vapor") > 0 or _count(before, chem, "steam") > 0 or _count(before, chem, "ice") > 0
    )
    frozen = _count(after, chem, "ice") > _count(before, chem, "ice")
    assert evaporated or condensed or frozen, "water_cycle: water phase counts never changed"
    water_family = sum(_count(after, chem, part) for part in ("water", "vapor", "steam"))
    assert water_family > 0, "water_cycle: water family vanished"


def check_fire_cycle(chem, scene, stepped) -> None:
    """Assert the fire cycle ran: ash growth, smoke growth, or heat spread."""
    before = _counts(scene.cells.material, chem)
    after = _counts(stepped.cells.material, chem)
    assert _count(before, chem, "fire") > 0, "fire_cycle: no fire placed"
    assert int((np.asarray(scene.cells.burn) > 0).sum()) > 0, "fire_cycle: no burning cells placed"
    hot_before = int((np.asarray(scene.cells.temp).astype(np.float32) >= 100.0).sum())
    hot_after = int((np.asarray(stepped.cells.temp).astype(np.float32) >= 100.0).sum())
    ash_grew = _count(after, chem, "ash") > _count(before, chem, "ash")
    smoke_grew = _count(after, chem, "smoke") > _count(before, chem, "smoke")
    heat_spread = hot_after > hot_before
    assert ash_grew or smoke_grew or heat_spread, "fire_cycle: no ash, smoke, or heat spread"


def check_plant_cycle(chem, scene, stepped) -> None:
    """Assert the plant cycle turned: germination, seeding, or fruit."""
    before = _counts(scene.cells.material, chem)
    after = _counts(stepped.cells.material, chem)
    assert _count(before, chem, "seed") + _count(before, chem, "plant") > 0, "plant_cycle: no seed or plant placed"
    assert _count(before, chem, "water") > 0, "plant_cycle: no water placed"
    grew = (
        _count(after, chem, "plant") > _count(before, chem, "plant")
        or _count(after, chem, "fruit") > _count(before, chem, "fruit")
        or _count(after, chem, "seed") > _count(before, chem, "seed")
    )
    assert grew, "plant_cycle: no germination, seeding, or fruit"


def check_support_collapse(chem, scene, stepped) -> None:
    """Assert a breakable placed solid broke into its `break_into` product."""
    before = _counts(scene.cells.material, chem)
    after = _counts(stepped.cells.material, chem)
    break_into = np.asarray(chem.break_into)
    breakables = [idx for idx in range(len(chem.names)) if int(break_into[idx]) >= 0 and int(before[idx]) > 0]
    assert breakables, "support_collapse: no breakable material placed"
    broke = any(int(after[int(break_into[idx])]) > int(before[int(break_into[idx])]) for idx in breakables)
    assert broke, "support_collapse: no break product appeared"


def check_powder_flow(chem, scene, stepped) -> None:
    """Assert some placed powder centroid strictly decreased in y."""
    from evolutionary_neural_networks.matter.schema import POWDER

    before = _counts(scene.cells.material, chem)
    powder_ids = [idx for idx in range(len(chem.names)) if int(chem.state[idx]) == POWDER and int(before[idx]) > 0]
    assert powder_ids, "powder_flow: no powder placed"
    fell = any(
        (after_y := _centroid_y(stepped.cells.material, idx)) is not None
        and after_y < (_centroid_y(scene.cells.material, idx) or 0.0)
        for idx in powder_ids
    )
    assert fell, "powder_flow: no powder centroid moved down"


def run_plant_guard(chem, grid, seed: int, max_agents: int, step_fn) -> None:
    """Assert rooted plants and attached fruit never fall from the ecosystem preset.

    Amendment (mail 245, Gate 4 plant cycle guard): plant (span 0)
    directly above soil and fruit directly above a plant are
    supported, so the solids-fall change must not move them while
    rooted. Amended after slice-2 probing (brief 243 section
    1.2/2.3): powder soil can slide out from under a plant column
    in the move pass, after which the column legitimately falls
    intact and re-grounds on the soil below. The guard therefore
    pins end-state rootedness of every plant column and the
    attached fruit staying on top of its column. The shipped
    preset places its fruit on soil, never adjacent to a plant,
    so one fruit is attached directly above the topmost plant.
    `step_fn(scene)` returns the scene stepped by the caller ticks.
    """
    import jax.numpy as jnp

    from evolutionary_neural_networks.scenarios.sandbox_presets import build_preset_scene

    scene = build_preset_scene("ecosystem", grid, chem, seed=seed, max_agents=max_agents)
    material = np.asarray(scene.cells.material)
    plant_id, fruit_id, soil_id = _mid(chem, "plant"), _mid(chem, "fruit"), _mid(chem, "soil")
    plant_coords = np.argwhere(material == plant_id)
    fruit_coords = [tuple(int(v) for v in coord) for coord in np.argwhere(material == fruit_id)]
    assert plant_coords.shape[0] > 0, "ecosystem: no plant placed"
    assert fruit_coords, "ecosystem: no fruit placed"

    def on_soil(mat: np.ndarray) -> int:
        return int(((mat == plant_id)[:, 1:, :] & (mat == soil_id)[:, :-1, :]).sum())

    assert on_soil(material) > 0, "ecosystem: no plant rooted on soil"
    air_id = _mid(chem, "air")
    candidates = [
        coord
        for coord in plant_coords
        if int(coord[1]) <= grid.size_y - 3 and int(material[int(coord[0]), int(coord[1]) + 1, int(coord[2])]) == air_id
    ]
    assert candidates, "ecosystem: no plant with air above it"
    top = max(candidates, key=lambda coord: int(coord[1]))
    attached = (int(top[0]), int(top[1]) + 1, int(top[2]))
    new_material = material.copy()
    new_material[attached] = fruit_id
    scene = dataclasses.replace(scene, cells=scene.cells.replace(material=jnp.asarray(new_material, jnp.uint8)))

    stepped = step_fn(scene)
    _assert_plant_guard_endstate(stepped, chem, material, fruit_coords, attached, on_soil)


def _assert_plant_guard_endstate(stepped, chem, material, fruit_coords, attached, on_soil) -> None:
    """Assert every plant column stayed rooted and no fruit fell in `stepped`."""
    plant_id, fruit_id, soil_id = _mid(chem, "plant"), _mid(chem, "fruit"), _mid(chem, "soil")
    after = np.asarray(stepped.cells.material)
    assert int((after == plant_id).sum()) == int((material == plant_id).sum()), "ecosystem: plant count changed"
    lowest: dict[tuple[int, int], int] = {}
    for px, py, pz in np.argwhere(after == plant_id):
        key = (int(px), int(pz))
        lowest[key] = min(lowest.get(key, int(py)), int(py))
    assert lowest, "ecosystem: all plants gone after 32 ticks"
    for (px, pz), ly in lowest.items():
        assert ly > 0 and int(after[px, ly - 1, pz]) == soil_id, (
            f"ecosystem: plant column {(px, pz)} not rooted on soil (lowest y={ly})"
        )
    assert on_soil(after) == len(lowest), "ecosystem: on-soil plant count != plant columns"
    for coord in fruit_coords:
        assert int(after[coord]) == fruit_id, f"ecosystem: preset fruit fell or changed at {coord}"
    host_top = max(
        int(py) for px, py, pz in np.argwhere(after == plant_id) if (int(px), int(pz)) == (attached[0], attached[2])
    )
    assert int(after[attached[0], host_top + 1, attached[2]]) == fruit_id, (
        "ecosystem: fruit attached to plant fell or changed"
    )
