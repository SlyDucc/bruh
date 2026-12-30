"""Tests for the health metrics and cycle detectors (ADR 0012).

Tests may name materials to look ids up. The module under test names none: every mask comes from catalog fields alone.
"""

import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.scenarios.health import (
    CycleCounts,
    build_health_masks,
    check_move_conservation,
    cycles_complete,
    delete_edible,
    detect_tick_cycles,
    edible_count,
    material_counts,
    measure_health,
    measure_recovery,
)
from evolutionary_neural_networks.sim_adapter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.sim_adapter.flow import enable_flow
from evolutionary_neural_networks.tensors import tree_leaves, tree_stack

_FIELDS = ("evap", "condense", "ignitions", "burnouts", "post_fire_growth", "sprouts", "seed_emits", "maturations")


def _id(chem: Chemistry, name: str) -> int:
    """Return the catalog id of one named material."""
    return chem.names.index(name)


def _has(chem: Chemistry, mask: torch.Tensor, name: str) -> bool:
    """Return whether one mask holds for one named material."""
    return bool(mask[_id(chem, name)])


def _cells_with(chem: Chemistry, placements: dict, size: int = 6) -> Cells:
    """Return a `size` cubed world with named materials placed in the interior.

    Each placement value is a material name, or a `(name, burn, age)`
    tuple. Coordinates are `(x, y, z)` with every index from 1 to 4,
    so every placed cell lies in the interior the detectors read.
    """
    cells = initial_cells(Config(size, size, size), chem)
    for coord, value in placements.items():
        name, burn_ticks, age_ticks = (value, 0, 0) if isinstance(value, str) else value
        cells.material[coord] = _id(chem, name)
        cells.burn[coord] = burn_ticks
        cells.age[coord] = age_ticks
    return cells


def _counts_dict(counts: CycleCounts) -> dict:
    """Return every cycle count field as a plain Python int."""
    return {field: int(getattr(counts, field)) for field in _FIELDS}


def _detect(prev: Cells, nxt: Cells, chem: Chemistry, counts: CycleCounts, seen: torch.Tensor):
    return detect_tick_cycles(prev, nxt, chem, build_health_masks(chem), counts, seen)


def test_health_masks_match_shipped_catalog(chem: Chemistry) -> None:
    masks = build_health_masks(chem)
    assert _has(chem, masks.empty, "air") and not _has(chem, masks.empty, "water")
    for name in ("seed", "plant", "fruit", "rot"):
        assert _has(chem, masks.edible, name), name
    for name in ("soil", "water", "air"):
        assert not _has(chem, masks.edible, name), name
    assert _has(chem, masks.evap_liquid, "water") and not _has(chem, masks.evap_liquid, "steam")
    assert _has(chem, masks.condense_vapor, "steam") and not _has(chem, masks.condense_vapor, "water")
    for name in ("oil", "wood", "plant"):
        assert _has(chem, masks.combustible, name), name
    for name in ("water", "rock", "air"):
        assert not _has(chem, masks.combustible, name), name
    for name in ("ash", "smoke"):
        assert _has(chem, masks.burn_product, name), name
    for name in ("wood", "water"):
        assert not _has(chem, masks.burn_product, name), name
    assert _has(chem, masks.sprouter, "seed") and not _has(chem, masks.sprouter, "plant")
    assert _has(chem, masks.grower, "plant") and not _has(chem, masks.grower, "seed")
    assert not _has(chem, masks.sprouter, "rot")
    assert not _has(chem, masks.grower, "rot")
    for name in ("seed", "plant", "fruit", "rot"):
        assert _has(chem, masks.aging_edible, name), name
    for name in ("soil",):
        assert not _has(chem, masks.aging_edible, name), name


def test_move_conservation_on_tiny_grid(chem: Chemistry) -> None:
    """Twenty move-only ticks conserve every material count exactly."""
    cells = _cells_with(chem, {(2, 4, 2): "sand", (3, 2, 3): "water", (2, 3, 3): "water", (4, 4, 4): "sand"})
    conserved, before, after = check_move_conservation(cells, chem, rng.key(0), 20)
    assert conserved
    assert torch.equal(before, material_counts(cells.material, len(chem.names)))
    assert torch.equal(after, before)
    assert int(after.sum()) == 6 * 6 * 6


def test_delete_edible_clears_all_edible_and_preserves_rest(chem: Chemistry) -> None:
    cells = _cells_with(
        chem,
        {
            (1, 1, 1): ("seed", 5, 7),
            (2, 1, 1): ("plant", 5, 7),
            (3, 1, 1): ("fruit", 5, 7),
            (1, 2, 1): ("soil", 0, 2),
            (2, 2, 1): "water",
            (3, 2, 1): ("rot", 5, 7),
        },
    )
    temp = cells.temp.clone()
    for coord in ((1, 1, 1), (2, 1, 1), (3, 1, 1), (3, 2, 1)):
        temp[coord] = 99.0
    temp[1, 2, 1] = 55.0
    cells = cells.replace(temp=temp)
    masks = build_health_masks(chem)
    assert int(edible_count(cells.material, masks)) == 4
    cleared = delete_edible(cells, chem, masks)
    air = _id(chem, "air")
    start_temp = float(chem.start_temp[air])
    for coord in ((1, 1, 1), (2, 1, 1), (3, 1, 1), (3, 2, 1)):
        assert int(cleared.material[coord]) == air
        assert float(cleared.temp[coord]) == start_temp
        assert int(cleared.burn[coord]) == 0
        assert int(cleared.age[coord]) == 0
    for coord, name in (((1, 2, 1), "soil"), ((2, 2, 1), "water")):
        assert int(cleared.material[coord]) == _id(chem, name)
    assert float(cleared.temp[1, 2, 1]) == 55.0
    assert int(cleared.age[1, 2, 1]) == 2
    assert int(edible_count(cleared.material, masks)) == 0


def test_delete_edible_reloads_pressure_and_clears_affected_faces(chem):
    cells = _cells_with(chem, {(2, 3, 2): "fruit", (2, 2, 2): "water"})
    masks = build_health_masks(chem)
    loaded = enable_flow(cells, chem)
    moving = loaded.replace(velocity_m_s=torch.ones_like(loaded.velocity_m_s))
    cleared = delete_edible(moving, chem, masks)
    expected = enable_flow(delete_edible(cells, chem, masks), chem)
    assert torch.equal(cleared.pressure_pa, expected.pressure_pa)
    assert cleared.velocity_m_s[1, 2, 2, 2] == 0
    assert cleared.velocity_m_s[1, 1, 2, 2] == 1


def test_cycle_detectors_water_fire_plant(chem: Chemistry) -> None:
    seen = torch.tensor(False)
    # Liquid to its gas product in the same cell is one direct evaporation.
    counts, seen = _detect(
        _cells_with(chem, {(1, 1, 1): "water"}), _cells_with(chem, {(1, 1, 1): "steam"}), chem, CycleCounts(), seen
    )
    expected = dict.fromkeys(_FIELDS, 0)
    expected["evap"] = 1
    assert _counts_dict(counts) == expected
    # A gas cell at (2, 2, 2) becoming liquid at (2, 3, 2) still counts,
    # through the net group change rather than a same-cell change.
    counts, seen = _detect(
        _cells_with(chem, {(2, 2, 2): "steam"}), _cells_with(chem, {(2, 3, 2): "water"}), chem, counts, seen
    )
    expected["condense"] = 1
    assert _counts_dict(counts) == expected
    done = cycles_complete(counts)
    assert bool(done["water"]) and not bool(done["fire"]) and not bool(done["plant"])

    # Fire: ignition first, growth before any burnout does not count,
    # growth counts only once a burnout has been seen.
    counts, seen = _detect(
        _cells_with(chem, {(1, 2, 1): ("wood", 0, 0)}),
        _cells_with(chem, {(1, 2, 1): ("wood", 3, 0)}),
        chem,
        CycleCounts(),
        torch.tensor(False),
    )
    assert _counts_dict(counts)["ignitions"] == 1 and _counts_dict(counts)["post_fire_growth"] == 0
    counts, seen = _detect(
        _cells_with(chem, {(3, 2, 3): "rock"}), _cells_with(chem, {(3, 2, 3): "plant"}), chem, counts, seen
    )
    assert _counts_dict(counts)["post_fire_growth"] == 0 and _counts_dict(counts)["burnouts"] == 0
    counts, seen = _detect(
        _cells_with(chem, {(1, 2, 1): ("wood", 3, 0)}), _cells_with(chem, {(1, 2, 1): "ash"}), chem, counts, seen
    )
    assert _counts_dict(counts)["burnouts"] == 1 and _counts_dict(counts)["post_fire_growth"] == 0
    assert bool(seen)
    counts, seen = _detect(
        _cells_with(chem, {(3, 3, 3): "rock"}), _cells_with(chem, {(3, 3, 3): "plant"}), chem, counts, seen
    )
    fire = _counts_dict(counts)
    assert fire["ignitions"] == 1 and fire["burnouts"] == 1 and fire["post_fire_growth"] == 1
    assert bool(cycles_complete(counts)["fire"])

    # The old seed sprouts as a fruit leaves a new seed, so the net seed count hides both events.
    prev = _cells_with(chem, {(1, 1, 1): "seed", (3, 1, 1): "fruit"})
    nxt = _cells_with(chem, {(1, 1, 1): "plant", (3, 1, 1): "seed"})
    counts, seen = _detect(prev, nxt, chem, CycleCounts(), torch.tensor(False))
    expected = dict.fromkeys(_FIELDS, 0)
    expected.update(sprouts=1, seed_emits=1, maturations=1)
    assert _counts_dict(counts) == expected
    assert bool(cycles_complete(counts)["plant"])


def test_cycle_detector_still_counts_legacy_seed_drops():
    chem = compile_catalog(fruit_decays_to_seed=False)
    prev = _cells_with(chem, {(1, 1, 1): "seed", (3, 1, 1): "fruit"})
    nxt = _cells_with(chem, {(1, 1, 1): "plant", (2, 1, 1): "seed", (3, 1, 1): "rot"})
    counts, _ = _detect(prev, nxt, chem, CycleCounts(), torch.tensor(False))
    assert counts.sprouts == counts.seed_emits == counts.maturations == 1
    assert bool(cycles_complete(counts)["plant"])


def test_measure_health_and_recovery_shapes(chem: Chemistry) -> None:
    """Measure each world separately and together. The same key must give identical reports."""
    scenes = (
        _cells_with(chem, {(2, 2, 2): "seed", (1, 2, 2): "water"}, size=4),
        _cells_with(chem, {(2, 2, 2): "plant", (2, 1, 1): "fruit", (1, 2, 1): "sand"}, size=4),
    )
    batched = tree_stack(scenes)
    keys = rng.split(rng.key(3), len(scenes))
    health = measure_health(batched, chem, keys, 2, 1, rates=None)
    assert health.activity_per_window.shape == (2, 2)
    assert health.edible_per_window.shape == (2, 2)
    assert health.final_counts.shape == (2, len(chem.names))
    assert health.material_history.shape == (2, 3, len(chem.names))
    assert torch.equal(health.material_history[:, 0], material_counts(batched.material, len(chem.names)))
    assert torch.equal(health.material_history[:, -1], health.final_counts)
    assert torch.equal(health.final_counts, material_counts(health.final_cells.material, len(chem.names)))
    assert torch.equal(health.material_history[:, 1:, chem.edible].sum(-1), health.edible_per_window)
    assert health.final_cells.material.shape == (2, 4, 4, 4)
    assert isinstance(health.cycles.evap, torch.Tensor)
    assert health.cycles.evap.shape == (2,)
    activity = health.activity_per_window
    assert torch.isfinite(activity).all() and (activity >= 0.0).all() and (activity <= 1.0).all()
    recovery = measure_recovery(batched, chem, keys, 2, 1, rates=None)
    assert recovery.edible_start.tolist() == [1, 2]
    assert recovery.edible_after_delete.tolist() == [0, 0]
    assert recovery.edible_per_window.shape == (2, 2)
    assert torch.isfinite(recovery.recovery_ratio).all()
    assert torch.equal(recovery.edible_final, recovery.edible_per_window[:, -1])
    for report, measure in ((health, measure_health), (recovery, measure_recovery)):
        separate = tree_stack(
            [measure(scene, chem, key, 2, 1, rates=None) for scene, key in zip(scenes, keys, strict=True)]
        )
        for actual, expected in zip(tree_leaves(report), tree_leaves(separate), strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_motion_safe_ignitions_and_burnouts(chem: Chemistry) -> None:
    """A burning gas that moves then burns out counts; a moved combustible that ignites counts.

    The same-cell checks read zero in both transitions, because the
    burning cell is not in the source cell after the move. The
    net-count fallback sees the group change instead.
    """
    counts, _seen = _detect(
        _cells_with(chem, {(2, 2, 2): ("fire", 1, 0)}),
        _cells_with(chem, {(2, 3, 2): "smoke"}),
        chem,
        CycleCounts(),
        torch.tensor(False),
    )
    assert _counts_dict(counts)["burnouts"] == 1
    counts, _seen = _detect(
        _cells_with(chem, {(2, 2, 2): ("wood", 0, 0)}),
        _cells_with(chem, {(2, 3, 2): ("wood", 3, 0)}),
        chem,
        CycleCounts(),
        torch.tensor(False),
    )
    assert _counts_dict(counts)["ignitions"] == 1


def test_burnout_only_unlocks_growth_in_the_same_world(chem: Chemistry) -> None:
    burning = _cells_with(chem, {(2, 2, 2): ("fire", 1, 0)})
    bare = _cells_with(chem, {})
    smoke = _cells_with(chem, {(2, 3, 2): "smoke"})
    plant = _cells_with(chem, {(3, 2, 2): "plant"})
    prev, nxt = tree_stack([burning, bare]), tree_stack([smoke, plant])
    counts, seen = _detect(prev, nxt, chem, CycleCounts(), torch.zeros(2, dtype=torch.bool))
    assert seen.tolist() == [True, False]
    assert counts.burnouts.tolist() == [1, 0]
    assert counts.post_fire_growth.tolist() == [0, 0]
    counts, _ = _detect(nxt, tree_stack([plant, plant]), chem, counts, seen)
    assert counts.post_fire_growth.tolist() == [1, 0]


def test_window_boundaries_preserve_schedule_and_cycle_totals(chem: Chemistry) -> None:
    cells = _cells_with(chem, {(1, 2, 3): ("fire", 3, 0), (2, 2, 3): "wood", (4, 4, 4): "fruit"})
    key = rng.key(47)
    windows = measure_health(cells, chem, key, 3, 5)
    whole = measure_health(cells, chem, key, 1, 15)
    for left, right in zip(tree_leaves(windows.final_cells), tree_leaves(whole.final_cells), strict=True):
        assert torch.equal(left, right)
    assert _counts_dict(windows.cycles) == _counts_dict(whole.cycles)
    assert windows.edible_per_window[-1] == whole.edible_per_window[-1]
