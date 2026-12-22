"""Tests for the health metrics and cycle detectors (ADR 0012, slice 6b).

Tests 1, 3, and 4 run eagerly on tiny 6 by 6 by 6 grids and stay fast.
Test 2 carries the `slow` marker because the first move pass on a
6 by 6 by 6 grid takes about 4 seconds to compile on this CPU host.
Test 5 jits each vmapped `measure_health` and `measure_recovery`
body once over two shared scenes. Slow tests run only with
`--runslow`. Tests may name materials to look ids up. The module under
test names none: every mask comes from catalog fields alone.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.fluids.flow import enable_flow
from evolutionary_neural_networks.matter.health import (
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

_FIELDS = ("evap", "condense", "ignitions", "burnouts", "post_fire_growth", "sprouts", "seed_emits", "maturations")


def _id(chem: Chemistry, name: str) -> int:
    """Return the catalog id of one named material."""
    return chem.names.index(name)


def _has(chem: Chemistry, mask: jax.Array, name: str) -> bool:
    """Return whether one mask holds for one named material."""
    return bool(np.asarray(mask)[_id(chem, name)])


_BASE_CELLS: dict = {}


def _base_cells(chem: Chemistry, size: int) -> Cells:
    """Return the cached bare world of one cube size.

    `initial_cells` runs eager jnp ops per call; the detectors build
    many worlds per run. Callers copy the
    fields into numpy before placing, so the cached leaves stay clean.
    """
    key = (id(chem), size)
    cells = _BASE_CELLS.get(key)
    if cells is None:
        cells = initial_cells(Config(size, size, size), chem)
        _BASE_CELLS[key] = cells
    return cells


def _cells_with(chem: Chemistry, placements: dict, size: int = 6) -> Cells:
    """Return a `size` cubed world with named materials placed in the interior.

    Each placement value is a material name, or a `(name, burn, age)`
    tuple. Coordinates are `(x, y, z)` with every index from 1 to 4,
    so every placed cell lies in the interior the detectors read.
    """
    cells = _base_cells(chem, size)
    material = np.array(cells.material)
    burn = np.array(cells.burn)
    age = np.array(cells.age)
    for coord, value in placements.items():
        name, burn_ticks, age_ticks = (value, 0, 0) if isinstance(value, str) else value
        material[coord] = _id(chem, name)
        burn[coord] = burn_ticks
        age[coord] = age_ticks
    return cells.replace(
        material=jnp.asarray(material, dtype=jnp.uint8),
        burn=jnp.asarray(burn, dtype=jnp.uint8),
        age=jnp.asarray(age, dtype=jnp.uint8),
    )


def _zero_counts() -> CycleCounts:
    """Return a fresh zero cycle total with array fields."""
    return CycleCounts(*[jnp.zeros((), jnp.int32)] * len(_FIELDS))


def _counts_dict(counts: CycleCounts) -> dict:
    """Return every cycle count field as a plain Python int."""
    return {field: int(np.asarray(getattr(counts, field))) for field in _FIELDS}


_MASKS: dict = {}


def _masks(chem: Chemistry):
    """Return the health masks for `chem`, built once."""
    masks = _MASKS.get(id(chem))
    if masks is None:
        masks = build_health_masks(chem)
        _MASKS[id(chem)] = masks
    return masks


def _detect(prev: Cells, nxt: Cells, chem: Chemistry, counts: CycleCounts, seen: jax.Array):
    """Run one detector step with masks built from the catalog."""
    return detect_tick_cycles(prev, nxt, chem, _masks(chem), counts, seen)


def test_health_masks_match_shipped_catalog(chem: Chemistry) -> None:
    """Masks derived from catalog fields pick out the expected materials."""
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


@pytest.mark.slow
def test_move_conservation_on_tiny_grid(chem: Chemistry) -> None:
    """Twenty move-only ticks conserve every material count exactly.

    Slow for its own jitted 6-cube compile. Fast sibling:
    test_cells_move.py::test_conservation_over_eight_ticks (default).
    """
    cells = _cells_with(chem, {(2, 4, 2): "sand", (3, 2, 3): "water", (2, 3, 3): "water", (4, 4, 4): "sand"})
    run_check = jax.jit(lambda c: check_move_conservation(c, chem, jax.random.PRNGKey(0), 20))
    conserved, before, after = run_check(cells)
    assert bool(np.asarray(conserved))
    np.testing.assert_array_equal(np.asarray(before), np.asarray(material_counts(cells.material, len(chem.names))))
    np.testing.assert_array_equal(np.asarray(after), np.asarray(before))
    assert int(np.asarray(after).sum()) == 6 * 6 * 6


def test_delete_edible_clears_all_edible_and_preserves_rest(chem: Chemistry) -> None:
    """Deleting edible cells resets them and leaves all other cells alone."""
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
    temp = np.array(cells.temp)
    for coord in ((1, 1, 1), (2, 1, 1), (3, 1, 1), (3, 2, 1)):
        temp[coord] = 99.0
    temp[1, 2, 1] = 55.0
    cells = cells.replace(temp=jnp.asarray(temp, dtype=cells.temp.dtype))
    masks = build_health_masks(chem)
    assert int(edible_count(cells.material, masks)) == 4
    cleared = delete_edible(cells, chem, masks)
    air = _id(chem, "air")
    start_temp = float(np.asarray(chem.start_temp)[air])
    for coord in ((1, 1, 1), (2, 1, 1), (3, 1, 1), (3, 2, 1)):
        assert int(np.asarray(cleared.material)[coord]) == air
        assert float(np.asarray(cleared.temp.astype(jnp.float32))[coord]) == start_temp
        assert int(np.asarray(cleared.burn)[coord]) == 0
        assert int(np.asarray(cleared.age)[coord]) == 0
    for coord, name in (((1, 2, 1), "soil"), ((2, 2, 1), "water")):
        assert int(np.asarray(cleared.material)[coord]) == _id(chem, name)
    assert float(np.asarray(cleared.temp.astype(jnp.float32))[1, 2, 1]) == 55.0
    assert int(np.asarray(cleared.age)[1, 2, 1]) == 2
    assert int(np.asarray(edible_count(cleared.material, masks))) == 0


def test_delete_edible_reloads_pressure_and_clears_affected_faces(chem):
    cells = _cells_with(chem, {(2, 3, 2): "fruit", (2, 2, 2): "water"})
    masks = build_health_masks(chem)
    loaded = enable_flow(cells, chem)
    moving = loaded.replace(velocity_m_s=jnp.ones_like(loaded.velocity_m_s))
    cleared = delete_edible(moving, chem, masks)
    expected = enable_flow(delete_edible(cells, chem, masks), chem)
    np.testing.assert_array_equal(cleared.pressure_pa, expected.pressure_pa)
    assert cleared.velocity_m_s[1, 2, 2, 2] == 0
    assert cleared.velocity_m_s[1, 1, 2, 2] == 1


def test_cycle_detectors_water_fire_plant(chem: Chemistry) -> None:
    """Synthetic one-tick transitions trigger each cycle stage exactly."""
    seen = jnp.asarray(False)
    # Liquid to its gas product in the same cell is one direct evaporation.
    counts, seen = _detect(
        _cells_with(chem, {(1, 1, 1): "water"}), _cells_with(chem, {(1, 1, 1): "steam"}), chem, _zero_counts(), seen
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
    assert (
        bool(np.asarray(done["water"])) and not bool(np.asarray(done["fire"])) and not bool(np.asarray(done["plant"]))
    )

    # Fire: ignition first, growth before any burnout does not count,
    # growth counts only once a burnout has been seen.
    counts, seen = _detect(
        _cells_with(chem, {(1, 2, 1): ("wood", 0, 0)}),
        _cells_with(chem, {(1, 2, 1): ("wood", 3, 0)}),
        chem,
        _zero_counts(),
        jnp.asarray(False),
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
    assert bool(np.asarray(seen))
    counts, seen = _detect(
        _cells_with(chem, {(3, 3, 3): "rock"}), _cells_with(chem, {(3, 3, 3): "plant"}), chem, counts, seen
    )
    fire = _counts_dict(counts)
    assert fire["ignitions"] == 1 and fire["burnouts"] == 1 and fire["post_fire_growth"] == 1
    assert bool(np.asarray(cycles_complete(counts)["fire"]))

    # One transition carrying a sprout, an emit into an empty cell, and a
    # maturation each counts once. The emit into the empty cell would be
    # growth, but no burnout was seen, so it adds nothing to that total.
    prev = _cells_with(chem, {(1, 1, 1): "seed", (3, 1, 1): "fruit"})
    nxt = _cells_with(chem, {(1, 1, 1): "plant", (2, 1, 1): "seed", (3, 1, 1): "rot"})
    counts, seen = _detect(prev, nxt, chem, _zero_counts(), jnp.asarray(False))
    expected = dict.fromkeys(_FIELDS, 0)
    expected.update(sprouts=1, seed_emits=1, maturations=1)
    assert _counts_dict(counts) == expected
    assert bool(np.asarray(cycles_complete(counts)["plant"]))


def test_measure_health_and_recovery_shapes(chem: Chemistry) -> None:
    """Vmapped health and recovery rollouts keep shapes and edible counts.

    The experiments run `jit(vmap(measure_health/recovery))`, so
    this test jits each vmap body once over the two shared scenes:
    the batched shapes stay asserted verbatim
    (per-window (2, 2), counts (2, len(names)), edible_start
    [1, 2]), but no eager `disable_jit` op storm runs (21.3 s
    and 584 compiles). The scan bodies unroll
    one tick, so tick counts do not multiply compiles.

    The cost is rollout execution, not compiles (15.5 s / 7
    compiles, 5.4 s warm). Window ticks drop
    4 to 1, which keeps every asserted shape and the edible counts
    while cutting ticks per scene from eight to two. Scenes stay
    6 cubed: cell grid sizes must be even (cells.py), and every
    placement (sand (1, 3, 1) included) is interior on 6 cubed.

    Scenes shrink to 4 cubed (4.4 s warm), the smallest even cube
    `Config` allows. The interior of a 4 cube is indices 1 to 2
    per axis, so placements remap
    inside it: water (3, 2, 2) to (1, 2, 2) (x = 3 is shell),
    fruit (3, 3, 3) to (2, 1, 1), sand (1, 3, 1) to (1, 2, 1)
    (y = 3 is shell). Every coordinate stays interior and
    distinct per scene, so the edible counts stay [1, 2] by the
    same interior read (`edible_count` slices `1:-1`); no assert
    here pins a post-rollout edible value, only shapes, finiteness,
    and the recovery identities.
    """
    scenes = (
        _cells_with(chem, {(2, 2, 2): "seed", (1, 2, 2): "water"}, size=4),
        _cells_with(chem, {(2, 2, 2): "plant", (2, 1, 1): "fruit", (1, 2, 1): "sand"}, size=4),
    )
    fields = ("material", "temp", "charge", "burn", "age", "light", "odor", "sound")
    batched = Cells(*[jnp.stack([getattr(scene, field) for scene in scenes]) for field in fields])
    keys = jnp.stack([jax.random.fold_in(jax.random.PRNGKey(3), index) for index in range(2)])
    health_fn = jax.jit(jax.vmap(lambda c, k: measure_health(c, chem, k, 2, 1, rates=None), in_axes=(0, 0)))
    health = health_fn(batched, keys)
    assert np.asarray(health.activity_per_window).shape == (2, 2)
    assert np.asarray(health.edible_per_window).shape == (2, 2)
    assert np.asarray(health.final_counts).shape == (2, len(chem.names))
    assert np.asarray(health.final_cells.material).shape == (2, 4, 4, 4)
    assert np.asarray(health.cycles.evap).shape == (2,)
    activity = np.asarray(health.activity_per_window)
    assert bool(np.all(np.isfinite(activity))) and bool(np.all(activity >= 0.0)) and bool(np.all(activity <= 1.0))
    recovery_fn = jax.jit(jax.vmap(lambda c, k: measure_recovery(c, chem, k, 2, 1, rates=None), in_axes=(0, 0)))
    recovery = recovery_fn(batched, keys)
    np.testing.assert_array_equal(np.asarray(recovery.edible_start), np.asarray([1, 2], dtype=np.int32))
    np.testing.assert_array_equal(np.asarray(recovery.edible_after_delete), np.asarray([0, 0], dtype=np.int32))
    assert np.asarray(recovery.edible_per_window).shape == (2, 2)
    assert bool(np.all(np.isfinite(np.asarray(recovery.recovery_ratio))))
    np.testing.assert_array_equal(np.asarray(recovery.edible_final), np.asarray(recovery.edible_per_window)[:, -1])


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
        _zero_counts(),
        jnp.asarray(False),
    )
    assert _counts_dict(counts)["burnouts"] == 1
    counts, _seen = _detect(
        _cells_with(chem, {(2, 2, 2): ("wood", 0, 0)}),
        _cells_with(chem, {(2, 3, 2): ("wood", 3, 0)}),
        chem,
        _zero_counts(),
        jnp.asarray(False),
    )
    assert _counts_dict(counts)["ignitions"] == 1
