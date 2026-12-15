"""Pure health metrics and cycle detectors for the material world (ADR 0012, section 11).

This module is layer 7. It imports only layers 1 to 4. Every mask is
derived from `Chemistry` fields alone, so the same code works for any
catalog. All functions are pure and work under `jax.jit` and `jax.vmap`:
loops over ticks and windows use `jax.lax.scan` with `unroll=1`, and no
Python branch reads a traced value. `Chemistry` is an ordinary pytree
argument, never a static one, so a caller can sweep compiled catalogs
under one compiled function.

Cycle detection reads one tick transition at a time. A transition can
move matter to a neighboring cell in the same tick, so each count takes
the larger of a direct same-cell change and the net change of the
relevant material group over the interior. That keeps a cycle step
visible even when the product cell is not the source cell.
"""

from __future__ import annotations

import flax.struct
import jax
import jax.numpy as jnp

from .cells import Cells
from .chemistry import Chemistry
from .flow import refresh_flow
from .passes.move import move_pass
from .schema.base import GAS, LIQUID, SELF
from .step import DEFAULT_PASS_RATES, run_tick, run_ticks

__all__ = [
    "CycleCounts",
    "HealthMasks",
    "HealthReport",
    "RecoveryReport",
    "activity_fraction",
    "build_health_masks",
    "check_move_conservation",
    "cycles_complete",
    "delete_edible",
    "detect_tick_cycles",
    "edible_count",
    "material_counts",
    "measure_health",
    "measure_recovery",
]


@flax.struct.dataclass
class HealthMasks:
    """Per-material boolean masks derived from catalog fields.

    Each field has shape `(N,)` with `N = len(chem.names)`. `empty`
    copies the catalog flag. `edible` marks materials with positive
    energy and no toxicity. `evap_liquid` marks a liquid whose heated
    product is a gas that cools back to that same liquid, and
    `condense_vapor` marks that gas product. `combustible` marks
    materials that can burn, and `burn_product` marks any material a
    burning material turns into. `sprouter` and `grower` split edible
    emitters by the self direction flag, and `aging_edible` marks
    edible materials that mature into another material.
    """

    empty: jax.Array
    edible: jax.Array
    evap_liquid: jax.Array
    condense_vapor: jax.Array
    combustible: jax.Array
    burn_product: jax.Array
    sprouter: jax.Array
    grower: jax.Array
    aging_edible: jax.Array


def build_health_masks(chem: Chemistry) -> HealthMasks:
    """Build every health mask from the fields of one compiled catalog."""
    ids = jnp.arange(len(chem.names), dtype=jnp.int32)
    edible = (chem.energy > 0.0) & (chem.toxicity <= 0.0)
    safe_high = jnp.maximum(chem.high_into, 0)
    evap_liquid = (
        (chem.state == LIQUID)
        & (chem.high_into >= 0)
        & (chem.state[safe_high] == GAS)
        & (chem.low_into[safe_high] == ids)
    )
    condense_vapor = (chem.state == GAS) & (chem.low_into >= 0) & evap_liquid[jnp.maximum(chem.low_into, 0)]
    combustible = (chem.flammability > 0.0) & (chem.burn_ticks > 0)
    burn_product = jnp.any((chem.burn_ticks[:, None] > 0) & (chem.burn_into[:, None] == ids[None, :]), axis=0)
    safe_emit = jnp.maximum(chem.emit_product, 0)
    emit_edible = edible[safe_emit] & (chem.emit_product >= 0)
    sprouter = edible & jnp.any((chem.emit_dir == SELF) & emit_edible, axis=1)
    grower = edible & jnp.any((chem.emit_dir != SELF) & emit_edible, axis=1)
    aging_edible = edible & (chem.max_age > 0) & (chem.age_into >= 0)
    return HealthMasks(
        empty=chem.empty,
        edible=edible,
        evap_liquid=evap_liquid,
        condense_vapor=condense_vapor,
        combustible=combustible,
        burn_product=burn_product,
        sprouter=sprouter,
        grower=grower,
        aging_edible=aging_edible,
    )


def material_counts(material: jax.Array, n_materials: int) -> jax.Array:
    """Return per-material cell counts as an `int32` array of shape `(n_materials,)`."""
    return jnp.bincount(material.reshape(-1), length=n_materials).astype(jnp.int32)


def check_move_conservation(
    cells: Cells, chem: Chemistry, key: jax.Array, n_ticks: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run only the move rules and report whether material counts survive.

    Returns `(conserved, counts_before, counts_after)`, where
    `conserved` is true when the two count vectors are equal.
    """
    counts_before = material_counts(cells.material, len(chem.names))
    after = run_ticks(cells, chem, key, 0, n_ticks, passes=(move_pass,), rates=None)
    counts_after = material_counts(after.material, len(chem.names))
    return jnp.all(counts_before == counts_after), counts_before, counts_after


def activity_fraction(prev_material: jax.Array, next_material: jax.Array) -> jax.Array:
    """Return the fraction of interior cells whose material id changed."""
    return jnp.mean(prev_material[1:-1, 1:-1, 1:-1] != next_material[1:-1, 1:-1, 1:-1]).astype(jnp.float32)


def edible_count(material: jax.Array, masks: HealthMasks) -> jax.Array:
    """Return the number of interior cells holding an edible material."""
    return jnp.sum(masks.edible[material[1:-1, 1:-1, 1:-1]]).astype(jnp.int32)


def delete_edible(cells: Cells, chem: Chemistry, masks: HealthMasks) -> Cells:
    """Replace every edible cell with the first empty material.

    Deleted cells reset to the empty material start temperature and
    zero burn and age. Rebuild pressure below the edits.
    """
    empty_id = jnp.argmax(chem.empty).astype(jnp.uint8)
    is_edible = masks.edible[cells.material]
    cleared = cells.replace(
        material=jnp.where(is_edible, empty_id, cells.material),
        temp=jnp.where(is_edible, chem.start_temp[empty_id].astype(cells.temp.dtype), cells.temp),
        burn=jnp.where(is_edible, jnp.asarray(0, dtype=cells.burn.dtype), cells.burn),
        age=jnp.where(is_edible, jnp.asarray(0, dtype=cells.age.dtype), cells.age),
    )
    return refresh_flow(cleared, chem, is_edible)


@flax.struct.dataclass
class CycleCounts:
    """Accumulated cycle event counts over a running total.

    Every field is an `int32` scalar. Use `add` to fold the events of
    one tick into a running total.
    """

    evap: jax.Array = 0
    condense: jax.Array = 0
    ignitions: jax.Array = 0
    burnouts: jax.Array = 0
    post_fire_growth: jax.Array = 0
    sprouts: jax.Array = 0
    seed_emits: jax.Array = 0
    maturations: jax.Array = 0

    def add(self, other: CycleCounts) -> CycleCounts:
        """Return the fieldwise sum of this total and one tick of events."""
        return CycleCounts(
            evap=self.evap + other.evap,
            condense=self.condense + other.condense,
            ignitions=self.ignitions + other.ignitions,
            burnouts=self.burnouts + other.burnouts,
            post_fire_growth=self.post_fire_growth + other.post_fire_growth,
            sprouts=self.sprouts + other.sprouts,
            seed_emits=self.seed_emits + other.seed_emits,
            maturations=self.maturations + other.maturations,
        )

    def __add__(self, other: CycleCounts) -> CycleCounts:
        """Return the fieldwise sum, as `add` does."""
        return self.add(other)


def _zero_counts() -> CycleCounts:
    """Return a fresh zero total with `int32` arrays for use as scan carry."""
    return CycleCounts(
        evap=jnp.zeros((), jnp.int32),
        condense=jnp.zeros((), jnp.int32),
        ignitions=jnp.zeros((), jnp.int32),
        burnouts=jnp.zeros((), jnp.int32),
        post_fire_growth=jnp.zeros((), jnp.int32),
        sprouts=jnp.zeros((), jnp.int32),
        seed_emits=jnp.zeros((), jnp.int32),
        maturations=jnp.zeros((), jnp.int32),
    )


def _interior(arr: jax.Array) -> jax.Array:
    """Return all but the outer shell of a 3-D grid field."""
    return arr[1:-1, 1:-1, 1:-1]


def _sum(mask: jax.Array) -> jax.Array:
    """Return a boolean grid sum as an `int32` scalar."""
    return jnp.sum(mask).astype(jnp.int32)


def detect_tick_cycles(
    prev_cells: Cells,
    next_cells: Cells,
    chem: Chemistry,
    masks: HealthMasks,
    counts: CycleCounts,
    burnout_seen: jax.Array,
) -> tuple[CycleCounts, jax.Array]:
    """Fold one tick transition into a running total of cycle events.

    Signature note: the brief fixes the event definitions and the
    carried `burnout_seen` flag but no exact signature, so this takes
    `(prev_cells, next_cells, chem, masks, counts, burnout_seen)` and
    returns `(counts_out, burnout_seen_out)`. New edible growth counts
    only when a burnout was already seen or happens on this tick.
    """
    prev = _interior(prev_cells.material)
    nxt = _interior(next_cells.material)
    prev_burn = _interior(prev_cells.burn)
    next_burn = _interior(next_cells.burn)
    deltas, seen = _count_transition(prev, nxt, prev_burn, next_burn, masks, chem, burnout_seen)
    return counts.add(deltas), seen.astype(jnp.bool_)


def _count_transition(prev, nxt, prev_burn, next_burn, masks, chem, burnout_seen):
    """Return `(deltas, burnout_seen_out)` for one interior material transition."""
    vapor_before = _sum(masks.condense_vapor[prev])
    vapor_after = _sum(masks.condense_vapor[nxt])
    liquid_before = _sum(masks.evap_liquid[prev])
    liquid_after = _sum(masks.evap_liquid[nxt])
    direct_evap = _sum(masks.evap_liquid[prev] & masks.condense_vapor[nxt])
    direct_condense = _sum(masks.condense_vapor[prev] & masks.evap_liquid[nxt])
    evap = jnp.maximum(direct_evap, jnp.maximum(vapor_after - vapor_before, 0))
    condense = jnp.maximum(
        direct_condense, jnp.maximum(jnp.minimum(vapor_before - vapor_after, liquid_after - liquid_before), 0)
    )
    direct_ign = _sum(masks.combustible[prev] & (prev_burn == 0) & (next_burn > 0))
    net_ign = jnp.maximum(
        _sum(masks.combustible[nxt] & (next_burn > 0)) - _sum(masks.combustible[prev] & (prev_burn > 0)), 0
    )
    ignitions = jnp.maximum(direct_ign, net_ign)
    direct_burnouts = _sum((prev_burn > 0) & (next_burn == 0) & masks.burn_product[nxt])
    net_burnouts = jnp.maximum(
        jnp.minimum(
            _sum(prev_burn > 0) - _sum(next_burn > 0), _sum(masks.burn_product[nxt]) - _sum(masks.burn_product[prev])
        ),
        0,
    )
    burnouts = jnp.maximum(direct_burnouts, net_burnouts)
    seen = jnp.asarray(burnout_seen, dtype=jnp.bool_) | (burnouts > 0)
    growth = jnp.where(seen, _sum(~masks.edible[prev] & masks.edible[nxt]), jnp.zeros((), jnp.int32))
    deltas = CycleCounts(
        evap=evap.astype(jnp.int32),
        condense=condense.astype(jnp.int32),
        ignitions=ignitions,
        burnouts=burnouts,
        post_fire_growth=growth.astype(jnp.int32),
        sprouts=jnp.maximum(
            _sum(masks.sprouter[prev] & masks.grower[nxt]),
            jnp.maximum(_sum(masks.grower[nxt]) - _sum(masks.grower[prev]), 0),
        ),
        seed_emits=jnp.maximum(
            _sum(masks.empty[prev] & masks.sprouter[nxt]),
            jnp.maximum(_sum(masks.sprouter[nxt]) - _sum(masks.sprouter[prev]), 0),
        ),
        maturations=_sum(masks.aging_edible[prev] & (nxt == chem.age_into[prev])),
    )
    return deltas, seen


def cycles_complete(counts: CycleCounts) -> dict[str, jax.Array]:
    """Return whether each counted cycle produced every stage at least once.

    Keys are the three cycle names. Values are boolean scalars.
    """
    return {
        "water": jnp.asarray((counts.evap > 0) & (counts.condense > 0)),
        "fire": jnp.asarray((counts.ignitions > 0) & (counts.burnouts > 0) & (counts.post_fire_growth > 0)),
        "plant": jnp.asarray((counts.sprouts > 0) & (counts.seed_emits > 0) & (counts.maturations > 0)),
    }


@flax.struct.dataclass
class HealthReport:
    """Windowed health measurements from one rollout.

    `activity_per_window` and `edible_per_window` hold one entry per
    window. `cycles` holds the accumulated event totals, and
    `final_counts` and `final_cells` describe the last tick.
    """

    activity_per_window: jax.Array
    edible_per_window: jax.Array
    cycles: CycleCounts
    final_counts: jax.Array
    final_cells: Cells


def measure_health(
    cells: Cells,
    chem: Chemistry,
    key: jax.Array,
    n_windows: int,
    window_ticks: int = 100,
    rates: tuple[int, ...] | None = DEFAULT_PASS_RATES,
) -> HealthReport:
    """Run a windowed rollout and collect activity, food, and cycle counts.

    Tick phase continues across windows: one tick counter starts at 0
    and increments once per tick, so a window boundary never resets
    it. Each tick folds its transition into the cycle total through
    `detect_tick_cycles`, with the burnout flag carried across ticks
    and windows.
    """
    masks = build_health_masks(chem)

    def tick_body(carry, _offset):
        cur, tick, counts, seen = carry
        nxt = run_tick(cur, chem, key, tick, rates=rates)
        counts, seen = detect_tick_cycles(cur, nxt, chem, masks, counts, seen)
        return (nxt, tick + 1, counts, seen), None

    def window_body(carry, _index):
        start_material = carry[0].material
        (cur, tick, counts, seen), _ = jax.lax.scan(
            tick_body, carry, jnp.arange(window_ticks, dtype=jnp.int32), unroll=1
        )
        out = (activity_fraction(start_material, cur.material), edible_count(cur.material, masks))
        return (cur, tick, counts, seen), out

    init = (cells, jnp.zeros((), jnp.int32), _zero_counts(), jnp.asarray(False))
    (final_cells, _tick, counts, _seen), (activity, edible) = jax.lax.scan(
        window_body, init, jnp.arange(n_windows, dtype=jnp.int32), unroll=1
    )
    return HealthReport(
        activity_per_window=activity,
        edible_per_window=edible,
        cycles=counts,
        final_counts=material_counts(final_cells.material, len(chem.names)),
        final_cells=final_cells,
    )


@flax.struct.dataclass
class RecoveryReport:
    """Edible recovery after deleting every edible cell.

    `edible_start` counts edible interior cells before deletion,
    `edible_after_delete` counts them right after (zero by
    construction), and `edible_final` counts them at the end of the
    rollout. `recovery_ratio` is the final count over the larger of
    the start count and 1.
    """

    edible_start: jax.Array
    edible_after_delete: jax.Array
    edible_final: jax.Array
    recovery_ratio: jax.Array
    edible_per_window: jax.Array


def measure_recovery(
    cells: Cells,
    chem: Chemistry,
    key: jax.Array,
    n_windows: int,
    window_ticks: int = 100,
    rates: tuple[int, ...] | None = DEFAULT_PASS_RATES,
) -> RecoveryReport:
    """Delete all edible cells, roll out, and measure how food returns."""
    masks = build_health_masks(chem)
    edible_start = edible_count(cells.material, masks)
    cleared = delete_edible(cells, chem, masks)
    edible_after_delete = edible_count(cleared.material, masks)
    health = measure_health(cleared, chem, key, n_windows, window_ticks, rates)
    edible_final = edible_count(health.final_cells.material, masks)
    ratio = edible_final.astype(jnp.float32) / jnp.maximum(edible_start.astype(jnp.float32), 1.0)
    return RecoveryReport(
        edible_start=edible_start,
        edible_after_delete=edible_after_delete,
        edible_final=edible_final,
        recovery_ratio=ratio.astype(jnp.float32),
        edible_per_window=health.edible_per_window,
    )
