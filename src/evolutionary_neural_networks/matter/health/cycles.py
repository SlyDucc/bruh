"""Cycle event counts and the per-tick cycle detector (ADR 0012, section 11)."""

from __future__ import annotations

import flax.struct
import jax
import jax.numpy as jnp
from matter_physics.cells import Cells
from matter_physics.chemistry import Chemistry

from .metrics import HealthMasks


@flax.struct.dataclass
class CycleCounts:
    """Accumulated cycle event counts over a running total.

    Every field is an `int32` scalar. Use `add` to fold the events of
    one tick into a running total.
    """

    evap: jax.Array | int = 0
    condense: jax.Array | int = 0
    ignitions: jax.Array | int = 0
    burnouts: jax.Array | int = 0
    post_fire_growth: jax.Array | int = 0
    sprouts: jax.Array | int = 0
    seed_emits: jax.Array | int = 0
    maturations: jax.Array | int = 0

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
