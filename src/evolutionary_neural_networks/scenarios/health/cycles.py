"""Cycle event counts and the per-tick cycle detector (ADR 0012, section 11)."""

from __future__ import annotations

import torch
from torch import Tensor

from evolutionary_neural_networks.sim_adapter.cells import Cells
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry
from evolutionary_neural_networks.tensors import TensorRecord, tensor_record, tree_map

from .metrics import HealthMasks


@tensor_record
class CycleCounts(TensorRecord):
    """Accumulated cycle event counts over a running total.

    Each field holds an `int32` count per world. Use `add` to fold the events of
    one tick into a running total. The seed count includes seeds left by aging fruit.
    """

    evap: Tensor | int = 0
    condense: Tensor | int = 0
    ignitions: Tensor | int = 0
    burnouts: Tensor | int = 0
    post_fire_growth: Tensor | int = 0
    sprouts: Tensor | int = 0
    seed_emits: Tensor | int = 0
    maturations: Tensor | int = 0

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


def _zero_counts(material: Tensor) -> CycleCounts:
    """Return a fresh zero total for each world."""
    return tree_map(lambda _: material.new_zeros(material.shape[:-3], dtype=torch.int32), CycleCounts())


def _interior(arr: Tensor) -> Tensor:
    """Return all but the outer shell of each grid."""
    return arr[..., 1:-1, 1:-1, 1:-1]


def _sum(mask: Tensor) -> Tensor:
    """Count matches per world."""
    return mask.sum(dim=(-3, -2, -1), dtype=torch.int32)


def detect_tick_cycles(
    prev_cells: Cells,
    next_cells: Cells,
    chem: Chemistry,
    masks: HealthMasks,
    counts: CycleCounts,
    burnout_seen: Tensor,
) -> tuple[CycleCounts, Tensor]:
    """Fold one tick transition into a running total of cycle events.

    Count new edible growth from the first burnout onward, including the tick when it happens.
    """
    prev = _interior(prev_cells.material).long()
    nxt = _interior(next_cells.material).long()
    prev_burn = _interior(prev_cells.burn)
    next_burn = _interior(next_cells.burn)
    deltas, seen = _count_transition(prev, nxt, prev_burn, next_burn, masks, chem, burnout_seen)
    return counts.add(deltas), seen


def _count_transition(prev, nxt, prev_burn, next_burn, masks, chem, burnout_seen):
    """Return `(deltas, burnout_seen_out)` for one interior material transition."""
    was_vapor, vapor = masks.condense_vapor[prev], masks.condense_vapor[nxt]
    was_liquid, liquid = masks.evap_liquid[prev], masks.evap_liquid[nxt]
    vapor_change = _sum(vapor) - _sum(was_vapor)
    liquid_change = _sum(liquid) - _sum(was_liquid)
    evap = torch.maximum(_sum(was_liquid & vapor), vapor_change)
    condense = torch.maximum(_sum(was_vapor & liquid), torch.minimum(-vapor_change, liquid_change))

    was_burning, burning = prev_burn > 0, next_burn > 0
    combustible = masks.combustible[prev]
    direct_ign = _sum(combustible & ~was_burning & burning)
    net_ign = _sum(masks.combustible[nxt] & burning) - _sum(combustible & was_burning)
    product = masks.burn_product[nxt]
    direct_burnouts = _sum(was_burning & ~burning & product)
    net_burnouts = torch.minimum(_sum(was_burning) - _sum(burning), _sum(product) - _sum(masks.burn_product[prev]))
    burnouts = torch.maximum(direct_burnouts, net_burnouts)
    seen = burnout_seen | (burnouts > 0)

    sprouter, grower = masks.sprouter[nxt], masks.grower[nxt]
    was_sprouter = masks.sprouter[prev]
    # A seed that sprouts in the same life pass never appears in the snapshots (test_fruit_decay.py).
    ages_into_seed = masks.aging_edible & masks.sprouter[chem.age_into.clamp_min(0)]
    instant_sprout = ages_into_seed[prev] & grower
    matured = (masks.aging_edible[prev] & (nxt == chem.age_into[prev])) | instant_sprout
    new_seeds = ((masks.empty[prev] | matured) & sprouter) | instant_sprout
    sprouts = (was_sprouter & grower) | instant_sprout
    deltas = CycleCounts(
        evap=evap,
        condense=condense,
        ignitions=torch.maximum(direct_ign, net_ign),
        burnouts=burnouts,
        post_fire_growth=torch.where(seen, _sum(~masks.edible[prev] & masks.edible[nxt]), 0),
        sprouts=torch.maximum(_sum(sprouts), _sum(grower) - _sum(masks.grower[prev])),
        seed_emits=torch.maximum(_sum(new_seeds), _sum(sprouter) - _sum(was_sprouter)),
        maturations=_sum(matured),
    )
    return deltas, seen


def cycles_complete(counts: CycleCounts) -> dict[str, Tensor]:
    """Return whether each counted cycle produced every stage at least once.

    Keys are the three cycle names. Values are booleans per world.
    """
    return {
        "water": torch.as_tensor((counts.evap > 0) & (counts.condense > 0)),
        "fire": torch.as_tensor((counts.ignitions > 0) & (counts.burnouts > 0) & (counts.post_fire_growth > 0)),
        "plant": torch.as_tensor((counts.sprouts > 0) & (counts.seed_emits > 0) & (counts.maturations > 0)),
    }
