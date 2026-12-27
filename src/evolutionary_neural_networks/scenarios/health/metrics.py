"""Health masks from catalog fields and single-state health metrics (ADR 0012, section 11)."""

import torch
from torch import Tensor

from evolutionary_neural_networks.sim_adapter.cells import Cells
from evolutionary_neural_networks.sim_adapter.chemistry import GAS, LIQUID, SELF, Chemistry
from evolutionary_neural_networks.sim_adapter.flow import refresh_flow
from evolutionary_neural_networks.sim_adapter.step import run_ticks
from evolutionary_neural_networks.tensors import TensorRecord, tensor_record


@tensor_record
class HealthMasks(TensorRecord):
    """Per-material boolean masks derived from catalog fields.

    Each field has shape `(N,)` with `N = len(chem.names)`. `empty`
    and `edible` copy the catalog flags. Toxicity affects health
    when a body eats. `evap_liquid` marks a liquid whose heated
    product is a gas that cools back to that same liquid, and
    `condense_vapor` marks that gas product. `combustible` marks
    materials that can burn, and `burn_product` marks any material a
    burning material turns into. `sprouter` and `grower` split edible
    emitters by the self direction flag, and `aging_edible` marks
    edible materials that mature into another material.
    """

    empty: Tensor
    edible: Tensor
    evap_liquid: Tensor
    condense_vapor: Tensor
    combustible: Tensor
    burn_product: Tensor
    sprouter: Tensor
    grower: Tensor
    aging_edible: Tensor


def build_health_masks(chem: Chemistry) -> HealthMasks:
    """Build every health mask from the fields of one compiled catalog."""
    ids = torch.arange(len(chem.names), device=chem.state.device)
    edible = chem.edible
    safe_high = chem.high_into.clamp_min(0).long()
    evap_liquid = (
        (chem.state == LIQUID)
        & (chem.high_into >= 0)
        & (chem.state[safe_high] == GAS)
        & (chem.low_into[safe_high] == ids)
    )
    condense_vapor = (chem.state == GAS) & (chem.low_into >= 0) & evap_liquid[chem.low_into.clamp_min(0).long()]
    combustible = (chem.flammability > 0.0) & (chem.burn_ticks > 0)
    burn_product = torch.any((chem.burn_ticks[:, None] > 0) & (chem.burn_into[:, None] == ids[None, :]), dim=0)
    safe_emit = chem.emit_product.clamp_min(0).long()
    emit_edible = edible[safe_emit] & (chem.emit_product >= 0)
    sprouter = edible & torch.any((chem.emit_dir == SELF) & emit_edible, dim=1)
    grower = edible & torch.any((chem.emit_dir != SELF) & emit_edible, dim=1)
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


def material_counts(material: Tensor, n_materials: int) -> Tensor:
    """Count each material per world, reducing only the final three grid dimensions."""
    ids = material.flatten(start_dim=-3).long()
    counts = material.new_zeros((*ids.shape[:-1], n_materials), dtype=torch.int32)
    return counts.scatter_add_(-1, ids, torch.ones_like(ids, dtype=counts.dtype))


def check_move_conservation(cells: Cells, chem: Chemistry, key: Tensor, n_ticks: int) -> tuple[Tensor, Tensor, Tensor]:
    """Run only the move rules and report whether material counts survive.

    Returns `(conserved, counts_before, counts_after)`, where
    `conserved` is true when the two count vectors are equal.
    """
    counts_before = material_counts(cells.material, len(chem.names))
    after = run_ticks(cells, chem, key, 0, n_ticks, passes=("move",), rates=None)
    counts_after = material_counts(after.material, len(chem.names))
    return torch.all(counts_before == counts_after, dim=-1), counts_before, counts_after


def activity_fraction(prev_material: Tensor, next_material: Tensor) -> Tensor:
    """Return the fraction of interior cells whose material id changed."""
    changed = prev_material[..., 1:-1, 1:-1, 1:-1] != next_material[..., 1:-1, 1:-1, 1:-1]
    return changed.float().mean(dim=(-3, -2, -1))


def edible_count(material: Tensor, masks: HealthMasks) -> Tensor:
    """Return the number of interior cells holding an edible material per world."""
    edible = masks.edible[material[..., 1:-1, 1:-1, 1:-1].long()]
    return edible.sum(dim=(-3, -2, -1), dtype=torch.int32)


def delete_edible[T: Cells](cells: T, chem: Chemistry, masks: HealthMasks) -> T:
    """Replace every edible cell with the first empty material.

    Deleted cells reset to the empty material start temperature and
    zero burn and age. Rebuild pressure below the edits.
    """
    empty_id = chem.empty.int().argmax()
    is_edible = masks.edible[cells.material.long()]
    cleared = cells.replace(
        material=torch.where(is_edible, empty_id.to(cells.material.dtype), cells.material),
        temp=torch.where(is_edible, chem.start_temp[empty_id].to(cells.temp.dtype), cells.temp),
        burn=cells.burn.masked_fill(is_edible, 0),
        age=cells.age.masked_fill(is_edible, 0),
    )
    return refresh_flow(cleared.clear_changed_sites(cells.material), chem, is_edible)
