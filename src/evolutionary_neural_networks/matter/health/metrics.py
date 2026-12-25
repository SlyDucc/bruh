"""Health masks from catalog fields and single-state health metrics (ADR 0012, section 11)."""

import flax.struct
import jax
import jax.numpy as jnp
from matter_physics.cells import Cells
from matter_physics.chemistry import Chemistry
from matter_physics.physics.move import move_pass
from matter_physics.schema.base import GAS, LIQUID, SELF
from matter_physics.step import run_ticks

from ..flow import refresh_flow


@flax.struct.dataclass
class HealthMasks:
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
    edible = chem.edible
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
    return refresh_flow(cleared.clear_changed_sites(cells.material), chem, is_edible)
