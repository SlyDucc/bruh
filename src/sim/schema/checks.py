"""Checks across the records of one catalog: material names, references between records, and reaction counts."""

from __future__ import annotations

from collections import Counter

from sim.schema.base import K_REACT, N_MAX, _fail
from sim.schema.records import INTO_FIELDS, Catalog


def check_catalog(catalog: Catalog) -> None:
    """Raise CatalogError when the records of a catalog do not fit together."""
    _check_names(catalog)
    _check_references(catalog)
    _check_reaction_counts(catalog)


def _check_names(catalog: Catalog) -> None:
    seen: dict[str, str] = {}
    for position, material in enumerate(catalog.materials):
        if position >= N_MAX:
            _fail(material.source_file, material.name, "name", f"catalog has more than N_MAX={N_MAX} materials")
        if material.name in seen:
            _fail(
                material.source_file,
                material.name,
                "name",
                f"duplicate material name, first defined in {seen[material.name]}",
            )
        seen[material.name] = material.source_file
    if not catalog.materials:
        _fail("<catalog>", "<none>", "name", "catalog has no materials, first material must be 'air'")
    first = catalog.materials[0]
    if first.name != "air":
        _fail(
            first.source_file,
            first.name,
            "name",
            "first material must be 'air' so air gets id 0, got '" + first.name + "'",
        )


def _check_references(catalog: Catalog) -> None:
    names = {material.name for material in catalog.materials}
    for material in catalog.materials:
        for field_name in INTO_FIELDS:
            target = getattr(material, field_name)
            if target is not None and target not in names:
                _fail(material.source_file, material.name, field_name, f"unknown material '{target}'")
        for rule in material.emit:
            if rule.product not in names:
                _fail(material.source_file, material.name, "emit.product", f"unknown material '{rule.product}'")
            if rule.need is not None and rule.need not in names:
                _fail(material.source_file, material.name, "emit.need", f"unknown material '{rule.need}'")
            if rule.need_below is not None and rule.need_below not in names:
                _fail(material.source_file, material.name, "emit.need_below", f"unknown material '{rule.need_below}'")
    for reaction in catalog.reactions:
        for field_name in ("a", "b", "prod_a", "prod_b"):
            target = getattr(reaction, field_name)
            if target not in names:
                _fail(reaction.source_file, reaction.a, field_name, f"unknown material '{target}'")


def _check_reaction_counts(catalog: Catalog) -> None:
    counts: Counter[tuple[str, str]] = Counter()
    for reaction in catalog.reactions:
        pair = (reaction.a, reaction.b)
        counts[pair] += 1
        if counts[pair] > K_REACT:
            _fail(
                reaction.source_file,
                reaction.a,
                "reactions",
                f"more than K_REACT={K_REACT} reactions for ordered pair {pair}",
            )
