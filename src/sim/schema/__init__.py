"""Catalog schema subpackage: shared constants, reactions, materials and catalog checks.

The implementations live in the `base`, `reactions`, `records`, `materials`,
and `checks` submodules of this package; this module only re-exports their public
surface, so imports from `matter.schema` keep working.
"""

from sim.schema.base import (
    ANY,
    DIRECTION_BY_NAME,
    DOWN,
    E_MAX,
    GAS,
    K_REACT,
    LIQUID,
    N_MAX,
    POWDER,
    SELF,
    SOLID,
    STATE_BY_NAME,
    UNSUPPORTED_BREAK,
    UNSUPPORTED_BY_NAME,
    UNSUPPORTED_FALL,
    UP,
    CatalogError,
)
from sim.schema.materials import parse_catalog_files, resolve_catalog_files
from sim.schema.reactions import EmitRule, ReactionRecord
from sim.schema.records import Catalog, MaterialRecord

__all__ = [
    "ANY",
    "DIRECTION_BY_NAME",
    "DOWN",
    "E_MAX",
    "GAS",
    "K_REACT",
    "LIQUID",
    "N_MAX",
    "POWDER",
    "SELF",
    "SOLID",
    "STATE_BY_NAME",
    "UNSUPPORTED_BREAK",
    "UNSUPPORTED_BY_NAME",
    "UNSUPPORTED_FALL",
    "UP",
    "Catalog",
    "CatalogError",
    "EmitRule",
    "MaterialRecord",
    "ReactionRecord",
    "parse_catalog_files",
    "resolve_catalog_files",
]
