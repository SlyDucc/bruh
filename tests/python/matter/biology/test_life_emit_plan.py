"""Tests that the life emit plan skips only work that cannot write.

`life_pass` skips emit slots, direction batches, and need scans that
the emit tables of the call rule out. Each case compares that planned
path with the full loop bit for bit: once with the plan forced to the
full plan, and once with the tables passed as traced `jit` arguments,
which is the case where the pass must fall back by itself.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.biology.life import emit, life_pass
from evolutionary_neural_networks.matter.biology.life.aging import advance_age
from evolutionary_neural_networks.matter.biology.life.plan import emit_plan, full_plan
from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.schema.base import ANY, DOWN, E_MAX, SELF, UP

pytestmark = pytest.mark.xdist_group("passes")

_TABLES = (
    "emit_product",
    "emit_dir",
    "emit_chance",
    "emit_need",
    "emit_need_below",
    "emit_temp_lo",
    "emit_temp_hi",
)
_SIZE = 8
_KEYS = (0, 1, 2, 3)
_FIELDS = ("material", "age", "burn", "light")
# (source, slot, product, direction, chance, need, need_below). The last two rows can never fire:
# one has chance 0 and one has no product, so the plan must not count their directions or needs.
_MULTI_RULES = (
    ("plant", 1, "fruit", UP, 0.5, "metal", None),
    ("seed", 2, "rot", DOWN, 0.3, None, "water"),
    ("water", 1, "seed", DOWN, 0.2, None, None),
    ("fruit", 2, "plant", SELF, 0.4, "air", None),
    ("rot", 1, "seed", ANY, 0.0, None, "soil"),
    ("wood", 2, None, UP, 0.9, "water", "soil"),
)
_UP_ONLY_RULES = (("plant", 2, "seed", UP, 0.6, None, None), ("wood", 0, None, SELF, 0.9, "water", "soil"))


def _variant(chem: Chemistry, rules: tuple, clear: bool) -> Chemistry:
    """Return the catalog with extra emit rows, after clearing every emit row when `clear` is set."""
    tables = {name: np.array(getattr(chem, name)) for name in _TABLES}
    if clear:
        tables["emit_product"][:] = -1
        tables["emit_chance"][:] = 0.0
        tables["emit_need"][:] = -1
        tables["emit_need_below"][:] = -1
    for source, slot, product, direction, chance, need, need_below in rules:
        row = chem.names.index(source)
        tables["emit_product"][row, slot] = -1 if product is None else chem.names.index(product)
        tables["emit_dir"][row, slot] = direction
        tables["emit_chance"][row, slot] = chance
        tables["emit_need"][row, slot] = -1 if need is None else chem.names.index(need)
        tables["emit_need_below"][row, slot] = -1 if need_below is None else chem.names.index(need_below)
        tables["emit_temp_lo"][row, slot] = -np.inf
        tables["emit_temp_hi"][row, slot] = np.inf
    return chem.replace(**{name: jnp.asarray(table) for name, table in tables.items()})


def _variants(chem: Chemistry) -> dict[str, Chemistry]:
    return {
        "shipped": chem,
        "multi": _variant(chem, _MULTI_RULES, clear=False),
        "up_only": _variant(chem, _UP_ONLY_RULES, clear=True),
        "dead": _variant(chem, (), clear=True),
    }


def _random_cells(chem: Chemistry, seed: int) -> Cells:
    """Return a random mix of emit sources and empty cells with mixed temp, age, and burn.

    Metal is rare, so a rule that needs metal fires only for some sources.
    """
    rng = np.random.default_rng(seed)
    shape = (_SIZE, _SIZE, _SIZE)
    cells = initial_cells(Config(*shape), chem)
    ids = np.array(
        [chem.names.index(name) for name in ("air", "seed", "plant", "water", "soil", "fruit", "rot", "wood", "metal")]
    )
    material = ids[rng.choice(len(ids), size=shape, p=(0.32, 0.14, 0.16, 0.14, 0.08, 0.05, 0.05, 0.05, 0.01))]
    return cells.replace(
        material=jnp.asarray(material, dtype=jnp.uint8),
        temp=jnp.asarray(rng.uniform(0.0, 45.0, shape), dtype=cells.temp.dtype),
        age=jnp.asarray(rng.integers(0, 90, shape), dtype=jnp.uint8),
        burn=jnp.asarray(rng.integers(0, 3, shape), dtype=jnp.uint8),
    )


def _assert_same(got: Cells, want: Cells, label: str) -> None:
    for field in _FIELDS:
        a, b = np.asarray(getattr(got, field)), np.asarray(getattr(want, field))
        assert a.dtype == b.dtype, (label, field)
        # Light is bfloat16: compare its bits.
        np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8), err_msg=f"{label}: {field}")


def test_emit_plan_reads_the_tables_of_the_call(chem: Chemistry) -> None:
    variants = _variants(chem)
    assert emit_plan(variants["shipped"]) == ((0, frozenset({ANY, SELF}), False, True, True, True, True),)
    assert emit_plan(variants["multi"]) == (
        (0, frozenset({ANY, SELF}), False, True, True, True, True),
        (1, frozenset({UP, DOWN}), True, False, False, False, False),
        (2, frozenset({DOWN, SELF}), True, True, False, False, False),
    )
    assert emit_plan(variants["up_only"]) == ((2, frozenset({UP}), False, False, False, False, False),)
    assert emit_plan(variants["dead"]) == ()


def test_emit_plan_is_full_for_traced_tables(chem: Chemistry) -> None:
    seen = []

    def probe(product):
        seen.append(emit_plan(chem.replace(emit_product=product)))
        return product

    jax.jit(probe)(chem.emit_product)
    assert seen == [full_plan()]
    assert [plan.slot for plan in full_plan()] == list(range(E_MAX))


def test_planned_emits_match_full_loop_bit_for_bit(chem: Chemistry, monkeypatch: pytest.MonkeyPatch) -> None:
    """The planned path, the forced full loop, and the traced-table fallback agree over several keys."""
    traced = jax.jit(lambda cells, tables, key: life_pass(cells, chem.replace(**tables), key, 0))
    changed = 0
    for name, variant in _variants(chem).items():
        tables = {table: getattr(variant, table) for table in _TABLES}
        for seed in _KEYS:
            cells, key = _random_cells(chem, seed), jax.random.key(seed)
            planned = life_pass(cells, variant, key, 0)
            with monkeypatch.context() as patch:
                patch.setattr(emit, "emit_plan", lambda _chem: full_plan())
                full = life_pass(cells, variant, key, 0)
            _assert_same(planned, full, f"{name} key {seed} forced full loop")
            _assert_same(planned, traced(cells, tables, key), f"{name} key {seed} traced tables")
            if name != "dead":
                changed += int(
                    np.sum(np.asarray(planned.material) != np.asarray(advance_age(cells.material, cells.age, chem)[0]))
                )
    # The comparison is vacuous unless emit writes happen.
    assert changed > 100
