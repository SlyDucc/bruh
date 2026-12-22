"""Give each JAX scalar operation its Z3 meaning."""

import numpy as np
import z3

# Floats are opaque and float operations are unknown functions, so a proof holds for any rounding, NaN or infinity.
FLOAT = z3.DeclareSort("Float")
_COMPARISONS = ("lt", "le", "gt", "ge", "eq", "ne")


def kind(dtype) -> str:
    """Return `b`, `u`, `i` or `f` for a Boolean, unsigned, signed or floating type."""
    dtype = np.dtype(dtype)
    if dtype == np.bool_:
        return "b"
    return dtype.kind if dtype.kind in "ui" else "f"


def _bits(dtype) -> int:
    return np.dtype(dtype).itemsize * 8


def literal(value, dtype):
    if kind(dtype) == "b":
        return z3.BoolVal(bool(value))
    if kind(dtype) == "f":
        return z3.Const(f"{np.dtype(dtype)}:{float(value)!r}", FLOAT)
    return z3.BitVecVal(int(value), _bits(dtype))


def variable(name: str, dtype):
    if kind(dtype) == "b":
        return z3.Bool(name)
    return z3.Const(name, FLOAT) if kind(dtype) == "f" else z3.BitVec(name, _bits(dtype))


def is_value(term) -> bool:
    return z3.is_bv_value(term) or z3.is_true(term) or z3.is_false(term)


def _drop(terms, neutral, absorbing, join):
    if any(term.eq(absorbing) for term in terms):
        return absorbing
    rest = [term for term in terms if not term.eq(neutral)]
    if len(rest) < 2:
        return rest[0] if rest else neutral
    return join(*rest)


def all_of(terms):
    return _drop(list(terms), z3.BoolVal(True), z3.BoolVal(False), z3.And)


def any_of(terms):
    return _drop(list(terms), z3.BoolVal(False), z3.BoolVal(True), z3.Or)


def choose(condition, then, other):
    if z3.is_true(condition) or then.eq(other):
        return then
    return other if z3.is_false(condition) else z3.If(condition, then, other)


def fold(term):
    """Evaluate constants only. Simplifying whole shared terms at each step would take quadratic time."""
    return z3.simplify(term) if term.children() and all(is_value(child) for child in term.children()) else term


_ANY_INT = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "eq": lambda a, b: a == b,
    "ne": lambda a, b: a != b,
    "and": lambda a, b: a & b,
    "or": lambda a, b: a | b,
    "xor": lambda a, b: a ^ b,
    "shift_left": lambda a, b: a << b,
    "shift_right_logical": z3.LShR,
}
_SIGNED = {
    "lt": lambda a, b: a < b,
    "le": lambda a, b: a <= b,
    "gt": lambda a, b: a > b,
    "ge": lambda a, b: a >= b,
    "min": lambda a, b: z3.If(a < b, a, b),
    "max": lambda a, b: z3.If(a > b, a, b),
}
_UNSIGNED = {
    "lt": z3.ULT,
    "le": z3.ULE,
    "gt": z3.UGT,
    "ge": z3.UGE,
    "min": lambda a, b: z3.If(z3.ULT(a, b), a, b),
    "max": lambda a, b: z3.If(z3.UGT(a, b), a, b),
}
_BOOLEAN = {
    "and": lambda a, b: all_of((a, b)),
    "or": lambda a, b: any_of((a, b)),
    "xor": z3.Xor,
    "eq": lambda a, b: a == b,
    "ne": lambda a, b: a != b,
}
_FLOAT_BINARY = ("add", "sub", "mul", "div", "min", "max")
BINARY = set(_ANY_INT) | set(_SIGNED) | set(_FLOAT_BINARY)


def binary(name: str, dtype):
    """Return the function for one two-argument operation. A missing entry raises instead of guessing."""
    group = kind(dtype)
    if group == "f":
        if name not in _COMPARISONS + _FLOAT_BINARY:
            raise NotImplementedError(f"{name} on {dtype}")
        result = z3.BoolSort() if name in _COMPARISONS else FLOAT
        return z3.Function(f"{name}:{np.dtype(dtype)}", FLOAT, FLOAT, result)
    tables = {"b": (_BOOLEAN,), "i": (_ANY_INT, _SIGNED), "u": (_ANY_INT, _UNSIGNED)}[group]
    for table in tables:
        if name in table:
            return lambda a, b: fold(table[name](a, b))
    raise NotImplementedError(f"{name} on {dtype}")


def invert(term):
    return fold(z3.Not(term) if z3.is_bool(term) else ~term)


def leading_zeros(term):
    size = term.size()
    count = z3.BitVecVal(size, size)
    for bit in range(size):
        count = choose(fold(fold(z3.Extract(bit, bit, term)) == 1), z3.BitVecVal(size - 1 - bit, size), count)
    return count


def convert(term, source, target):
    """Convert between types as JAX does. Integer and float conversions need no support here yet."""
    before, after = kind(source), kind(target)
    if before == "f" and after == "f":
        same = np.dtype(source) == np.dtype(target)
        return term if same else z3.Function(f"{np.dtype(source)}->{np.dtype(target)}", FLOAT, FLOAT)(term)
    if before == "b":
        return term if after == "b" else choose(term, literal(1, target), literal(0, target))
    if "f" in (before, after):
        raise NotImplementedError(f"{source} to {target}")
    if after == "b":
        return fold(term != 0)
    grow = _bits(target) - _bits(source)
    if grow <= 0:
        return fold(z3.Extract(_bits(target) - 1, 0, term)) if grow else term
    return fold(z3.SignExt(grow, term) if before == "i" else z3.ZeroExt(grow, term))


def _single_bit(term):
    """Return the position of a Boolean that was shifted to a fixed bit, or None for any other term."""
    position = 0
    if term.decl().kind() == z3.Z3_OP_BSHL and z3.is_bv_value(term.arg(1)):
        position, term = term.arg(1).as_long(), term.arg(0)
    if not z3.is_app_of(term, z3.Z3_OP_ITE):
        return None
    values = [child.as_long() if z3.is_bv_value(child) else None for child in term.children()[1:]]
    return position if values == [1, 0] else None


def total(terms):
    """Sum integers. Bits at distinct positions never carry, so OR then gives the same word without an adder."""
    rest = [term for term in terms if not (z3.is_bv_value(term) and term.as_long() == 0)]
    if not rest:
        return terms[0]
    positions = [_single_bit(term) for term in rest]
    disjoint = None not in positions and len(set(positions)) == len(positions)
    result = rest[0]
    for term in rest[1:]:
        result = fold(result | term if disjoint else result + term)
    return result
