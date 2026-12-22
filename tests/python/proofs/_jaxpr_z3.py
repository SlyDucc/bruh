"""Translate the program that JAX traces from production code into Z3 terms."""

import itertools
from dataclasses import dataclass

import _z3_ops as ops
import jax
import numpy as np
from jax.extend import core


@dataclass(frozen=True)
class Symbols:
    """An array of Z3 terms with the data type that the traced function sees."""

    terms: np.ndarray
    dtype: np.dtype

    @property
    def flat(self) -> list:
        return list(self.terms.ravel())


def symbols(name: str, shape: tuple[int, ...], dtype) -> Symbols:
    """Return an array of free variables, one for each element."""
    return Symbols(_fill(shape, lambda at: ops.variable(f"{name}{list(at)}", dtype)), np.dtype(dtype))


def constants(values) -> Symbols:
    values = np.asarray(values)
    return Symbols(_lift(values, values.dtype), values.dtype)


def _fill(shape, make) -> np.ndarray:
    out = np.empty(shape, object)
    for at in np.ndindex(*shape):
        out[at] = make(at)
    return out


def _lift(values, dtype) -> np.ndarray:
    values = np.asarray(values)
    return _fill(values.shape, lambda at: ops.literal(values[at], dtype))


def _map(function, *arrays) -> np.ndarray:
    arrays = np.broadcast_arrays(*arrays)  # A traced program may mix scalars with arrays.
    return _fill(arrays[0].shape, lambda at: function(*(array[at] for array in arrays)))


def _reduce(function, array, axes) -> np.ndarray:
    moved = np.moveaxis(array, axes, range(len(axes)))
    moved = moved.reshape((-1, *moved.shape[len(axes) :]))
    return _fill(moved.shape[1:], lambda at: function(list(moved[(slice(None), *at)])))


def _pad(eqn, array, value) -> np.ndarray:
    config = eqn.params["padding_config"]
    out = _fill(eqn.outvars[0].aval.shape, lambda at: value.item())
    for at in np.ndindex(*array.shape):
        to = tuple(low + i * (gap + 1) for i, (low, _, gap) in zip(at, config, strict=True))
        if all(0 <= i < size for i, size in zip(to, out.shape, strict=True)):
            out[to] = array[at]
    return out


def _broadcast(eqn, array) -> np.ndarray:
    shape = [1] * len(eqn.params["shape"])
    for source, target in enumerate(eqn.params["broadcast_dimensions"]):
        shape[target] = array.shape[source]
    return np.broadcast_to(array.reshape(shape), eqn.params["shape"])


def _iota(eqn) -> np.ndarray:
    axis, shape = eqn.params["dimension"], eqn.params["shape"]
    return _fill(shape, lambda at: ops.literal(at[axis], eqn.params["dtype"]))


def _scatter_constant(eqn, array, index, update) -> np.ndarray:
    """Write one window at a fixed position, as `.at[:, 0, :].set(value)` does."""
    numbers = eqn.params["dimension_numbers"]
    if index.ndim != 1 or numbers.operand_batching_dims or not all(ops.is_value(i) for i in index):
        raise NotImplementedError("scatter at a computed position")
    window = [slice(None)] * array.ndim
    for axis, at in zip(numbers.scatter_dims_to_operand_dims, index, strict=True):
        if axis not in numbers.inserted_window_dims or not 0 <= at.as_signed_long() < array.shape[axis]:
            raise NotImplementedError("scatter window")
        window[axis] = at.as_signed_long()
    out = array.copy()
    out[tuple(window)] = update.reshape(out[tuple(window)].shape)
    return out


def _shape_rules():
    return {
        "broadcast_in_dim": _broadcast,
        "iota": _iota,
        "concatenate": lambda e, *x: np.concatenate(x, e.params["dimension"]),
        "stack": lambda e, *x: np.stack(x, e.params["axis"]),
        "transpose": lambda e, x: x.transpose(e.params["permutation"]),
        "rev": lambda e, x: np.flip(x, e.params["dimensions"]),
        "pad": _pad,
        "scatter": _scatter_constant,
        "slice": lambda e, x: x[
            tuple(
                map(
                    slice,
                    e.params["start_indices"],
                    e.params["limit_indices"],
                    e.params["strides"] or [1] * x.ndim,
                )
            )
        ],
        **{name: lambda e, x: x.reshape(e.outvars[0].aval.shape) for name in ("reshape", "squeeze", "expand_dims")},
    }


def _value_rules():
    return {
        "not": lambda e, x: _map(ops.invert, x),
        "clz": lambda e, x: _map(ops.leading_zeros, x),
        "convert_element_type": lambda e, x: _map(
            lambda term: ops.convert(term, e.invars[0].aval.dtype, e.params["new_dtype"]), x
        ),
        "reduce_sum": lambda e, x: _reduce(ops.total, x, e.params["axes"]),
        "reduce_and": lambda e, x: _reduce(ops.all_of, x, e.params["axes"]),
        "reduce_or": lambda e, x: _reduce(ops.any_of, x, e.params["axes"]),
    }


_RULES = _shape_rules() | _value_rules()


class Translator:
    """Evaluate a traced program on Z3 terms and collect the conditions that keep each lookup in range."""

    def __init__(self) -> None:
        self.in_range: list = []

    def run(self, closed, inputs: list) -> list:
        jaxpr = closed.jaxpr
        env = {var: _lift(value, var.aval.dtype) for var, value in zip(jaxpr.constvars, closed.consts, strict=True)}
        env |= dict(zip(jaxpr.invars, inputs, strict=True))

        def read(var):
            return _lift(var.val, var.aval.dtype) if isinstance(var, core.Literal) else env[var]

        for eqn in jaxpr.eqns:
            results = self._apply(eqn, [read(var) for var in eqn.invars])
            for var, result in zip(eqn.outvars, results, strict=True):
                if result.shape != var.aval.shape:
                    raise ValueError(f"{eqn.primitive.name}: {result.shape} is not {var.aval.shape}")
                env[var] = result
        return [read(var) for var in jaxpr.outvars]

    def _apply(self, eqn, x: list) -> list:
        name = eqn.primitive.name
        if name in ops.BINARY and len(x) == 2:
            return [_map(ops.binary(name, eqn.invars[0].aval.dtype), *x)]
        if name in _RULES:
            return [_RULES[name](eqn, *x)]
        if name == "select_n" and len(x) == 3 and ops.kind(eqn.invars[0].aval.dtype) == "b":
            return [_map(lambda pick, no, yes: ops.choose(pick, yes, no), *x)]
        if name == "gather":
            return [self._gather(eqn, *x)]
        if name == "optimization_barrier":
            return x
        if name == "unstack":
            return [np.asarray(part, object) for part in np.moveaxis(x[0], eqn.params["axis"], 0)]
        if name in ("jit", "pjit"):
            return self.run(eqn.params["jaxpr"], x)
        if name == "scan":
            return self._scan(eqn, x)
        raise NotImplementedError(name)  # A gap in the translation must stop the proof.

    def _scan(self, eqn, x: list) -> list:
        body = eqn.params["jaxpr"]
        # Only scanned arrays lose an axis inside the body.
        scanned = sum(o.aval.ndim > i.aval.ndim for o, i in zip(eqn.invars, body.jaxpr.invars, strict=True))
        stacked = sum(o.aval.ndim > i.aval.ndim for o, i in zip(eqn.outvars, body.jaxpr.outvars, strict=True))
        carried = len(eqn.outvars) - stacked
        fixed = len(x) - scanned - carried
        carry, rows = x[fixed : fixed + carried], []
        steps = range(eqn.params["length"])
        for step in reversed(steps) if eqn.params["reverse"] else steps:
            out = self.run(body, x[:fixed] + carry + [np.asarray(a[step], object) for a in x[fixed + carried :]])
            carry = out[:carried]
            rows.append(out[carried:])
        if eqn.params["reverse"]:
            rows.reverse()
        return carry + [np.stack(column) for column in zip(*rows, strict=True)]

    def _gather(self, eqn, array, index) -> np.ndarray:
        numbers, sizes = eqn.params["dimension_numbers"], eqn.params["slice_sizes"]
        shape = eqn.outvars[0].aval.shape
        batch = [axis for axis in range(len(shape)) if axis not in numbers.offset_dims]
        dropped = (*numbers.collapsed_slice_dims, *numbers.operand_batching_dims)
        kept = [axis for axis in range(array.ndim) if axis not in dropped]

        def lookup(at):
            row = tuple(at[axis] for axis in batch)
            base = [0] * array.ndim
            for axis, offset in zip(kept, numbers.offset_dims, strict=True):
                base[axis] = at[offset]
            for axis, source in zip(numbers.operand_batching_dims, numbers.start_indices_batching_dims, strict=True):
                base[axis] = row[source]
            starts = [(axis, index[(*row, i)]) for i, axis in enumerate(numbers.start_index_map)]
            return self._select(array, base, starts, sizes)

        return _fill(shape, lookup)

    def _select(self, array, base, starts, sizes):
        """Read one element at a symbolic position. The caller must prove that the position is in range."""
        found, hits = None, []
        spans = [range(array.shape[axis] - sizes[axis] + 1) for axis, _ in starts]
        for position in itertools.product(*spans):
            hit = ops.all_of(ops.fold(start == at) for (_, start), at in zip(starts, position, strict=True))
            if ops.z3.is_false(hit):
                continue
            source = list(base)
            for (axis, _), at in zip(starts, position, strict=True):
                source[axis] += at
            value = array[tuple(source)]
            found = value if found is None else ops.choose(hit, value, found)
            hits.append(hit)
        if found is None:
            raise ValueError("a lookup is always out of range")
        self.in_range.append(ops.any_of(hits))
        return found


def translate(function, *inputs: Symbols) -> tuple[list, list]:
    """Trace `function` and return its outputs as Z3 arrays, with the conditions that keep lookups in range."""
    # JAX reuses the trace of a function object. A new lambda keeps a planted bug from meeting the old trace.
    closed = jax.make_jaxpr(lambda *x: function(*x))(*(jax.ShapeDtypeStruct(x.terms.shape, x.dtype) for x in inputs))
    translator = Translator()
    outputs = translator.run(closed, [x.terms for x in inputs])
    return outputs, [condition for condition in translator.in_range if not ops.z3.is_true(condition)]
