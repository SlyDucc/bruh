"""Draw replayable PyTorch samples from explicit world, genome and lifetime keys."""

import math
from ctypes import c_bool, c_char_p, c_int, c_void_p

import torch
from torch import Tensor

from evolutionary_neural_networks._native import dispatch, function


def key(seed: int, device=None) -> Tensor:
    """Create a seed on the current PyTorch device."""
    return torch.tensor([0, seed & 0xFFFFFFFF], dtype=torch.int64, device=device).int()


@torch.library.custom_op("bruh::random_pairs", mutates_args=())
def _pairs(keys: Tensor, draws: int, offsets: Tensor | None = None) -> Tensor:
    if keys.dtype != torch.int32 or keys.shape[-1:] != (2,):
        raise ValueError("expected int32 random keys with a final dimension of two")
    keys = keys.contiguous()
    if offsets is not None:
        if offsets.device != keys.device or offsets.dtype != torch.int32 or offsets.shape != keys.shape[:-1]:
            raise ValueError("expected one int32 offset per key on the same device")
        offsets = offsets.contiguous()
    batches = keys.numel() // 2
    if max(batches, draws, batches * draws) >= 2**31:
        raise OverflowError("random draw exceeds the native index range")
    out = keys.new_empty((*keys.shape[:-1], draws, 2))
    call = function("random_pairs", c_char_p, c_bool, c_void_p, c_void_p, c_void_p, c_int, c_int, c_void_p)
    dispatch(
        call,
        keys.device,
        keys.data_ptr(),
        None if offsets is None else offsets.data_ptr(),
        batches,
        draws,
        out.data_ptr(),
    )
    return out


@_pairs.register_fake
def _shape(keys, draws, offsets=None):
    return keys.new_empty((*keys.shape[:-1], draws, 2))


@_pairs.register_vmap
def _batch(info, in_dims, keys, draws, offsets=None):
    def batch(x, dim):
        if dim is None:
            return x.expand(info.batch_size, *x.shape)
        return x.movedim(dim, 0)

    offsets = None if offsets is None else batch(offsets, in_dims[2])
    return _pairs(batch(keys, in_dims[0]), draws, offsets), 0


def split(key: Tensor, count: int = 2) -> Tensor:
    return _pairs(key, count)


def fold_in(key: Tensor, data) -> Tensor:
    if isinstance(data, int):
        offset = key.new_full(key.shape[:-1], c_int(data).value)
    else:
        offset = torch.as_tensor(data, device=key.device).int().expand(key.shape[:-1])
    return _pairs(key, 1, offset).squeeze(-2)


def bits(key: Tensor, shape=()) -> Tensor:
    """Return unsigned 32-bit words in tensors that support integer arithmetic."""
    a, b = split(key, math.prod(shape)).unbind(-1)
    return ((a ^ b).long() & 0xFFFFFFFF).reshape((*key.shape[:-1], *shape))


def uniform(key: Tensor, shape=(), dtype=torch.float32, minval=0.0, maxval=1.0) -> Tensor:
    unit = (bits(key, shape) >> 9).float() * (2**-23)
    return (unit * (maxval - minval) + minval).to(dtype)


def normal(key: Tensor, shape=(), dtype=torch.float32) -> Tensor:
    draws = uniform(key, shape, minval=-(1.0 - 2**-24))
    return (torch.erfinv(draws) * math.sqrt(2)).to(dtype)


def bernoulli(key: Tensor, p=0.5, shape=None) -> Tensor:
    if shape is None:
        shape = p.shape if isinstance(p, Tensor) else ()
    return uniform(key, shape) < p


def randint(key: Tensor, shape, minval, maxval, dtype=torch.int32) -> Tensor:
    high, low = split(key).unbind(-2)
    span = maxval - minval
    span = span.clamp_min(1).long() if isinstance(span, Tensor) else max(1, span)
    upper, lower = bits(high, shape) % span, bits(low, shape) % span
    value = ((upper * (2**32 % span) + lower) & 0xFFFFFFFF) % span
    return (minval + value).to(dtype)


def permutation(key: Tensor, n: int) -> Tensor:
    """Shuffle by stable random ranks, adding passes to make ties rare in large genomes."""
    order = torch.arange(n, device=key.device).expand(*key.shape[:-1], n)
    passes = math.ceil(3 * math.log(max(1, n)) / math.log(2**32 - 1))
    for _ in range(passes):
        key, draw = split(key).unbind(-2)
        rank = bits(draw, (n,)).argsort(dim=-1, stable=True)
        order = order.gather(-1, rank)
    return order


def categorical(key: Tensor, logits: Tensor) -> Tensor:
    u = uniform(key, logits.shape).clamp_min(torch.finfo(torch.float32).tiny)
    return (logits - torch.log(-torch.log(u))).argmax(dim=-1)
