"""NumPy evaluation of the common ``jax.lax`` primitives, for jaxpr walkers.

:func:`numpy_bind` applies a primitive to NumPy arrays without going through
XLA. Binding a primitive eagerly compiles it once per new combination of shapes
and parameters, about 20 ms each, so a walk over a jaxpr that evaluates a
hundred small equations spends seconds compiling the first time it meets a new
size. These rules compute the same values directly.

Only primitives whose result NumPy reproduces exactly are listed: index
arithmetic (reshape, slice, gather, ...), IEEE ``+ - * /``, comparisons and
selections. Transcendentals, powers and integer division, whose results can
differ in the last bit or in rounding direction, are not: for those, and for
any parameter a rule does not handle, :func:`numpy_bind` returns ``None`` and
the caller binds the primitive itself. ``tests/unit/test_jaxpr_numpy.py``
compares every rule with ``primitive.bind``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from jax import lax

__all__ = ["numpy_bind", "scatter_targets"]

_Rule = Callable[[list[np.ndarray], dict[str, Any]], "np.ndarray | list[np.ndarray] | None"]

_BINARY: dict[str, Callable] = {
    "add": np.add,
    "add_any": np.add,
    "sub": np.subtract,
    "mul": np.multiply,
    "max": np.maximum,
    "min": np.minimum,
    "lt": np.less,
    "le": np.less_equal,
    "gt": np.greater,
    "ge": np.greater_equal,
    "eq": np.equal,
    "ne": np.not_equal,
    "and": np.bitwise_and,
    "or": np.bitwise_or,
}
_UNARY: dict[str, Callable] = {
    "neg": np.negative,
    "not": np.invert,
    "abs": np.abs,
    "floor": np.floor,
    "ceil": np.ceil,
    "sign": np.sign,
    "is_finite": np.isfinite,
    "copy": np.copy,
    "copy_p": np.copy,
    "stop_gradient": np.asarray,
}


def numpy_bind(name: str, args: Sequence[Any], params: dict[str, Any]) -> list[np.ndarray] | None:
    """Apply the primitive ``name`` to ``args`` with NumPy.

    Parameters
    ----------
    name : str
        The primitive's name (``eqn.primitive.name``).
    args : sequence of array_like
        The operands.
    params : dict
        The equation's parameters (``eqn.params``).

    Returns
    -------
    list of np.ndarray or None
        The outputs (one entry unless the primitive has several), in NumPy's
        dtypes for the operands: the caller casts them to the output avals'
        dtypes where it needs to. ``None`` when there is no NumPy rule for this
        primitive or these parameters.
    """
    arrays = [np.asarray(a) for a in args]
    if name in _BINARY and len(arrays) == 2:
        out = _BINARY[name](arrays[0], arrays[1])
    elif name in _UNARY and len(arrays) == 1:
        out = _UNARY[name](arrays[0])
    else:
        rule = _RULES.get(name)
        if rule is None:
            return None
        out = rule(arrays, params)
        if out is None:
            return None
    return [np.asarray(o) for o in out] if isinstance(out, list) else [np.asarray(out)]


# --- element-wise ---------------------------------------------------------------


def _div(a: list[np.ndarray], p: dict) -> np.ndarray | None:
    """Floating division only: integer division in XLA rounds toward zero."""
    if not all(np.issubdtype(x.dtype, np.floating) for x in a):
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.divide(a[0], a[1])


def _select_n(a: list[np.ndarray], p: dict) -> np.ndarray:
    which, cases = a[0], np.broadcast_arrays(*a[1:])
    return np.choose(np.broadcast_to(which.astype(np.intp), cases[0].shape), cases)


def _convert(a: list[np.ndarray], p: dict) -> np.ndarray | None:
    """A cast; float to integer is left to XLA, whose result for a non-finite or
    out-of-range value is its own."""
    (x,) = a
    new = np.dtype(p["new_dtype"])
    if np.issubdtype(x.dtype, np.inexact) and np.issubdtype(new, np.integer):
        return None
    return x.astype(new)


def _iota(a: list[np.ndarray], p: dict) -> np.ndarray:
    shape, dim = tuple(p["shape"]), p["dimension"]
    line = np.arange(shape[dim], dtype=np.dtype(p["dtype"]))
    return np.broadcast_to(line.reshape([-1 if d == dim else 1 for d in range(len(shape))]), shape)


# --- data movement -------------------------------------------------------------


def _reshape(a: list[np.ndarray], p: dict) -> np.ndarray | None:
    if len(a) != 1 or p.get("dimensions") is not None:
        return None
    return a[0].reshape(p["new_sizes"])


def _broadcast_in_dim(a: list[np.ndarray], p: dict) -> np.ndarray | None:
    if len(a) != 1:  # dynamic shape operands
        return None
    (x,) = a
    shape = tuple(p["shape"])
    placed = [1] * len(shape)
    for axis, dim in enumerate(p["broadcast_dimensions"]):
        placed[dim] = x.shape[axis]
    return np.broadcast_to(x.reshape(placed), shape)


def _slice(a: list[np.ndarray], p: dict) -> np.ndarray:
    strides = p["strides"] or (1,) * a[0].ndim
    index = tuple(
        slice(s, e, k)
        for s, e, k in zip(p["start_indices"], p["limit_indices"], strides, strict=True)
    )
    return a[0][index]


def _pad(a: list[np.ndarray], p: dict) -> np.ndarray:
    """Interior padding first, then edge padding (a negative edge crops)."""
    x, value = a
    config = p["padding_config"]
    shape = [
        n + max(n - 1, 0) * interior for n, (_, _, interior) in zip(x.shape, config, strict=True)
    ]
    dilated = np.full(shape, value, dtype=np.result_type(x, value))
    dilated[tuple(slice(None, None, interior + 1) for _, _, interior in config)] = x
    padded = np.pad(
        dilated,
        [(max(lo, 0), max(hi, 0)) for lo, hi, _ in config],
        constant_values=value,
    )
    crop = tuple(
        slice(max(-lo, 0), n - max(-hi, 0))
        for (lo, hi, _), n in zip(config, padded.shape, strict=True)
    )
    return padded[crop]


def _clamped_starts(starts: list[np.ndarray], shape: Sequence[int], sizes: Sequence[int]) -> list:
    """Dynamic-slice start indices, clamped so the window lies in the operand."""
    return [int(np.clip(int(s), 0, n - k)) for s, n, k in zip(starts, shape, sizes, strict=True)]


def _dynamic_slice(a: list[np.ndarray], p: dict) -> np.ndarray:
    x, sizes = a[0], p["slice_sizes"]
    starts = _clamped_starts(a[1:], x.shape, sizes)
    return x[tuple(slice(s, s + k) for s, k in zip(starts, sizes, strict=True))]


def _dynamic_update_slice(a: list[np.ndarray], p: dict) -> np.ndarray:
    x, update = a[0], a[1]
    starts = _clamped_starts(a[2:], x.shape, update.shape)
    out = x.copy()
    out[tuple(slice(s, s + k) for s, k in zip(starts, update.shape, strict=True))] = update
    return out


def _squeeze(a: list[np.ndarray], p: dict) -> np.ndarray:
    return np.squeeze(a[0], axis=tuple(p["dimensions"]))


def _split(a: list[np.ndarray], p: dict) -> list[np.ndarray]:
    edges = np.cumsum(p["sizes"])[:-1]
    return np.split(a[0], edges, axis=p["axis"])


def _gather(a: list[np.ndarray], p: dict) -> np.ndarray | None:
    """XLA's gather, with the index vector in the last dimension of the start
    indices (as ``jax.lax.gather`` always builds it)."""
    operand, indices = a
    dn, sizes = p["dimension_numbers"], tuple(p["slice_sizes"])
    mode = p["mode"]
    if mode not in (
        lax.GatherScatterMode.CLIP,
        lax.GatherScatterMode.PROMISE_IN_BOUNDS,
        lax.GatherScatterMode.FILL_OR_DROP,
    ):
        return None
    batch_shape = indices.shape[:-1]
    window = [
        d
        for d in range(operand.ndim)
        if d not in dn.collapsed_slice_dims and d not in dn.operand_batching_dims
    ]
    out_rank = len(batch_shape) + len(dn.offset_dims)
    out_shape, batch_axes = [0] * out_rank, []
    batch_iter = iter(batch_shape)
    for axis in range(out_rank):
        if axis in dn.offset_dims:
            out_shape[axis] = sizes[window[dn.offset_dims.index(axis)]]
        else:
            out_shape[axis] = next(batch_iter)
            batch_axes.append(axis)
    grid = np.indices(out_shape, dtype=np.int64) if out_rank else np.zeros((0,), np.int64)
    batch = tuple(grid[axis] for axis in batch_axes)
    vectors = indices[batch] if batch else indices  # (*out_shape, len(start_index_map))
    starts = [np.zeros(out_shape, np.int64) for _ in range(operand.ndim)]
    for k, dim in enumerate(dn.start_index_map):
        starts[dim] = np.broadcast_to(vectors[..., k], out_shape).astype(np.int64)
    for op_dim, idx_dim in zip(
        dn.operand_batching_dims, dn.start_indices_batching_dims, strict=True
    ):
        starts[op_dim] = batch[idx_dim]
    upper = [n - k for n, k in zip(operand.shape, sizes, strict=True)]
    in_bounds = np.ones(out_shape, dtype=bool)
    for dim in range(operand.ndim):
        in_bounds &= (starts[dim] >= 0) & (starts[dim] <= upper[dim])
        starts[dim] = np.clip(starts[dim], 0, upper[dim])
    position = list(starts)
    for j, dim in enumerate(window):
        position[dim] = starts[dim] + grid[dn.offset_dims[j]]
    out = operand[tuple(position)] if operand.ndim else np.broadcast_to(operand, out_shape)
    if mode == lax.GatherScatterMode.FILL_OR_DROP:
        out = np.where(in_bounds, out, _gather_fill(p.get("fill_value"), operand.dtype))
    return out


def _gather_fill(value: Any, dtype: np.dtype) -> Any:
    """The value an out-of-bounds window is filled with: ``fill_value``, or by
    default NaN, the smallest signed or largest unsigned integer, or true."""
    if value is not None:
        return value
    if np.issubdtype(dtype, np.inexact):
        return np.nan
    if np.issubdtype(dtype, np.signedinteger):
        return np.iinfo(dtype).min
    if np.issubdtype(dtype, np.unsignedinteger):
        return np.iinfo(dtype).max
    return True


_RULES: dict[str, _Rule] = {
    "div": _div,
    "select_n": _select_n,
    "convert_element_type": _convert,
    "iota": _iota,
    "reshape": _reshape,
    "broadcast_in_dim": _broadcast_in_dim,
    "squeeze": _squeeze,
    "transpose": lambda a, p: np.transpose(a[0], p["permutation"]),
    "rev": lambda a, p: np.flip(a[0], axis=tuple(p["dimensions"])),
    "slice": _slice,
    "concatenate": lambda a, p: np.concatenate(a, axis=p["dimension"]),
    "pad": _pad,
    "dynamic_slice": _dynamic_slice,
    "dynamic_update_slice": _dynamic_update_slice,
    "split": _split,
    "gather": _gather,
}


def scatter_targets(
    operand_shape: Sequence[int], indices: np.ndarray, updates_shape: Sequence[int], params: dict
) -> np.ndarray | None:
    """For each entry of a scatter's updates, the flat operand entry it lands
    in, or ``-1`` for an update the scatter drops.

    A scatter is the transpose of the gather with the same dimension numbers:
    update window dimensions are gather offset dimensions, inserted window
    dimensions are collapsed ones. So this gathers operand positions. An index
    the caller promised in bounds is clamped as under ``CLIP``, which can only
    name an entry the scatter might reach.

    Parameters
    ----------
    operand_shape : sequence of int
        The scatter operand's shape.
    indices : np.ndarray
        The scatter indices, the index vector in the last dimension.
    updates_shape : sequence of int
        The updates' shape.
    params : dict
        The scatter equation's parameters.

    Returns
    -------
    np.ndarray or None
        ``(updates.size,)`` int64 flat operand positions, ``-1`` where dropped;
        ``None`` for a mode with no rule here.
    """
    dn, mode = params["dimension_numbers"], params["mode"]
    if mode == lax.GatherScatterMode.PROMISE_IN_BOUNDS:
        mode = lax.GatherScatterMode.CLIP
    one = set(dn.inserted_window_dims) | set(dn.operand_batching_dims)
    window = iter(updates_shape[d] for d in dn.update_window_dims)
    sizes = tuple(1 if d in one else next(window) for d in range(len(operand_shape)))
    gather_params = {
        "dimension_numbers": lax.GatherDimensionNumbers(
            offset_dims=tuple(dn.update_window_dims),
            collapsed_slice_dims=tuple(dn.inserted_window_dims),
            start_index_map=tuple(dn.scatter_dims_to_operand_dims),
            operand_batching_dims=tuple(dn.operand_batching_dims),
            start_indices_batching_dims=tuple(dn.scatter_indices_batching_dims),
        ),
        "slice_sizes": sizes,
        "mode": mode,
        "fill_value": -1,
    }
    positions = np.arange(int(np.prod(operand_shape, dtype=int)), dtype=np.int64)
    targets = _gather([positions.reshape(operand_shape), np.asarray(indices)], gather_params)
    if targets is None:
        return None
    return targets.reshape(-1)
