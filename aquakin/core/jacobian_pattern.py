"""The structural Jacobian pattern of a JAX function, read from its jaxpr.

:func:`jacobian_pattern` answers "which entries of this argument can each output
depend on?" by walking the function's jaxpr and propagating, for every value,
the set of input entries its derivative can be nonzero in. It never evaluates a
derivative at a sample point, so a dependency that is zero at one state (a
saturated ``min``, the untaken side of a ``where``, an inactive phase of a cycle)
is still found: the pattern holds for every input value.

The rules follow the index-set propagation of asdex (Hill and Dalle, MIT
licence; its notice is in ``LICENSES/asdex.txt``):

- **Never miss a nonzero.** A rule may report extra entries, never fewer. A
  primitive without a precise rule gets the conservative pattern: every output
  entry depends on every input entry of its operands. Such fallbacks are
  recorded on the result, so a coarse pattern can be traced to its cause.
- **Dependencies are derivatives, not data flow.** Integer and boolean values,
  and piecewise-constant operations (``floor``, ``sign``, comparisons, a
  ``searchsorted`` index), carry none, so a ``where``'s predicate does not join
  the selected value's pattern.
- **Only trace-time constants sharpen a pattern.** A literal or a closure
  constant, and anything computed from them alone, has a known value: a known
  zero factor drops the other factor's dependencies, and known indices resolve
  a ``gather`` or ``scatter`` exactly. Any other operand is treated as
  unknown, whatever value it was traced with.
- **Control flow takes every path.** ``cond`` joins its branches, and ``while``
  and ``scan`` iterate their carries to a fixed point.

Data movement (reshape, broadcast, slice, concatenate, gather with known
indices, ...) is handled by applying the primitive to arrays of element
positions; a scatter by gathering operand positions, its transpose; sums and
``dot_general`` by reducing or contracting the dependency rows. The common
primitives are applied with NumPy (:mod:`aquakin.core.jaxpr_numpy`), since
binding one compiles it for every new shape; the rest are bound.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend import core as jex_core

from aquakin.core.jaxpr_numpy import numpy_bind, scatter_targets

__all__ = ["JacobianPattern", "jacobian_pattern"]

#: Primitives that run a function of the caller's on the host. A trace never runs
#: them, even where all their operands are constants: it takes both branches of a
#: ``cond``, so it would raise the error of a guard (``equinox.error_if``) that no
#: value ever trips.
_HOST_CALLS = frozenset({"pure_callback", "io_callback", "debug_callback"})

# Element-wise primitives whose output entry k depends on entry k of every
# operand (a scalar operand broadcasts). Their partials are generically nonzero.
_ELEMENTWISE = frozenset(
    {
        "neg", "exp", "exp2", "log", "log1p", "expm1", "sqrt", "rsqrt", "cbrt", "abs",
        "sin", "cos", "tan", "sinh", "cosh", "tanh", "asin", "acos", "atan", "asinh",
        "acosh", "atanh", "logistic", "erf", "erfc", "erf_inv", "lgamma", "digamma",
        "square", "copy", "copy_p", "reduce_precision", "real", "imag", "conj",
        "add", "add_any", "sub", "max", "min", "pow", "atan2", "rem", "nextafter",
        "clamp", "convert_element_type", "optimization_barrier", "name",
    }
)  # fmt: skip
# Piecewise-constant primitives: zero derivative almost everywhere.
_ZERO_DERIVATIVE = frozenset(
    {"floor", "ceil", "round", "sign", "stop_gradient", "is_finite", "iota", "empty", "empty2"}
)
# Data movement: each output entry copies at most one operand entry.
_MOVEMENT = frozenset(
    {
        "reshape", "broadcast_in_dim", "squeeze", "expand_dims", "transpose", "rev",
        "slice", "concatenate", "pad", "stack", "split", "unstack", "tile",
        "dynamic_slice", "dynamic_update_slice", "gather",
    }
)  # fmt: skip
# Operands of a movement primitive that are positions, not data: they must be
# known constants for the exact rule.
_INDEX_OPERANDS = {
    "dynamic_slice": lambda n: range(1, n),
    "dynamic_update_slice": lambda n: range(2, n),
    "gather": lambda n: range(1, n),
}
# Primitives whose output value is not a trace-time constant even with constant
# operands: an uninitialized buffer, random bits.
_UNDEFINED_VALUES = frozenset(
    {"empty", "empty2", "random_bits", "random_seed", "random_split", "random_fold_in",
     "random_wrap", "random_unwrap", "rng_bit_generator", "platform_index"}
)  # fmt: skip
_REDUCTIONS = frozenset({"reduce_sum", "reduce_max", "reduce_min", "reduce_prod"})
_CUMULATIVE = frozenset({"cumsum", "cumprod", "cummax", "cummin", "cumlogsumexp"})
_SCATTERS = frozenset(
    {"scatter", "scatter-add", "scatter_add", "scatter-mul", "scatter_mul", "scatter-min",
     "scatter_min", "scatter-max", "scatter_max", "scatter-sub", "scatter_sub"}
)  # fmt: skip
_CALLS = frozenset(
    {"pjit", "jit", "closed_call", "core_call", "named_call", "remat", "remat2", "checkpoint",
     "custom_jvp_call", "custom_vjp_call", "custom_vjp_call_jaxpr", "custom_lin"}
)  # fmt: skip


@dataclass(frozen=True)
class JacobianPattern:
    """The structural Jacobian pattern :func:`jacobian_pattern` traced.

    Attributes
    ----------
    pattern : np.ndarray
        ``(n_outputs, n_inputs)`` boolean: entry ``(i, j)`` is true when output
        entry ``i`` (the function's output leaves, flattened and concatenated)
        can have a nonzero derivative with respect to input entry ``j`` of the
        traced argument.
    fallbacks : frozenset of str
        The primitives that had no precise rule and got the conservative
        pattern. Empty when the pattern is as tight as the rules allow.
    """

    pattern: np.ndarray
    fallbacks: frozenset[str] = field(default_factory=frozenset)


@dataclass
class _Value:
    """What the walk knows about one jaxpr value: its dependency rows
    ``(size, n_in)`` and, for a trace-time constant, its value."""

    deps: np.ndarray
    known: np.ndarray | None = None


class _Walk:
    """One propagation: the number of traced input entries and the fallbacks met."""

    def __init__(self, n_in: int):
        self.n_in = n_in
        self.fallbacks: set[str] = set()

    # --- helpers --------------------------------------------------------------

    def empty(self, aval) -> np.ndarray:
        return np.zeros((_size(aval), self.n_in), dtype=bool)

    def dense(self, outvars, ins: list[_Value], name: str) -> list[_Value]:
        """The conservative pattern, recorded as a fallback when it adds anything
        (operands with no dependencies give an empty pattern, which is exact)."""
        union = np.zeros(self.n_in, dtype=bool)
        for v in ins:
            union |= v.deps.any(axis=0)
        if union.any():
            self.fallbacks.add(name)
        return [_Value(np.tile(union, (_size(o.aval), 1))) for o in outvars]

    def read(self, env: dict, var) -> _Value:
        if isinstance(var, jex_core.Literal):
            return _Value(self.empty(var.aval), np.asarray(var.val))
        return env[var]

    # --- the walk -------------------------------------------------------------

    def jaxpr(self, jaxpr, consts: list[_Value], args: list[_Value]) -> list[_Value]:
        env: dict = {}
        for var, val in zip(jaxpr.constvars, consts, strict=True):
            env[var] = val
        for var, val in zip(jaxpr.invars, args, strict=True):
            env[var] = val
        for eqn in jaxpr.eqns:
            ins = [self.read(env, v) for v in eqn.invars]
            outs = self.equation(eqn, ins)
            for var, val in zip(eqn.outvars, outs, strict=True):
                if not _differentiable(var.aval):
                    val = _Value(self.empty(var.aval), val.known)
                env[var] = val
        return [self.read(env, v) for v in jaxpr.outvars]

    def equation(self, eqn, ins: list[_Value]) -> list[_Value]:
        if (
            all(v.known is not None for v in ins)
            and eqn.primitive.name not in _CALLS
            and eqn.primitive.name not in _UNDEFINED_VALUES | _HOST_CALLS
        ):
            known = _evaluate(eqn, [v.known for v in ins])
            if known is not None:
                return [
                    _Value(self.empty(o.aval), k) for o, k in zip(eqn.outvars, known, strict=True)
                ]
        name = eqn.primitive.name
        if all(not _differentiable(o.aval) for o in eqn.outvars):
            return [_Value(self.empty(o.aval)) for o in eqn.outvars]
        handler = _HANDLERS.get(name)
        if handler is None:
            for group, rule in _GROUP_HANDLERS:
                if name in group:
                    handler = rule
                    break
        if handler is None:
            return self.dense(eqn.outvars, ins, name)
        return handler(self, eqn, ins)


# --- rules --------------------------------------------------------------------


def _elementwise(walk: _Walk, eqn, ins: list[_Value]) -> list[_Value]:
    (out,) = eqn.outvars
    deps = np.zeros((_size(out.aval), walk.n_in), dtype=bool)
    for var, v in zip(eqn.invars, ins, strict=True):
        deps |= v.deps[_broadcast(var.aval, out.aval)]
    return [_Value(deps)]


def _zero_derivative(walk: _Walk, eqn, ins: list[_Value]) -> list[_Value]:
    return [_Value(walk.empty(o.aval)) for o in eqn.outvars]


def _mul(walk: _Walk, eqn, ins: list[_Value]) -> list[_Value]:
    """A known zero factor makes the product's derivative zero there, whatever
    the other factor is."""
    (out,) = eqn.outvars
    a, b = ins
    ia, ib = (_broadcast(var.aval, out.aval) for var in eqn.invars)
    da, db = a.deps[ia], b.deps[ib]
    if a.known is not None:
        db = db & _nonzero(a.known, ia)
    if b.known is not None:
        da = da & _nonzero(b.known, ib)
    return [_Value(da | db)]


def _div(walk: _Walk, eqn, ins: list[_Value]) -> list[_Value]:
    """``x / y``: a known zero numerator makes the derivative with respect to
    ``y`` (``-x / y**2``) zero there."""
    (out,) = eqn.outvars
    x, y = ins
    ix, iy = (_broadcast(var.aval, out.aval) for var in eqn.invars)
    dx, dy = x.deps[ix], y.deps[iy]
    if x.known is not None:
        dy = dy & _nonzero(x.known, ix)
    return [_Value(dx | dy)]


def _integer_pow(walk: _Walk, eqn, ins: list[_Value]) -> list[_Value]:
    if eqn.params["y"] == 0:
        return _zero_derivative(walk, eqn, ins)
    return _elementwise(walk, eqn, ins)


def _select_n(walk: _Walk, eqn, ins: list[_Value]) -> list[_Value]:
    """``select_n(which, *cases)``: the selector has no derivative; a known
    selector picks its case per entry, an unknown one joins every case."""
    (out,) = eqn.outvars
    n = _size(out.aval)
    which, cases = ins[0], ins[1:]
    rows = [
        c.deps[_broadcast(var.aval, out.aval)] for var, c in zip(eqn.invars[1:], cases, strict=True)
    ]
    if which.known is None:
        deps = np.zeros((n, walk.n_in), dtype=bool)
        for r in rows:
            deps |= r
        return [_Value(deps)]
    pick = np.asarray(which.known).astype(int).reshape(-1)[_broadcast(eqn.invars[0].aval, out.aval)]
    return [_Value(np.stack([rows[int(k)][i] for i, k in enumerate(pick)]))]


def _movement(walk: _Walk, eqn, ins: list[_Value]) -> list[_Value]:
    """Apply the primitive to arrays of positions: each output entry names the
    operand entry it copies (0 for none, e.g. padding or an out-of-bounds fill)."""
    name = eqn.primitive.name
    index_ops = set(_INDEX_OPERANDS.get(name, lambda n: ())(len(ins)))
    if any(ins[i].known is None for i in index_ops):
        return walk.dense(eqn.outvars, ins, f"{name} (unknown indices)")
    offset = 1
    position_args, sources = [], [np.zeros((1, walk.n_in), dtype=bool)]
    for i, (var, val) in enumerate(zip(eqn.invars, ins, strict=True)):
        if i in index_ops:
            position_args.append(np.asarray(val.known))
            continue
        size = _size(var.aval)
        position_args.append((np.arange(size, dtype=np.int64) + offset).reshape(var.aval.shape))
        sources.append(val.deps)
        offset += size
    params = dict(eqn.params)
    if name == "gather":
        params["fill_value"] = 0
    outs = numpy_bind(name, position_args, params)
    if outs is None:
        try:
            out = eqn.primitive.bind(*map(jnp.asarray, position_args), **params)
        except (TypeError, ValueError) as exc:  # a primitive that will not take integer positions
            return walk.dense(eqn.outvars, ins, f"{name} ({type(exc).__name__})")
        outs = out if eqn.primitive.multiple_results else [out]
    table = np.concatenate(sources, axis=0)
    return [_Value(table[np.asarray(o).reshape(-1)]) for o in outs]


def _reduce(walk: _Walk, eqn, ins: list[_Value]) -> list[_Value]:
    """An output entry depends on every operand entry reduced into it."""
    (var,), (val,) = eqn.invars, ins
    deps = val.deps.reshape(*var.aval.shape, walk.n_in).any(axis=tuple(eqn.params["axes"]))
    return [_Value(deps.reshape(-1, walk.n_in))]


def _cumulative(walk: _Walk, eqn, ins: list[_Value]) -> list[_Value]:
    """An output entry depends on the operand entries up to it along the axis."""
    (var,), (val,) = eqn.invars, ins
    axis, reverse = eqn.params["axis"], eqn.params["reverse"]
    deps = val.deps.reshape(*var.aval.shape, walk.n_in)
    if reverse:
        deps = np.flip(deps, axis)
    deps = np.logical_or.accumulate(deps, axis=axis)
    if reverse:
        deps = np.flip(deps, axis)
    return [_Value(deps.reshape(-1, walk.n_in))]


def _scatter(walk: _Walk, eqn, ins: list[_Value]) -> list[_Value]:
    """Every scatter, as a scatter-add: an entry depends on the operand entry and
    every update sent to it (an overwritten operand entry is kept, which is safe)."""
    operand, indices, updates = ins
    name = eqn.primitive.name
    if indices.known is None:
        return walk.dense(eqn.outvars, ins, f"{name} (unknown indices)")
    targets = scatter_targets(
        eqn.invars[0].aval.shape, indices.known, eqn.invars[2].aval.shape, eqn.params
    )
    if targets is None:
        return walk.dense(eqn.outvars, ins, f"{name} ({eqn.params['mode']})")
    deps = operand.deps.copy()
    kept = targets >= 0
    np.logical_or.at(deps, targets[kept], updates.deps[kept])
    return [_Value(deps)]


def _dot_general(walk: _Walk, eqn, ins: list[_Value]) -> list[_Value]:
    """``a . b``: an output entry depends on the ``a`` entries it contracts with
    a possibly nonzero ``b`` entry, and the other way round."""
    a, b = ins
    av, bv = (v.aval for v in eqn.invars)
    sub_a, sub_b, sub_out = _dot_subscripts(av.ndim, bv.ndim, eqn.params["dimension_numbers"])

    def support(val: _Value, aval) -> np.ndarray:
        if val.known is None:
            return np.ones(aval.shape)
        return (np.asarray(val.known) != 0).astype(float)

    def columns(val: _Value, aval) -> np.ndarray:
        return val.deps.reshape(*aval.shape, walk.n_in).astype(float)

    # "z" indexes the traced input entries; the operand letters stop before it.
    out = np.einsum(f"{sub_a}z,{sub_b}->{sub_out}z", columns(a, av), support(b, bv))
    out += np.einsum(f"{sub_a},{sub_b}z->{sub_out}z", support(a, av), columns(b, bv))
    (o,) = eqn.outvars
    return [_Value(out.reshape(_size(o.aval), walk.n_in) > 0)]


def _dot_subscripts(a_ndim: int, b_ndim: int, dimension_numbers) -> tuple[str, str, str]:
    """``einsum`` subscripts of a ``dot_general``: a contracted or batch pair
    shares a letter, and the output is the batch, then ``a``'s free, then
    ``b``'s free dimensions."""
    (a_contract, b_contract), (a_batch, b_batch) = dimension_numbers
    letters = iter("abcdefghijklmnopqrstuvwxy")
    sub_a = [next(letters) for _ in range(a_ndim)]
    sub_b = [next(letters) for _ in range(b_ndim)]
    for i, j in zip(
        list(a_contract) + list(a_batch), list(b_contract) + list(b_batch), strict=True
    ):
        sub_b[j] = sub_a[i]
    shared = set(a_contract) | set(a_batch)
    free_a = [sub_a[i] for i in range(a_ndim) if i not in shared]
    free_b = [sub_b[j] for j in range(b_ndim) if j not in set(b_contract) | set(b_batch)]
    out = [sub_a[i] for i in a_batch] + free_a + free_b
    return "".join(sub_a), "".join(sub_b), "".join(out)


def _call(walk: _Walk, eqn, ins: list[_Value]) -> list[_Value]:
    closed = next(
        (eqn.params[k] for k in ("jaxpr", "call_jaxpr", "fun_jaxpr") if k in eqn.params), None
    )
    if closed is None:
        return walk.dense(eqn.outvars, ins, eqn.primitive.name)
    return _closed(walk, closed, ins)


def _open(jaxpr) -> tuple[Any, list]:
    """A sub-jaxpr parameter's open jaxpr and its constants: call primitives
    carry a ``ClosedJaxpr`` (with constants) or a bare ``Jaxpr`` (none)."""
    closed_type = jex_core.ClosedJaxpr  # pyright: ignore[reportPrivateImportUsage] -- public, but re-exported without "as" form
    if isinstance(jaxpr, closed_type):
        return jaxpr.jaxpr, list(jaxpr.consts)
    return jaxpr, []


def _closed(walk: _Walk, closed, ins: list[_Value]) -> list[_Value]:
    inner, constants = _open(closed)
    consts = [
        _Value(np.zeros((int(np.size(c)), walk.n_in), dtype=bool), np.asarray(c)) for c in constants
    ]
    return walk.jaxpr(inner, consts, ins)


def _cond(walk: _Walk, eqn, ins: list[_Value]) -> list[_Value]:
    """Either branch may run, so every output joins its branches."""
    operands = ins[1:]
    outs: list[_Value] | None = None
    for branch in eqn.params["branches"]:
        got = _closed(walk, branch, operands)
        outs = (
            got
            if outs is None
            else [_Value(x.deps | y.deps) for x, y in zip(outs, got, strict=True)]
        )
    assert outs is not None, "a cond has at least one branch"
    return [_Value(v.deps) for v in outs]


def _fixed_point(step: Callable[[list[np.ndarray]], list[np.ndarray]], carry: list[np.ndarray]):
    """Grow the carry's dependency rows until one more step adds nothing; each
    step only adds entries, so this ends."""
    while True:
        new = [c | s for c, s in zip(carry, step(carry), strict=True)]
        if all(np.array_equal(c, n) for c, n in zip(carry, new, strict=True)):
            return carry
        carry = new


def _while(walk: _Walk, eqn, ins: list[_Value]) -> list[_Value]:
    p = eqn.params
    nc, nb = p["cond_nconsts"], p["body_nconsts"]
    body_consts, init = ins[nc : nc + nb], ins[nc + nb :]

    def step(carry):
        return [
            v.deps for v in _closed(walk, p["body_jaxpr"], body_consts + [_Value(c) for c in carry])
        ]

    return [_Value(d) for d in _fixed_point(step, [v.deps for v in init])]


def _scan_counts(params) -> tuple[int, int]:
    """The number of constant and carry operands of a ``scan``: the leaf counts
    of the first two parts of its ``ft_in`` tree (constants, carry, scanned
    inputs)."""
    consts, carry, _ = params["ft_in"].unpack()
    return len(list(consts.vals)), len(list(carry.vals))


def _scan(walk: _Walk, eqn, ins: list[_Value]) -> list[_Value]:
    """Each iteration reads one slice of ``xs``; a slice is taken to depend on
    the union of all of them, and every ``ys`` slice on the union of the
    iterations, which is safe and exact for the carry's reach."""
    p = eqn.params
    n_consts, n_carry = _scan_counts(p)
    length = p["length"]
    consts, init, xs = ins[:n_consts], ins[n_consts : n_consts + n_carry], ins[n_consts + n_carry :]
    body = p["jaxpr"]
    inner, _ = _open(body)
    x_avals = [v.aval for v in inner.invars[n_consts + n_carry :]]
    x_slices = [
        _Value(np.tile(x.deps.any(axis=0), (_size(a), 1))) for x, a in zip(xs, x_avals, strict=True)
    ]
    ys_union: list[np.ndarray] = []

    def step(carry):
        outs = _closed(walk, body, consts + [_Value(c) for c in carry] + x_slices)
        ys = [o.deps for o in outs[n_carry:]]
        if not ys_union:
            ys_union.extend(ys)
        else:
            for k, y in enumerate(ys):
                ys_union[k] |= y
        return [o.deps for o in outs[:n_carry]]

    carry = _fixed_point(step, [v.deps for v in init])
    step(carry)  # the ys of the final carry
    ys = [np.tile(y, (length, 1)) for y in ys_union]
    return [_Value(c) for c in carry] + [_Value(y) for y in ys]


_HANDLERS: dict[str, Callable] = {
    "mul": _mul,
    "div": _div,
    "integer_pow": _integer_pow,
    "select_n": _select_n,
    "dot_general": _dot_general,
    "cond": _cond,
    "while": _while,
    "scan": _scan,
}
_GROUP_HANDLERS: tuple[tuple[frozenset, Callable], ...] = (
    (_ELEMENTWISE, _elementwise),
    (_ZERO_DERIVATIVE, _zero_derivative),
    (_MOVEMENT, _movement),
    (_REDUCTIONS, _reduce),
    (_CUMULATIVE, _cumulative),
    (_SCATTERS, _scatter),
    (_CALLS, _call),
)


# --- small helpers -------------------------------------------------------------


def _size(aval) -> int:
    return int(np.prod(aval.shape, dtype=int)) if aval.shape else 1


def _differentiable(aval) -> bool:
    return jnp.issubdtype(aval.dtype, jnp.inexact)


def _broadcast(aval, out_aval) -> np.ndarray:
    """For each entry of an element-wise output, the operand entry it reads.

    Element-wise primitives broadcast like NumPy: a scalar reaches every entry,
    and (from JAX 0.12) a dimension of size one is repeated along the output's,
    so a ``(3, 1)`` operand of a ``(3, 2)`` product feeds both entries of its
    row."""
    positions = np.arange(_size(aval)).reshape(aval.shape)
    return np.broadcast_to(positions, out_aval.shape).reshape(-1)


def _nonzero(known: np.ndarray, entries: np.ndarray) -> np.ndarray:
    """``(n, 1)`` mask: whether the known operand entry each output entry reads
    is nonzero."""
    return (np.asarray(known).reshape(-1)[entries] != 0)[:, None]


def _evaluate(eqn, values: list) -> list | None:
    """The outputs of an equation whose operands are all trace-time constants,
    or ``None`` if the primitive cannot be evaluated on them here. NumPy
    evaluates the common primitives (binding one compiles it for each new shape);
    the rest are bound."""
    outs = numpy_bind(eqn.primitive.name, values, eqn.params)
    if outs is not None:
        return [
            np.asarray(o, dtype=var.aval.dtype).reshape(var.aval.shape)
            for o, var in zip(outs, eqn.outvars, strict=True)
        ]
    try:
        out = eqn.primitive.bind(*[jnp.asarray(v) for v in values], **eqn.params)
    except (TypeError, ValueError, NotImplementedError):
        return None
    outs = out if eqn.primitive.multiple_results else [out]
    return [np.asarray(o) for o in outs]


def jacobian_pattern(fn: Callable[..., Any], *args: Any, wrt: int = 0) -> JacobianPattern:
    """The structural Jacobian pattern of ``fn`` with respect to ``args[wrt]``.

    The pattern holds for every value of every argument: only the arguments'
    shapes, dtypes and pytree structure, and the constants inside ``fn``, shape
    it. Python control flow in ``fn`` is resolved at trace time, as ``jax.jit``
    resolves it.

    Parameters
    ----------
    fn : callable
        A JAX-traceable function of ``args``.
    *args
        Example arguments (any values of the right shapes and dtypes; pytrees
        allowed).
    wrt : int
        Which argument the pattern is taken with respect to (default 0).

    Returns
    -------
    JacobianPattern
        The ``(n_outputs, n_inputs)`` pattern, outputs being ``fn``'s output
        leaves flattened and concatenated and inputs ``args[wrt]``'s leaves
        flattened and concatenated, and the primitives that fell back to the
        conservative pattern.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> def f(x):
    ...     return jnp.stack([x[0] * x[1], jnp.where(x[2] > 0, x[2], 0.0)])
    >>> jacobian_pattern(f, jnp.ones(3)).pattern.astype(int)
    array([[1, 1, 0],
           [0, 0, 1]])
    """
    closed = jax.make_jaxpr(fn)(*args)
    before = len(jax.tree_util.tree_leaves(args[:wrt]))
    n_target = len(jax.tree_util.tree_leaves(args[wrt]))
    leaves = jax.tree_util.tree_leaves(args)
    n_in = sum(int(np.size(leaf)) for leaf in leaves[before : before + n_target])
    walk = _Walk(n_in)
    arg_values, position = [], 0
    for k, leaf in enumerate(leaves):
        size = int(np.size(leaf))
        deps = np.zeros((size, n_in), dtype=bool)
        if before <= k < before + n_target:
            deps[np.arange(size), position + np.arange(size)] = True
            position += size
        arg_values.append(_Value(deps))
    outs = _closed(walk, closed, arg_values)
    pattern = np.concatenate([v.deps for v in outs], axis=0) if outs else np.zeros((0, n_in), bool)
    return JacobianPattern(pattern=pattern, fallbacks=frozenset(walk.fallbacks))
