"""NumPy evaluation of ``jax.lax`` primitives (``aquakin.core.jaxpr_numpy``).

Every rule is checked against binding the primitive itself: each function below
is traced, and each of its equations is evaluated both ways on the same
concrete operands. The outputs must be equal, value and shape, and every rule
the module lists must be met by some case, so a new rule cannot go untested.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.extend import core as jex_core

from aquakin.core import jaxpr_numpy
from aquakin.core.jaxpr_numpy import numpy_bind, scatter_targets

X = jnp.arange(1.0, 7.0)
M = jnp.arange(12.0).reshape(3, 4)
NAN = jnp.array([1.0, jnp.nan, -jnp.inf, 0.0])


def _arith(x):
    y = jnp.maximum(x, 3.0) - jnp.minimum(-x, 2.0) * x / (x + 1.0)
    z = jnp.where(x > 2.0, jnp.floor(y), jnp.ceil(-y)) + jnp.abs(jnp.sign(x - 3.0))
    keep = (x <= 4.0) & ~(x >= 5.0) | (x == 2.0) | (x != 6.0) & (x < 1.5)
    return z * keep + lax.stop_gradient(x)


def _ints(x):
    i = jnp.arange(6, dtype=jnp.int32) * 3 - 7
    j = (i & 5) | (~i) + (i > 0).astype(jnp.int32)
    return x * j.astype(x.dtype) + jnp.isfinite(x / (x - 3.0))


def _select(x):
    which = jnp.array([0, 1, 2, 2, 1, 0], dtype=jnp.int32)
    return lax.select_n(which, x, -x, 2.0 * x)


def _movement(x):
    m = x.reshape(2, 3)
    b = jnp.broadcast_to(m[:, :1], (4, 2, 3)).transpose(2, 0, 1)
    s = lax.slice(m, (0, 0), (2, 3), (1, 2))
    p = lax.pad(x, 0.1, [(2, -1, 1)])
    c = jnp.concatenate([jnp.flip(b, (0, 2)).reshape(-1), s.reshape(-1), p, jnp.squeeze(m[:1])])
    parts = jnp.split(x, [2, 5])
    return jnp.concatenate([c, parts[0] * parts[2][0], jnp.ravel(jnp.arange(3.0)[None, :] + m)])


def _dynamic(x):
    start = jnp.array(4)  # past the end: clamped
    window = lax.dynamic_slice(x, (start,), (3,))
    return lax.dynamic_update_slice(x, window * 2.0, (jnp.array(-2),))


def _gathers(m):
    rows = jnp.array([2, -1, 0, 5])
    cols = jnp.array([[0, 3], [1, 1]])
    clipped = jnp.take(m, rows, axis=0, mode="clip")
    filled = jnp.take(m, rows, axis=0, mode="fill", fill_value=-9.0)
    nan_filled = m.at[rows, 1].get(mode="fill")
    picked = m[cols, jnp.array([1, 2])]
    per_row = jax.vmap(lambda r, i: r[i])(m, jnp.array([3, 0, 2]))
    return [clipped, filled, nan_filled, picked, per_row, m[1:, ::2]]


CASES = [
    (_arith, X),
    (_arith, NAN),
    (_ints, X),
    (_select, X),
    (_movement, X),
    (_dynamic, X),
    (_gathers, M),
    (lambda x: jnp.cumsum(x) * jnp.arange(6) + x.astype(bool), X),
]


def _equations(fn, x):
    """Every equation of ``fn``'s jaxpr (nested calls included) with its
    concrete operand values at ``x``."""
    closed = jax.make_jaxpr(fn)(x)
    met = []

    def walk(jaxpr, consts, args):
        env = dict(zip(jaxpr.constvars, consts, strict=True))
        env.update(zip(jaxpr.invars, args, strict=True))

        def read(v):
            return v.val if isinstance(v, jex_core.Literal) else env[v]

        for eqn in jaxpr.eqns:
            values = [read(v) for v in eqn.invars]
            inner = eqn.params.get("jaxpr")
            if inner is not None and eqn.primitive.name in ("pjit", "jit"):
                outs = walk(inner.jaxpr, inner.consts, values)
            else:
                met.append((eqn, values))
                out = eqn.primitive.bind(*values, **eqn.params)
                outs = out if eqn.primitive.multiple_results else [out]
            env.update(zip(eqn.outvars, outs, strict=True))
        return [read(v) for v in jaxpr.outvars]

    walk(closed.jaxpr, closed.consts, [x])
    return met


@pytest.mark.parametrize("case", range(len(CASES)))
def test_each_rule_gives_what_binding_the_primitive_gives(case):
    fn, x = CASES[case]
    for eqn, values in _equations(fn, x):
        mine = numpy_bind(eqn.primitive.name, values, eqn.params)
        if mine is None:
            continue
        out = eqn.primitive.bind(*values, **eqn.params)
        outs = out if eqn.primitive.multiple_results else [out]
        assert len(mine) == len(outs), eqn
        for got, want, var in zip(mine, outs, eqn.outvars, strict=True):
            got = np.asarray(got, dtype=var.aval.dtype)
            np.testing.assert_array_equal(got, np.asarray(want), err_msg=str(eqn))


def test_every_rule_is_met_by_a_case():
    met = {eqn.primitive.name for fn, x in CASES for eqn, _ in _equations(fn, x)}
    listed = set(jaxpr_numpy._BINARY) | set(jaxpr_numpy._UNARY) | set(jaxpr_numpy._RULES)
    # Aliases of rules met under their other name.
    listed -= {"add_any", "copy", "copy_p"}
    assert listed <= met, f"no case meets {sorted(listed - met)}"


@pytest.mark.parametrize(
    ("name", "args", "params"),
    [
        ("convert_element_type", [np.array([1.5, np.nan])], {"new_dtype": np.int64}),
        ("div", [np.array([7, -7]), np.array([2, 2])], {}),
        ("exp", [np.array([1.0])], {}),
        ("reshape", [np.ones(4)], {"new_sizes": (2, 2), "dimensions": (0,)}),
        (
            "broadcast_in_dim",
            [np.ones(2), np.array(3)],
            {"shape": (2,), "broadcast_dimensions": (0,)},
        ),
    ],
)
def test_a_primitive_numpy_would_not_reproduce_is_left_to_binding(name, args, params):
    """Float-to-integer casts, integer division and transcendentals differ in
    XLA; a parameter a rule does not read is not guessed at."""
    assert numpy_bind(name, args, params) is None


def test_a_gather_mode_without_a_rule_is_left_to_binding():
    dn = lax.GatherDimensionNumbers(offset_dims=(), collapsed_slice_dims=(0,), start_index_map=(0,))
    params = {"dimension_numbers": dn, "slice_sizes": (1,), "mode": lax.GatherScatterMode.ONE_HOT}
    assert numpy_bind("gather", [np.arange(3.0), np.array([[1]])], params) is None


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.int32, jnp.uint8, jnp.bool_])
def test_an_out_of_bounds_gather_fills_with_the_default_of_its_dtype(dtype):
    """Without a ``fill_value``: NaN, the smallest signed or largest unsigned
    integer, or true."""
    operand = jnp.arange(4).astype(dtype)
    dn = lax.GatherDimensionNumbers(offset_dims=(), collapsed_slice_dims=(0,), start_index_map=(0,))
    indices = jnp.array([[1], [9], [-1]])
    mode = lax.GatherScatterMode.FILL_OR_DROP
    params = {"dimension_numbers": dn, "slice_sizes": (1,), "mode": mode, "fill_value": None}
    (mine,) = numpy_bind("gather", [operand, indices], params)
    want = lax.gather(operand, indices, dn, (1,), mode=mode)
    np.testing.assert_array_equal(np.asarray(mine, dtype=want.dtype), np.asarray(want))


def test_a_one_hot_scatter_has_no_targets_here():
    dn = lax.ScatterDimensionNumbers(
        update_window_dims=(), inserted_window_dims=(0,), scatter_dims_to_operand_dims=(0,)
    )
    params = {"dimension_numbers": dn, "mode": lax.GatherScatterMode.ONE_HOT}
    assert scatter_targets((3,), np.array([[1]]), (1,), params) is None


def _scatter_eqn(fn, x):
    """The one scatter equation of ``fn`` and its operand values at ``x``."""
    (found,) = [(e, v) for e, v in _equations(fn, x) if e.primitive.name.startswith("scatter")]
    return found


@pytest.mark.parametrize(
    "case",
    [
        ("drop", lambda m: m.at[jnp.array([2, 7, -1, 0])].add(1.0)),
        ("clip", lambda m: m.at[jnp.array([2, 7, -9, 0])].add(1.0, mode="clip")),
        ("promise", lambda m: m.at[jnp.array([2, 7, -9])].add(1.0, mode="promise_in_bounds")),
        ("entries", lambda m: m.at[jnp.array([0, 2, 1]), jnp.array([3, 0, 3])].set(1.0)),
        ("window", lambda m: m.at[1:, 1:3].mul(2.0)),
        ("batched", lambda m: jax.vmap(lambda r, i: r.at[i].add(1.0))(m, jnp.array([3, 0, 1]))),
    ],
    ids=lambda c: c[0],
)
def test_scatter_targets_are_where_a_scatter_sends_each_update(case):
    """Scatter each update alone, as a one-hot ``scatter_add`` of the same
    dimension numbers, and see which operand entry it changes (none when the
    scatter drops it). An index promised in bounds that is not may be dropped
    or clamped; the target is the clamped entry, so it names any entry the
    update can reach."""
    mode, fn = case
    eqn, values = _scatter_eqn(fn, M)
    operand, _, updates = (v.aval for v in eqn.invars)
    idx = np.asarray(values[1])
    p = eqn.params
    targets = scatter_targets(operand.shape, idx, updates.shape, p)
    assert targets is not None
    for k in range(updates.size):
        one = np.zeros(updates.size)
        one[k] = 1.0
        out = lax.scatter_add(
            jnp.zeros(operand.shape), jnp.asarray(idx), jnp.asarray(one.reshape(updates.shape)),
            p["dimension_numbers"], mode=p["mode"],
        )  # fmt: skip
        hit = np.flatnonzero(np.asarray(out).reshape(-1)).tolist()
        if mode == "promise":
            assert targets[k] >= 0 and set(hit) <= {targets[k]}, k
        else:
            assert hit == ([] if targets[k] < 0 else [targets[k]]), k
