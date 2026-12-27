"""The structural Jacobian tracer (``aquakin.core.jacobian_pattern``).

Each rule is checked against a pattern written out by hand from the function's
definition, and every case also against forward-mode AD at random inputs: the
traced pattern must contain every entry AD finds (it may never miss one), and
for these functions it must equal the hand pattern exactly (it must not be
needlessly coarse).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.core.jacobian_pattern import jacobian_pattern


def _covers_ad(fn, x, n_draws=6, seed=0):
    """Every entry forward-mode AD finds at random inputs is in the trace."""
    traced = jacobian_pattern(fn, x).pattern
    rng = np.random.default_rng(seed)
    for _ in range(n_draws):
        xr = jnp.asarray(rng.uniform(-2.0, 2.0, np.shape(x)))
        J = np.asarray(jax.jacfwd(lambda v: jnp.ravel(fn(v)))(xr)).reshape(traced.shape)
        missed = (J != 0) & ~traced
        assert not missed.any(), f"the trace misses AD entries at {np.argwhere(missed).tolist()}"
    return traced


def _expect(fn, x, rows):
    """The traced pattern is ``rows`` (a list of lists of input indices per
    output entry), and covers AD."""
    traced = _covers_ad(fn, x)
    expected = np.zeros_like(traced)
    for i, cols in enumerate(rows):
        expected[i, cols] = True
    np.testing.assert_array_equal(traced, expected)
    assert jacobian_pattern(fn, x).fallbacks == frozenset()


X4 = jnp.arange(1.0, 5.0)


def test_element_wise_operations_keep_each_entry_to_its_own_inputs():
    _expect(lambda x: jnp.exp(x) * 2.0 + jnp.sin(x), X4, [[0], [1], [2], [3]])


def test_a_scalar_operand_reaches_every_entry():
    _expect(lambda x: x[1:] * x[0], X4, [[1, 0], [2, 0], [3, 0]])


def test_data_movement_follows_the_entry_it_copies():
    """Reverse, slice, concatenate, pad and a reshape round trip."""
    def f(x):
        y = jnp.concatenate([x[::-1][:2], jnp.pad(x[2:3], (1, 0))])
        return y.reshape(2, 2).T.reshape(-1)

    # y = [x3, x2, 0, x2]; reshape (2,2) = [[x3, x2], [0, x2]]; T = [[x3, 0], [x2, x2]]
    _expect(f, X4, [[3], [], [2], [2]])


def test_a_gather_with_known_indices_reads_only_those_entries():
    idx = jnp.array([3, 0, 3])
    _expect(lambda x: x[idx] * 2.0, X4, [[3], [0], [3]])


def test_a_gather_with_unknown_indices_reads_every_entry_and_says_so():
    """An index computed from the input itself can be any entry: the
    conservative pattern, recorded."""
    def f(x):
        return x[jnp.argmax(x)] * jnp.ones(2)

    res = jacobian_pattern(f, X4)
    assert res.pattern.all()
    assert res.fallbacks, "an unresolved gather is reported"
    _covers_ad(f, X4)


def test_comparisons_and_selectors_carry_no_derivative():
    """``where`` joins its two values but not its condition; ``floor`` and an
    integer index have zero derivative."""
    def f(x):
        return jnp.stack([
            jnp.where(x[0] > x[1], x[2], x[3]),
            jnp.floor(x[0]) + x[1],
            jnp.searchsorted(jnp.array([0.0, 1.0, 2.0]), x[2]).astype(x.dtype),
        ])

    _expect(f, X4, [[2, 3], [1], []])


def test_a_known_zero_factor_drops_the_other_factor():
    """A constant mask multiplies some entries by zero: their derivative is
    zero whatever the input, so they depend on nothing."""
    mask = jnp.array([1.0, 0.0, 1.0, 0.0])
    _expect(lambda x: x * mask + x[0] * mask, X4, [[0], [], [2, 0], []])


def test_an_operand_with_a_size_one_dimension_reaches_its_whole_row():
    """``(3, 2) * (3, 1)``: each entry of the column factor feeds both entries
    of its row, and its known zero drops that row's other factor."""
    col = jnp.array([[2.0], [0.0], [3.0]])

    def f(x):
        m = jnp.stack([x[:3], x[3:]], axis=1)  # (3, 2): m[i] = [x_i, x_(i+3)]
        return (m * col + m[:, :1] * x[2]).reshape(-1)

    x6 = jnp.arange(1.0, 7.0)
    # row i of m*col reads x_i and x_(i+3) unless col[i] == 0; m[:, :1] * x2 adds x_i and x_2
    _expect(f, x6, [[0, 2], [3, 0, 2], [1, 2], [1, 2], [2], [5, 2]])


def test_a_known_zero_numerator_drops_the_denominator():
    num = jnp.array([1.0, 0.0])
    _expect(lambda x: num / x[:2] + x[2:], X4, [[0, 2], [3]])


def test_a_zero_power_is_constant():
    _expect(lambda x: x**0 + x[0] ** 2, X4, [[0], [0], [0], [0]])


def test_sums_and_cumulative_sums_join_what_they_combine():
    def f(x):
        m = x.reshape(2, 2)
        return jnp.concatenate([jnp.sum(m, axis=0), jnp.max(m, axis=1), jnp.cumsum(x)[:2]])

    # columns sum: [x0+x2, x1+x3]; row max: [x0|x1, x2|x3]; cumsum[:2]: [x0, x0+x1]
    _expect(f, X4, [[0, 2], [1, 3], [0, 1], [2, 3], [0], [0, 1]])


def test_a_reverse_cumulative_sum_joins_the_entries_after_it():
    _expect(lambda x: jax.lax.cumsum(x, reverse=True), X4, [[0, 1, 2, 3], [1, 2, 3], [2, 3], [3]])


def test_a_batched_product_puts_the_batch_dimensions_first():
    """``out[b, f] = a[f, b] * w[b]``: the output is ordered batch, then free,
    whichever operand dimension the batch is; ``w[1] = 0`` drops batch 1."""
    w = jnp.array([1.0, 0.0])

    def f(x):
        return jax.lax.dot_general(x.reshape(2, 2), w, (((), ()), ((1,), (0,))))

    # a = [[x0, x1], [x2, x3]] (f, b): out[0, :] = [x0, x2] * w0, out[1, :] = 0
    _expect(f, X4, [[0], [2], [], []])


def test_a_matrix_product_skips_known_zero_entries():
    """``A @ x`` with a constant ``A``: an output depends on the entries its row
    of ``A`` does not zero."""
    A = jnp.array([[1.0, 0.0, 0.0, 2.0], [0.0, 0.0, 3.0, 0.0]])
    _expect(lambda x: A @ x, X4, [[0, 3], [2]])


def test_a_product_of_two_inputs_reads_both():
    _expect(lambda x: x[:2] @ x[2:].reshape(2, 1).repeat(2, axis=1), X4, [[0, 1, 2, 3]] * 2)


def test_a_scatter_with_known_indices_adds_to_its_targets():
    idx = jnp.array([2, 0])
    _expect(lambda x: jnp.zeros(3).at[idx].add(x[:2]) + x[3], X4, [[1, 3], [3], [0, 3]])


def test_a_cond_joins_its_branches():
    def f(x):
        return jax.lax.cond(x[0] > 0, lambda v: v[1] * 2.0, lambda v: v[2] + 1.0, x) * jnp.ones(1)

    _expect(f, X4, [[1, 2]])


def test_a_loop_reaches_what_its_carry_reaches():
    """Each pass shifts the carry by one, so after enough passes the last entry
    has gathered every input; a ``fori_loop`` (a ``while``) and a ``scan`` agree."""
    def body(_, c):
        return c + jnp.roll(c, 1)

    def loop(x):
        return jax.lax.fori_loop(0, jnp.asarray(3), body, x)

    def scanned(x):
        return jax.lax.scan(lambda c, _: (body(0, c), None), x, None, length=3)[0]

    full = [[0, 1, 2, 3]] * 4
    _expect(loop, X4, full)
    _expect(scanned, X4, full)


def test_a_scatter_with_unknown_indices_reaches_every_target_and_says_so():
    def f(x):
        return jnp.zeros(3).at[jnp.argmax(x[:3])].add(x[3])

    res = jacobian_pattern(f, X4)
    assert res.pattern[:, 3].all()
    assert res.fallbacks, "an unresolved scatter is reported"
    _covers_ad(f, X4)


def test_a_one_hot_scatter_reaches_every_entry_and_says_so():
    """No rule resolves a ``ONE_HOT`` scatter's targets: it gets the
    conservative pattern, reported as a fallback."""
    dn = jax.lax.ScatterDimensionNumbers(
        update_window_dims=(), inserted_window_dims=(0,), scatter_dims_to_operand_dims=(0,)
    )
    mode = jax.lax.GatherScatterMode.ONE_HOT

    def f(x):
        return jax.lax.scatter_add(jnp.zeros(3), jnp.array([[2], [0]]), x[:2], dn, mode=mode)

    res = jacobian_pattern(f, X4)
    np.testing.assert_array_equal(res.pattern, np.tile([True, True, False, False], (3, 1)))
    assert res.fallbacks == {"scatter-add (GatherScatterMode.ONE_HOT)"}


def test_a_scan_joins_what_every_step_emits():
    """Each step's emitted value is the carry before the step; the trace gives
    every emitted slice the union over the steps, which covers AD."""
    def f(x):
        def step(c, _):
            return c + jnp.roll(c, 1), c

        last, ys = jax.lax.scan(step, x, None, length=3)
        return jnp.concatenate([last, ys.reshape(-1)])

    traced = _covers_ad(f, X4)
    assert traced[4:].all()
    assert jacobian_pattern(f, X4).fallbacks == frozenset()


def test_a_constant_operation_that_cannot_run_eagerly_stays_unknown():
    """An operation on trace-time constants is evaluated to learn its value;
    one that cannot run eagerly keeps an unknown value, so a product with it
    keeps the other factor's dependencies."""
    from jax.extend.core import Primitive

    opaque = Primitive("opaque_constant_op")
    opaque.def_abstract_eval(lambda a: a)

    def no_eager(a):
        raise NotImplementedError("opaque_constant_op has no eager rule")

    opaque.def_impl(no_eager)
    res = jacobian_pattern(lambda x: opaque.bind(jnp.zeros(4)) * x, X4)
    np.testing.assert_array_equal(res.pattern, np.eye(4, dtype=bool))
    assert res.fallbacks == frozenset(), "a constant reads no input: nothing to report"


def test_a_guard_that_is_not_tripped_does_not_raise():
    """The trace takes both sides of the guard's branch; the raising side has only
    constants, and evaluating those ran the error."""
    def guarded(x):
        x = eqx.error_if(x, jnp.any(x < -1e3), "below the guard")
        return jnp.stack([x[0] * x[1], 0.9 * x[2]])

    _expect(guarded, jnp.ones(3), [[0, 1], [2]])


def test_a_host_function_is_not_run_by_the_trace():
    calls = []

    def lookup(v):
        calls.append(v)
        return np.asarray(v) * 2.0

    def fn(x):
        table = jax.pure_callback(lookup, jax.ShapeDtypeStruct((), x.dtype), jnp.asarray(3.0))
        jax.debug.callback(lookup, jnp.asarray(1.0))
        return x * table

    assert np.array_equal(jacobian_pattern(fn, jnp.ones(2)).pattern, np.eye(2, dtype=bool))
    assert not calls


def test_a_jitted_inner_function_is_traced_through():
    inner = jax.jit(lambda v: v[0] * v[1])
    _expect(lambda x: jnp.stack([inner(x), x[3]]), X4, [[0, 1], [3]])


def test_a_checkpointed_function_is_traced_through():
    inner = jax.checkpoint(lambda v: v[0] * v[1])
    _expect(lambda x: jnp.stack([inner(x), x[3]]), X4, [[0, 1], [3]])


def test_a_custom_derivative_is_traced_through_its_function():
    @jax.custom_jvp
    def safe_sqrt(v):
        return jnp.sqrt(jnp.maximum(v, 0.0))

    @safe_sqrt.defjvp
    def _jvp(primals, tangents):
        (v,), (dv,) = primals, tangents
        return safe_sqrt(v), dv / (2.0 * jnp.sqrt(jnp.maximum(v, 1e-12)))

    _expect(lambda x: safe_sqrt(x[:2]) + x[3], X4, [[0, 3], [1, 3]])


def test_a_primitive_without_a_rule_gets_every_input_and_is_reported():
    def f(x):
        m = jnp.outer(x[:2], x[:2]) + jnp.eye(2) * 10.0
        return jnp.linalg.cholesky(m)[1, 1] * jnp.ones(1) + x[3]

    res = jacobian_pattern(f, X4)
    assert res.pattern[0, [0, 1, 3]].all()
    assert any("cholesky" in name for name in res.fallbacks)
    _covers_ad(f, X4)


def test_the_pattern_is_taken_with_respect_to_the_chosen_argument():
    """Other arguments are unknown inputs: they join no pattern but keep any
    entry they multiply possibly nonzero."""
    def f(x, w):
        return x * w[0] + w[1:3].sum()

    res = jacobian_pattern(f, X4, jnp.ones(3), wrt=1)
    np.testing.assert_array_equal(res.pattern, np.tile([True, True, True], (4, 1)))
    res = jacobian_pattern(f, X4, jnp.ones(3), wrt=0)
    np.testing.assert_array_equal(res.pattern, np.eye(4, dtype=bool))


@pytest.mark.parametrize("seed", range(4))
def test_random_compositions_never_miss_an_ad_entry(seed):
    """Random chains of the operations above, on random index sets: the trace
    always covers what AD finds."""
    rng = np.random.default_rng(seed)
    perm = jnp.asarray(rng.permutation(6))
    mask = jnp.asarray(rng.integers(0, 2, 6).astype(float))
    A = jnp.asarray(rng.integers(0, 2, (3, 6)).astype(float))

    def f(x):
        y = jnp.where(x[perm] > 0.5, jnp.exp(x) * mask, jnp.cumsum(x[::-1]))
        z = A @ y + jnp.max(y.reshape(3, 2), axis=1)
        return jnp.concatenate([z, jnp.zeros(2).at[jnp.array([1, 1])].add(y[:2])])

    _covers_ad(f, jnp.asarray(rng.uniform(-1, 1, 6)), n_draws=10, seed=seed)
