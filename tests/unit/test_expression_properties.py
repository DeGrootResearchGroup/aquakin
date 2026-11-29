"""Property-based tests: generated expressions through every path that must agree.

Example-based tests check only the inputs someone thought to write down. These
generate expressions with Hypothesis and assert, for each one, that the paths
which must give the same number do:

- the **rate language** (``core/parser.py``), the **time language**
  (``core/time_expr.py``) and **Python's own parser** read the same text the
  same way: they share the precedence of ``core/precedence.py``, which is
  documented as Python's (a sign binds looser than ``**``, ``**`` is
  right-associative, ``min`` / ``max`` fold left over extra arguments);
- the **vectorized rate kernel** (``core/vector_kernel.py``) reproduces the
  scalar per-reaction stack -- its values bit for bit, its derivatives to
  machine precision -- on generated multi-reaction models, where sub-expressions shared between
  reactions exercise the interning the shipped models may never hit.

Python's parser is the oracle for structure. Its arithmetic runs on the same
``jnp`` operations and guarded functions the languages call, so the comparison
is exact: any difference is a difference in how the text was read or compiled,
never in floating-point rounding. NaN and infinite results are kept (a negative
base under a fractional power, a logarithm at zero) and compared like any other
value, since the languages must agree there too.

The profiles are registered in ``tests/conftest.py``: the default one is
derandomized, so the fast gate runs the same examples every time;
``--hypothesis-profile=explore`` searches many more at random.
"""

from functools import reduce

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import example, given, reject, settings
from hypothesis import strategies as st

import aquakin
from aquakin import compile_model
from aquakin.core.kernels import safe_log, safe_sqrt
from aquakin.core.time_expr import compile_time_expression
from aquakin.schema.model_spec import ModelSpec

# --- generated expressions ----------------------------------------------
#
# An expression is drawn as a template over two placeholders, ``X`` (the one
# variable) and ``K`` (a parameter), each rendered per language: ``[A]`` / ``k``
# in a rate expression, ``t`` / the parameter's value in an expression of time.
# Neither letter occurs in a function name or a float literal, so a plain
# replacement is safe. Every template carries a twin for the Python oracle in
# which each literal is wrapped as a float64 array, so Python never folds a
# constant sub-expression with its own float arithmetic (whose ``**`` and
# division by zero behave differently from JAX's).

K_VALUE = 0.7

_literal = st.one_of(
    st.sampled_from([0.0, 0.5, 1.0, 2.0, 3.0]),
    st.floats(min_value=1e-3, max_value=1e3, allow_nan=False, allow_infinity=False),
).map(lambda v: (repr(v), f"_c({v!r})"))

_leaf = st.one_of(_literal, st.just(("X", "_x")), st.just(("K", f"_c({K_VALUE!r})")))


def _binary(pair):
    (a, a_py), op, (b, b_py) = pair
    return f"{a} {op} {b}", f"{a_py} {op} {b_py}"


def _call(pair):
    name, args = pair
    return f"{name}({', '.join(a for a, _ in args)})", f"{name}({', '.join(p for _, p in args)})"


def _extend(child):
    return st.one_of(
        st.tuples(child, st.sampled_from(["+", "-", "*", "/", "**"]), child).map(_binary),
        child.map(lambda e: (f"-{e[0]}", f"-{e[1]}")),
        child.map(lambda e: (f"({e[0]})", f"({e[1]})")),
        st.tuples(st.sampled_from(["exp", "log", "sqrt"]), st.lists(child, min_size=1, max_size=1)).map(_call),
        st.tuples(st.sampled_from(["min", "max"]), st.lists(child, min_size=2, max_size=3)).map(_call),
    )


#: Unparenthesized operators are left as drawn, so the text reaches the parsers
#: with every precedence and associativity question the grammar has to answer.
expressions = st.recursive(_leaf, _extend, max_leaves=10)

_variable = st.one_of(
    st.sampled_from([0.0, 1.0, -1.0, 0.5]),
    st.floats(min_value=-10.0, max_value=10.0, allow_nan=False),
)


def _fold(f):
    return lambda *args: reduce(f, args)


_PYTHON = {
    "_c": lambda v: jnp.asarray(v, dtype=jnp.float64),
    "exp": jnp.exp,
    "log": safe_log,
    "sqrt": safe_sqrt,
    "min": _fold(jnp.minimum),
    "max": _fold(jnp.maximum),
    "__builtins__": {},
}


def _python_value(py_text, x):
    """The oracle: Python parses the text; ``jnp`` does the arithmetic.

    ``eval`` is safe here: the text comes only from this file's strategies, and
    the namespace has no builtins.
    """
    return eval(py_text, {**_PYTHON, "_x": jnp.asarray(x, dtype=jnp.float64)})


def _model(rates, *, species=("A", "B"), parameters=None):
    """A model with one reaction per rate expression, each turning A into B."""
    parameters = parameters or {"k": K_VALUE}
    return compile_model(
        ModelSpec.model_validate(
            {
                "model": {"name": "generated", "version": "1", "description": "generated", "references": []},
                "species": [{"name": s, "units": "mol/L", "default_concentration": 1.0} for s in species],
                "conditions": [
                    {"name": "T", "default": 293.15},
                    {"name": "pH", "default": 7.2},
                ],
                "reactions": [
                    {
                        "name": f"r{i}",
                        "rate": rate,
                        "parameters": {name: {"value": value} for name, value in parameters.items()},
                        "stoichiometry": {species[0]: -1, species[1]: 1},
                    }
                    for i, rate in enumerate(rates)
                ],
            }
        )
    )


def _scalar_rates(net, C, params, condition_arrays):
    """The scalar per-reaction path, bypassing the kernel."""
    return jnp.stack([f(C, params, condition_arrays, 0) for f in net.rate_callables])


def _same(a, b):
    return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)


@given(expression=expressions, x=_variable)
# The guarded functions off their domain, where an unguarded twin differs.
@example(expression=("sqrt(X)", "sqrt(_x)"), x=-1.0)
@example(expression=("log(X)", "log(_x)"), x=0.0)
@example(expression=("X ** 0.5", "_x ** _c(0.5)"), x=0.0)
# Precedence and associativity, each spelled so a wrong reading changes the value.
@example(expression=("-X ** 2.0", "-_x ** _c(2.0)"), x=3.0)
@example(expression=("2.0 ** X ** 2.0", "_c(2.0) ** _x ** _c(2.0)"), x=3.0)
@example(expression=("X / 2.0 / 3.0", "_x / _c(2.0) / _c(3.0)"), x=3.0)
@example(expression=("X - 2.0 - 3.0", "_x - _c(2.0) - _c(3.0)"), x=3.0)
@example(expression=("min(X, 1.0, -2.0)", "min(_x, _c(1.0), -_c(2.0))"), x=3.0)
def test_rate_and_time_languages_read_text_as_python_does(expression, x):
    """One generated expression, four readings, one value -- bit for bit.

    Python's parser (the oracle), the time language, the rate language's
    scalar path and its vectorized kernel all evaluate the same text at the
    same point. A precedence slip (``-x**2`` as ``(-x)**2``, ``a/b/c`` as
    ``a/(b/c)``, a left-associative ``**``), a fold in the wrong order, or a
    function bound to an unguarded twin in one language shows up as a
    difference here.
    """
    template, py_text = expression
    expected = _python_value(py_text, x)

    time_fn = compile_time_expression(template.replace("X", "t").replace("K", repr(K_VALUE)))
    # On an array, as the solvers call it. The time language keeps its
    # literals as Python floats, so a sub-expression of constants alone runs as
    # Python arithmetic, and ``1 / 0`` raises there instead of giving ``inf``;
    # such examples are rejected rather than compared.
    try:
        got = time_fn(jnp.asarray(x))
    except ArithmeticError:
        reject()
    assert _same(got, expected), f"time language: {template!r} at t={x!r}"

    net = _model([template.replace("X", "[A]").replace("K", "k")])
    C = jnp.asarray([x, 0.0])
    p = net.default_parameters()
    ca = net.default_conditions().fields
    assert _same(_scalar_rates(net, C, p, ca)[0], expected), f"rate language: {template!r} at [A]={x!r}"
    assert net._rate_kernel is not None, "the generated model should build the kernel"
    assert _same(net._rate_kernel(C, p, ca, 0)[0], expected), f"rate kernel: {template!r} at [A]={x!r}"


# --- generated multi-reaction models for the kernel ----------------------
#
# The kernel interns identical sub-expressions across reactions and batches
# each operation over every reaction that uses it, so its risk is in how
# reactions *share* structure. These models draw several reactions from a small
# pool of leaves (two species, two parameters, the two conditions) and every
# rate function the language has, so collisions are common.

_SPECIES = ("A", "B")
_PARAMS = {"k1": 0.7, "k2": 2.5}

_rate_leaf = st.one_of(
    st.sampled_from(["[A]", "[B]", "k1", "k2", "{T}", "{pH}"]),
    st.sampled_from([0.0, 0.5, 1.0, 2.0]).map(repr),
)

_RATE_CALLS = {
    "exp": 1, "log": 1, "sqrt": 1, "min": 2, "max": 2, "safe_div": 2,
    "monod": 2, "monod_inh": 2, "monod_ratio": 3, "monod_inh_ratio": 3,
    "arrhenius": 2, "pH_switch": 1, "pH_inhibit": 2,
}


def _rate_extend(child):
    return st.one_of(
        st.tuples(child, st.sampled_from(["+", "-", "*", "/", "**"]), child).map(lambda t: f"{t[0]} {t[1]} {t[2]}"),
        child.map(lambda e: f"-{e}"),
        child.map(lambda e: f"({e})"),
        st.sampled_from(sorted(_RATE_CALLS)).flatmap(
            lambda name: st.lists(child, min_size=_RATE_CALLS[name], max_size=_RATE_CALLS[name]).map(
                lambda args: f"{name}({', '.join(args)})"
            )
        ),
    )


_rate_expressions = st.recursive(_rate_leaf, _rate_extend, max_leaves=5)

_POW_EXPONENTS = ["0.5", "1.0", "2.0", "-1.0", "3.0"]


@st.composite
def _shared_rates(draw):
    """Reactions built from one small pool of sub-expressions.

    Drawn independently, two reactions almost never contain the same
    sub-expression, so the interner's dedup is barely exercised. Here every
    reaction combines two pool members, in either order (``a - b`` and
    ``b - a`` must not be confused), or raises one to a constant power (the
    ``powc`` path, where ``a ** 2`` and ``a ** 0.5`` must not be confused).
    """
    pool = draw(st.lists(_rate_expressions, min_size=2, max_size=3, unique=True))
    member = st.sampled_from(pool)
    reaction = st.one_of(
        st.tuples(member, st.sampled_from(["+", "-", "*", "/", "**"]), member).map(
            lambda t: f"({t[0]}) {t[1]} ({t[2]})"
        ),
        st.tuples(member, st.sampled_from(_POW_EXPONENTS)).map(lambda t: f"({t[0]}) ** {t[1]}"),
        st.tuples(st.sampled_from(["min", "max", "safe_div", "monod"]), member, member).map(
            lambda t: f"{t[0]}({t[1]}, {t[2]})"
        ),
    )
    return draw(st.lists(reaction, min_size=2, max_size=4))


_state = st.lists(
    st.one_of(st.just(0.0), st.floats(min_value=0.0, max_value=5.0, allow_nan=False)),
    min_size=len(_SPECIES),
    max_size=len(_SPECIES),
)


# A third of the active profile's examples: every generated model batches its
# operations into new shapes, and eager JAX compiles each new shape (about ten
# XLA compiles an example), so this test costs several times the one above.
@settings(max_examples=max(1, settings().max_examples // 3))
@given(rates=_shared_rates(), state=_state)
@example(rates=["[A] - k1", "k1 - [A]"], state=[2.0, 1.0])
@example(rates=["[A] ** 2.0", "[A] ** 0.5"], state=[2.0, 1.0])
def test_kernel_matches_scalar_on_generated_models(rates, state):
    """The kernel's rates equal the scalar path's bit for bit, and both its
    Jacobians match to machine precision.

    The shipped models pin this at a few states; here the models themselves are
    generated, with sub-expressions shared across reactions so the kernel's
    interning and batching are exercised on shapes nobody wrote by hand. The
    two explicit examples are the collisions the interner must keep apart.
    Depleted species (``0.0``) are drawn often, since that is where the
    guarded functions take their other branch.
    """
    net = _model(rates, species=_SPECIES, parameters=_PARAMS)
    assert net._rate_kernel is not None, f"kernel not built for {rates!r}"
    C = jnp.asarray(state)
    p = net.default_parameters()
    ca = net.default_conditions().fields

    def kernel(C, p):
        return net._rate_kernel(C, p, ca, 0)

    def scalar(C, p):
        return _scalar_rates(net, C, p, ca)

    r = kernel(C, p)
    assert _same(r, scalar(C, p)), f"rates differ for {rates!r} at C={state!r}"
    # The derivatives agree to machine precision, not bit for bit: reverse mode
    # accumulates the cotangents of the kernel's gathers in a different order
    # from the scalar path's slices (as test_vector_kernel.py's gradient test
    # states). Infinities must still sit in the same places. A reaction whose
    # rate is already NaN or infinite (``0 / 0``) has no meaningful derivative,
    # and the two paths spread that NaN across its row differently, so only the
    # rows of finite rates are compared.
    finite = np.isfinite(np.asarray(r))
    jk = jax.jacrev(kernel, argnums=(0, 1))(C, p)
    js = jax.jacrev(scalar, argnums=(0, 1))(C, p)
    for wrt, a, b in zip(("state", "parameters"), jk, js, strict=True):
        np.testing.assert_allclose(
            np.asarray(a)[finite], np.asarray(b)[finite], rtol=1e-10, atol=1e-12, equal_nan=True,
            err_msg=f"d(rates)/d({wrt}) differs for {rates!r} at C={state!r}",
        )


# --- conservation across the parameter box -------------------------------
#
# A model's conservation check (``check_conservation``) is run at the default
# parameters, but calibration moves them anywhere inside their bounds. A
# stoichiometric coefficient that closes a balance only at the default value of
# a parameter -- hard-coded where it should follow a yield, or derived from a
# constant that is itself calibratable -- passes every default-point check and
# breaks mass balance as soon as a fit moves it.

_CONSERVING_MODELS = ["asm2d", "asm2d_tud", "asm3", "asm3_biop"]

# The asm3_2step models declare five electron-equivalent factors of the
# nitrogen redox steps (iCOD_NO3NO2, iCOD_NO2N2, iNO3_N2, iO2_AOB, iO2_NOB) as
# independent calibratable parameters with bounds. The electron counts tie them
# to one another and to nitrate's fixed COD (8/7, 12/7, 40/14, 48/14, 16/14 g
# per g N), so moving any one alone by 10% breaks the COD balance of a
# nitritation, nitratation or anoxic-respiration reaction.
_NITROGEN_FACTOR_DEFECT = (
    "the asm3_2step models' electron-equivalent factors are independent "
    "calibratable parameters, but the COD balance holds only at their tied values"
)
_ASM3_2STEP_MODELS = ["asm3_2step", "asm3_2step_anammox", "asm3_2step_comammox", "asm3_2step_n2o"]


def _parameters_in_bounds(net, fractions):
    """Map one fraction per parameter onto its declared bounds (log-uniform
    for a ``positive_log`` parameter, uniform otherwise)."""
    p = np.asarray(net.default_parameters(), dtype=float).copy()
    for (name, i), u in zip(net.param_index.items(), fractions, strict=True):
        lo, hi = net.parameter_bounds[name]
        if net.parameter_transforms.get(name) == "positive_log":
            p[i] = float(np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo))))
        else:
            p[i] = lo + u * (hi - lo)
    return p


@given(data=st.data())
@settings(max_examples=max(1, settings().max_examples // 5))
def _check_conservation_across_bounds(name, data):
    from aquakin.utils.balance import _composition_matrix, conservation_residuals

    net = aquakin.load_model(name)
    fractions = data.draw(st.lists(st.floats(0.0, 1.0), min_size=net.n_params, max_size=net.n_params))
    p = _parameters_in_bounds(net, fractions)
    composition = net.composition(params=p)
    _, quantities, residuals = conservation_residuals(net, composition, p)
    stoich = np.asarray(net.compute_stoich(p))
    # Each residual is a sum of products of coefficients and contents; rounding
    # leaves at most a few ulps of the largest such product.
    _, content = _composition_matrix(net, composition)
    scale = np.abs(stoich) @ np.abs(content.T)
    bad = np.argwhere(np.abs(residuals) > 1e-12 * np.maximum(scale, 1.0))
    assert bad.size == 0, [
        (net.reaction_names[i], quantities[j], float(residuals[i, j])) for i, j in bad[:5]
    ]

    # The canonical reaction term conserves too, at a state above the
    # positivity limiter's threshold (below it the limiter scales each
    # species' consumption on its own, which is its purpose).
    C = jnp.asarray(data.draw(st.lists(st.floats(0.01, 100.0), min_size=net.n_species, max_size=net.n_species)))
    ca = net.default_conditions().fields
    r = np.asarray(net.rates(C, jnp.asarray(p), ca, 0))
    net_change = content @ np.asarray(net.dCdt(C, jnp.asarray(p), ca, 0))
    budget = np.abs(content) @ (np.abs(stoich).T @ np.abs(r))
    np.testing.assert_array_less(np.abs(net_change), 1e-12 * np.maximum(budget, 1.0))


@pytest.mark.parametrize(
    "name",
    _CONSERVING_MODELS
    + [pytest.param(m, marks=pytest.mark.xfail(strict=True, reason=_NITROGEN_FACTOR_DEFECT)) for m in _ASM3_2STEP_MODELS],
)
def test_conservation_holds_everywhere_in_the_parameter_bounds(name):
    """Every reaction conserves every declared quantity at parameters drawn
    from anywhere inside their bounds, not only at the defaults, and the full
    reaction term ``dCdt`` conserves at a generated state.

    The residual tolerance is a few ulps of the largest coefficient-times-content
    product in the sum, so a coefficient off in its last printed digit fails.
    """
    _check_conservation_across_bounds(name)
