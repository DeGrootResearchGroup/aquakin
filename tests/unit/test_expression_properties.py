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
from hypothesis import example, given, settings
from hypothesis import strategies as st

import aquakin
from aquakin import compile_model
from aquakin.core.kernels import safe_log, safe_sqrt
from aquakin.core.time_expr import compile_time_expression
from aquakin.plant.catalog import shipped_models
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
                    {"name": "T", "units": "K", "default": 293.15},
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
    # Both as the solvers call it (an array) and as a user might (a float):
    # every leaf is an array, so the arithmetic is JAX's either way.
    for t in (jnp.asarray(x), x):
        assert _same(time_fn(t), expected), f"time language: {template!r} at t={t!r}"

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

#: "model/reaction/quantity" triples a shipped model does not conserve at its
#: default parameters. Each is left out of the check below (the rest of that
#: model is still checked across its bounds), and each must still be flagged
#: there, so the list cannot outlive what it records. Each entry sits under a
#: comment naming the convention that explains it; an imbalance nobody can
#: explain is a stoichiometry error to fix, not an entry. Do not add a triple to
#: make the test pass: ``scripts/check_test_integrity.py`` reads this table, so
#: a new entry waits for the owner's ``test-weakening-approved``.
RECORDED_UNCONSERVED = {
    # N2 is not a state: the nitrogen denitrification removes, and the oxygen
    # demand its electrons meet, leave the balance.
    "asm1/anoxic_growth_heterotrophs/COD",
    "asm1/anoxic_growth_heterotrophs/N",
    "asm1_ammonia_limitation/anoxic_growth_heterotrophs/COD",
    "asm1_ammonia_limitation/anoxic_growth_heterotrophs/N",
    # The published oxygen demand of nitrification is rounded to 4.57 g O2/g N
    # (64/14 = 4.5714), so the row is off by (64/14 - 4.57)/Y_A.
    "asm1/aerobic_growth_autotrophs/COD",
    "asm1_ammonia_limitation/aerobic_growth_autotrophs/COD",
    # The headspace concentrations are per gas volume (the V_liq / V_gas
    # factor), and the gas outflow leaves the reactor: the COD of H2 and CH4,
    # and the carbon of CH4 and CO2.
    "adm1/transfer_h2/COD",
    "adm1/transfer_ch4/COD",
    "adm1/gas_outflow_h2/COD",
    "adm1/gas_outflow_ch4/COD",
    "adm1/transfer_ch4/C",
    "adm1/transfer_co2/C",
    "adm1/gas_outflow_ch4/C",
    "adm1/gas_outflow_co2/C",
    # N2 is not a state (as in ASM1): the nitrogen of the nitrate that anoxic
    # growth and anoxic maintenance reduce leaves the balance.
    # check_conservation and check_nitrogen, which count that N2, find every
    # WATS row conserved.
    "wats_sewer/anox_growth_SB_bulk/N",
    "wats_sewer/anox_growth_VFA_bulk/N",
    "wats_sewer/anox_growth_SB_biofilm/N",
    "wats_sewer/anox_growth_VFA_biofilm/N",
    "wats_sewer/maint_anox_SB_substrate/N",
    "wats_sewer/maint_anox_SB_biomass/N",
    "wats_sewer/maint_anox_VFA_substrate/N",
    "wats_sewer/maint_anox_VFA_biomass/N",
    # The WATS matrix (Hvitved-Jacobsen et al. 2013, Table 9.4) books the
    # thiosulfate, sulfite or elemental sulfur a sulfide oxidation makes as
    # sulfate (COD 0) while the oxygen takes only 1/RC g O2/g S: the 2 - 1/RC
    # g COD/g S the intermediate keeps leaves the balance. The model declares
    # these as conservation_acknowledged.
    "wats_sewer/sulfide_chemoxidation_bulk/COD",
    "wats_sewer/sulfide_biooxidation_bulk/COD",
    "wats_sewer/sulfide_oxidation_biofilm/COD",
}


def _conserving_models():
    """Every shipped model that declares a composition table, so a new one is
    checked without being added here."""
    names = (m["name"] for m in shipped_models())
    return sorted(n for n in names if aquakin.load_model(n).composition())


def _recorded_mask(net, quantities, name):
    """``(n_reactions, n_quantities)``: True where RECORDED_UNCONSERVED lists the pair."""
    return np.array(
        [[f"{name}/{r}/{q}" in RECORDED_UNCONSERVED for q in quantities] for r in net.reaction_names]
    )


def _parameters_in_bounds(net, fractions):
    """Map one fraction per parameter onto its declared bounds (log-uniform
    for a ``positive_log`` parameter, uniform otherwise). A parameter with no
    declared bounds keeps its default: there is no range to draw it from."""
    p = np.asarray(net.default_parameters(), dtype=float).copy()
    for (name, i), u in zip(net.param_index.items(), fractions, strict=True):
        if name not in net.parameter_bounds:
            continue
        lo, hi = net.parameter_bounds[name]
        if net.parameter_transforms.get(name) == "positive_log":
            p[i] = float(np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo))))
        else:
            p[i] = lo + u * (hi - lo)
    return p


def _residuals_and_scale(net, p):
    """Each reaction's conservation residual per quantity, and the size of the
    coefficient-times-content products that sum to it."""
    from aquakin.utils.balance import _composition_matrix, conservation_residuals

    composition = net.composition(params=p)
    _, quantities, residuals = conservation_residuals(net, composition, p)
    _, content = _composition_matrix(net, composition)
    scale = np.abs(np.asarray(net.compute_stoich(p))) @ np.abs(content.T)
    return quantities, np.asarray(residuals), scale, content


@given(data=st.data())
@settings(max_examples=max(1, settings().max_examples // 5))
def _check_conservation_across_bounds(name, data):
    net = aquakin.load_model(name)
    fractions = data.draw(st.lists(st.floats(0.0, 1.0), min_size=net.n_params, max_size=net.n_params))
    p = _parameters_in_bounds(net, fractions)
    quantities, residuals, scale, content = _residuals_and_scale(net, p)
    recorded = _recorded_mask(net, quantities, name)
    # Each residual is a sum of products of coefficients and contents; rounding
    # leaves at most a few ulps of the largest such product.
    bad = np.argwhere((np.abs(residuals) > 1e-12 * np.maximum(scale, 1.0)) & ~recorded)
    assert bad.size == 0, [
        (net.reaction_names[i], quantities[j], float(residuals[i, j])) for i, j in bad[:5]
    ]

    # The canonical reaction term conserves too, at a state above the
    # positivity limiter's threshold (below it the limiter scales each
    # species' consumption on its own, which is its purpose), once the
    # recorded reactions' own imbalance is taken out.
    C = jnp.asarray(data.draw(st.lists(st.floats(0.01, 100.0), min_size=net.n_species, max_size=net.n_species)))
    ca = net.default_conditions().fields
    r = np.asarray(net.rates(C, jnp.asarray(p), ca, 0))
    stoich = np.asarray(net.compute_stoich(p))
    net_change = content @ np.asarray(net.dCdt(C, jnp.asarray(p), ca, 0))
    net_change = net_change - (np.where(recorded, residuals, 0.0) * r[:, None]).sum(axis=0)
    budget = np.abs(content) @ (np.abs(stoich).T @ np.abs(r))
    np.testing.assert_array_less(np.abs(net_change), 1e-12 * np.maximum(budget, 1.0))


@pytest.mark.parametrize("name", _conserving_models())
def test_conservation_holds_everywhere_in_the_parameter_bounds(name):
    """Every reaction conserves every declared quantity at parameters drawn
    from anywhere inside their bounds, not only at the defaults, and the full
    reaction term ``dCdt`` conserves at a generated state.

    The residual tolerance is a few ulps of the largest coefficient-times-content
    product in the sum, so a coefficient off in its last printed digit fails.
    """
    _check_conservation_across_bounds(name)


def test_every_recorded_imbalance_is_still_there():
    """A RECORDED_UNCONSERVED triple that the model now conserves at its
    defaults is stale, and one naming no model, reaction or quantity is a typo."""
    stale = []
    for name in sorted({t.split("/")[0] for t in RECORDED_UNCONSERVED}):
        assert name in _conserving_models(), name
        net = aquakin.load_model(name)
        p = np.asarray(net.default_parameters(), dtype=float)
        quantities, residuals, scale, _ = _residuals_and_scale(net, p)
        flagged = {
            f"{name}/{net.reaction_names[i]}/{quantities[j]}"
            for i, j in np.argwhere(np.abs(residuals) > 1e-12 * np.maximum(scale, 1.0))
        }
        stale += sorted(t for t in RECORDED_UNCONSERVED if t.startswith(f"{name}/") and t not in flagged)
    assert stale == []
