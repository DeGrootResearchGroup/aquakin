"""ASTNode unit tests."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.core.context import CompileContext
from aquakin.core.nodes import (
    GAS_CONSTANT,
    AddNode,
    ArrheniusNode,
    ConditionNode,
    ConstantNode,
    DivideNode,
    MultiplyNode,
    NegateNode,
    ParamNode,
    PowerNode,
    SpeciesNode,
    SubtractNode,
    pHSwitchNode,
)


def _ctx(**overrides):
    base = dict(
        species_index={"A": 0, "B": 1},
        param_index={"r.k": 0, "r.A": 1, "r.Ea": 2, "r.pKa": 3},
        condition_fields=frozenset({"pH", "T"}),
        reaction_name="r",
    )
    base.update(overrides)
    return CompileContext(**base)


def _eval(node, C=(1.0, 2.0), params=(0.5, 1.0, 5000.0, 8.8), pH=7.5, T=293.15):
    fn = node.compile(_ctx())
    return float(
        fn(
            jnp.asarray(C),
            jnp.asarray(params),
            {"pH": jnp.asarray([pH]), "T": jnp.asarray([T])},
            0,
        )
    )


def test_constant():
    assert _eval(ConstantNode(3.14)) == pytest.approx(3.14)


def test_species_lookup():
    assert _eval(SpeciesNode("A")) == pytest.approx(1.0)
    assert _eval(SpeciesNode("B")) == pytest.approx(2.0)


def test_species_unknown_raises():
    with pytest.raises(KeyError, match="Species 'X' is referenced in a rate expression but not declared"):
        SpeciesNode("X").compile(_ctx())


def test_param_lookup_namespaces():
    assert _eval(ParamNode("k")) == pytest.approx(0.5)


def test_param_unknown_raises():
    with pytest.raises(KeyError, match="Parameter 'missing' is referenced in a rate expression but not declared"):
        ParamNode("missing").compile(_ctx())


def test_condition_lookup():
    assert _eval(ConditionNode("pH")) == pytest.approx(7.5)
    assert _eval(ConditionNode("T")) == pytest.approx(293.15)


def test_condition_unknown_raises():
    with pytest.raises(KeyError, match="Condition field 'salinity' is referenced in a rate expression but not declared"):
        ConditionNode("salinity").compile(_ctx())


def test_binary_ops():
    node = AddNode(ConstantNode(2.0), SubtractNode(ConstantNode(5.0), ConstantNode(1.0)))
    assert _eval(node) == pytest.approx(6.0)

    node = MultiplyNode(ConstantNode(3.0), DivideNode(ConstantNode(8.0), ConstantNode(4.0)))
    assert _eval(node) == pytest.approx(6.0)

    node = PowerNode(ConstantNode(2.0), ConstantNode(3.0))
    assert _eval(node) == pytest.approx(8.0)


def test_negate():
    assert _eval(NegateNode(ConstantNode(2.5))) == pytest.approx(-2.5)


def test_arrhenius():
    node = ArrheniusNode(ParamNode("A"), ParamNode("Ea"))
    # A=1.0, Ea=5000, T=293.15
    expected = 1.0 * jnp.exp(-5000.0 / (GAS_CONSTANT * 293.15))
    assert _eval(node) == pytest.approx(float(expected))


def test_pH_switch():
    node = pHSwitchNode(ParamNode("pKa"))
    # pKa=8.8, pH=7.5
    expected = 1.0 / (1.0 + 10.0 ** (7.5 - 8.8))
    assert _eval(node) == pytest.approx(float(expected))


def test_arrhenius_requires_T():
    ctx = _ctx(condition_fields=frozenset({"pH"}))
    with pytest.raises(KeyError, match="ArrheniusNode requires a condition field named 'T'"):
        ArrheniusNode(ParamNode("A"), ParamNode("Ea")).compile(ctx)


def test_monod_evaluates_correctly():
    from aquakin.core.nodes import MonodNode

    node = MonodNode(SpeciesNode("A"), ConstantNode(1.0))
    # A = 1.0, K = 1.0 -> 1/(1+1) = 0.5
    assert _eval(node) == pytest.approx(0.5)


def test_monod_inhibition_evaluates_correctly():
    from aquakin.core.nodes import MonodInhibitionNode

    node = MonodInhibitionNode(SpeciesNode("A"), ConstantNode(1.0))
    # A = 1.0, K = 1.0 -> 1/(1+1) = 0.5; same as Monod at A=K.
    assert _eval(node) == pytest.approx(0.5)


def test_monod_plus_inhibition_equals_one():
    """A property of the Monod / inhibition pair: M(X,K) + M_inh(X,K) = 1."""
    from aquakin.core.nodes import MonodInhibitionNode, MonodNode

    A_node = SpeciesNode("A")
    K_node = ConstantNode(0.7)
    m = _eval(MonodNode(A_node, K_node))
    m_inh = _eval(MonodInhibitionNode(A_node, K_node))
    assert m + m_inh == pytest.approx(1.0)


def test_monod_ratio_evaluates_correctly():
    from aquakin.core.nodes import MonodRatioNode

    # (A/B) / (K + A/B) with A=2, B=1, K=1 -> 2/(1+2) = 2/3
    node = MonodRatioNode(SpeciesNode("A"), SpeciesNode("B"), ConstantNode(1.0))
    ctx = _ctx()
    fn = node.compile(ctx)
    result = float(
        fn(
            jnp.asarray([2.0, 1.0]),
            jnp.asarray([0.5, 1.0, 5000.0, 8.8]),
            {"pH": jnp.asarray([7.5]), "T": jnp.asarray([293.15])},
            0,
        )
    )
    assert result == pytest.approx(2.0 / 3.0)


def test_monod_ratio_handles_zero_denominator():
    """A=0, B>0 -> 0 (the well-defined depleted-substrate limit)."""
    from aquakin.core.nodes import MonodRatioNode

    node = MonodRatioNode(ConstantNode(0.0), ConstantNode(1.0), ConstantNode(0.5))
    assert _eval(node) == pytest.approx(0.0, abs=0)


def test_monod_nodes_safe_at_full_depletion():
    """A saturation/inhibition denominator is zero only when the limiting
    quantity *and* its saturation constant are both zero (a species depleted
    to 0 beside a K calibrated to its zero bound). The physical limit is 0 (no
    substrate -> no rate); the term must return 0, not NaN."""
    from aquakin.core.nodes import (
        MonodInhibitionNode,
        MonodInhibitionRatioNode,
        MonodNode,
        MonodRatioNode,
    )

    zero = ConstantNode(0.0)
    # Monod x/(K+x) and MonodRatio a/(K*b+a) -> 0 at X=K=0 / A=K=0.
    assert _eval(MonodNode(zero, zero)) == pytest.approx(0.0, abs=0)
    assert _eval(MonodRatioNode(zero, zero, zero)) == pytest.approx(0.0, abs=0)
    # Inhibition K/(K+x) and K/(K+a/b) -> 0 at K=0 (full, un-relievable
    # inhibition) rather than 0/0 = NaN.
    assert _eval(MonodInhibitionNode(zero, zero)) == pytest.approx(0.0, abs=0)
    assert _eval(MonodInhibitionRatioNode(zero, zero, zero)) == pytest.approx(0.0, abs=0)


def test_monod_gradient_finite_at_full_depletion():
    """The double-where guard keeps the *gradient* finite at the 0/0 point too
    (a naive ``where(denom!=0, num/denom, 0)`` still back-propagates NaN)."""
    from aquakin.core.nodes import MonodNode

    # MonodNode([A], k) with the species A and rate constant k both driven to 0.
    node = MonodNode(SpeciesNode("A"), ParamNode("k"))
    fn = node.compile(_ctx())

    def f(a, k):
        C = jnp.asarray([a, 2.0])
        params = jnp.asarray([k, 1.0, 5000.0, 8.8])
        return fn(C, params, {"pH": jnp.asarray([7.5]), "T": jnp.asarray([293.15])}, 0)

    val, (ga, gk) = jax.value_and_grad(f, argnums=(0, 1))(0.0, 0.0)
    assert float(val) == pytest.approx(0.0, abs=0)
    assert jnp.isfinite(ga) and jnp.isfinite(gk)


def test_monod_nodes_unchanged_for_nonzero_denominator():
    """The guard is identity away from the singularity -- ordinary Monod values
    are untouched."""
    from aquakin.core.nodes import MonodInhibitionNode, MonodNode

    # A=1, K=1 -> 0.5 either way (regression: guard must not perturb the value).
    assert _eval(MonodNode(SpeciesNode("A"), ConstantNode(1.0))) == pytest.approx(0.5)
    assert _eval(
        MonodInhibitionNode(SpeciesNode("A"), ConstantNode(1.0))
    ) == pytest.approx(0.5)


def test_safe_divide_evaluates_and_is_safe_at_zero():
    """safe_div(num, denom) is plain division away from denom=0, and the
    physical limit 0 (not inf/NaN) at denom=0 -- the competition-fraction guard
    that replaces a dimensionless epsilon in the denominator."""
    from aquakin.core.nodes import AddNode, SafeDivideNode

    # C = (A, B) = (1.0, 2.0): A/(A+B) = 1/3.
    node = SafeDivideNode(SpeciesNode("A"), AddNode(SpeciesNode("A"), SpeciesNode("B")))
    assert _eval(node) == pytest.approx(1.0 / 3.0)
    # denom = 0 -> 0 (both A and B depleted).
    zero = ConstantNode(0.0)
    assert _eval(SafeDivideNode(zero, zero)) == pytest.approx(0.0, abs=0)


def test_safe_divide_gradient_finite_at_zero():
    from aquakin.core.nodes import AddNode, SafeDivideNode

    node = SafeDivideNode(SpeciesNode("A"), AddNode(SpeciesNode("A"), SpeciesNode("B")))
    fn = node.compile(_ctx())

    def f(C):
        return fn(C, jnp.asarray([0.5, 1.0, 5000.0, 8.8]),
                  {"pH": jnp.asarray([7.5]), "T": jnp.asarray([293.15])}, 0)

    val, g = jax.value_and_grad(f)(jnp.asarray([0.0, 0.0]))
    assert float(val) == pytest.approx(0.0, abs=0)
    assert jnp.all(jnp.isfinite(g))


def test_grad_through_params():
    # d/d(k) of k * [A] = [A]
    node = MultiplyNode(ParamNode("k"), SpeciesNode("A"))
    fn = node.compile(_ctx())

    def f(p):
        return fn(
            jnp.asarray([1.0, 2.0]),
            p,
            {"pH": jnp.asarray([7.5]), "T": jnp.asarray([293.15])},
            0,
        )

    g = jax.grad(f)(jnp.asarray([0.5, 1.0, 5000.0, 8.8]))
    assert float(g[0]) == pytest.approx(1.0)


def test_ph_inhibit_node():
    # ADM1 lower-pH Hill inhibition: 0.5 at the midpoint, ->1 above, ->0 below.
    from aquakin.core.nodes import pHInhibitNode

    node = pHInhibitNode(ConstantNode(4.0), ConstantNode(5.5))
    assert _eval(node, pH=4.75) == pytest.approx(0.5, abs=1e-6)
    assert _eval(node, pH=8.0) > 0.999
    assert _eval(node, pH=3.0) < 0.01
    # monotone increasing in pH
    assert _eval(node, pH=5.0) > _eval(node, pH=4.5)


def _central_fd(f, x, h):
    """Central finite-difference gradient of scalar ``f`` at ``x`` (step ``h``)."""
    x = jnp.asarray(x)
    return jnp.asarray(
        [(f(x.at[i].add(h)) - f(x.at[i].add(-h))) / (2.0 * h) for i in range(x.size)]
    )


def test_ph_inhibit_grad_matches_fd():
    """The gradient w.r.t. both limits matches a central difference (step 1e-6,
    truncation ~1e-12 relative on this smooth sigmoid); the two unused
    parameters get exactly zero."""
    from aquakin.core.nodes import pHInhibitNode

    node = pHInhibitNode(ParamNode("r.k"), ParamNode("r.A"))  # LL, UL as params
    fn = node.compile(_ctx())

    def f(p):
        return fn(jnp.zeros(2), p, {"pH": jnp.asarray([5.0]), "T": jnp.asarray([293.15])}, 0)

    p0 = jnp.asarray([4.0, 5.5, 0.0, 0.0])
    g = jax.grad(f)(p0)
    np.testing.assert_allclose(g[:2], _central_fd(f, p0, 1e-6)[:2], rtol=1e-6)
    assert float(g[0]) != 0.0 and float(g[1]) != 0.0
    assert list(map(float, g[2:])) == [0.0, 0.0]


def test_ph_switch_requires_pH():
    """pH_switch needs a 'pH' condition field, like arrhenius needs 'T'."""
    ctx = _ctx(condition_fields=frozenset({"T"}))
    with pytest.raises(KeyError, match="pHSwitchNode requires a condition field named 'pH'"):
        pHSwitchNode(ConstantNode(7.0)).compile(ctx)


def test_ph_inhibit_requires_pH():
    from aquakin.core.nodes import pHInhibitNode

    ctx = _ctx(condition_fields=frozenset({"T"}))
    with pytest.raises(KeyError, match="pHInhibitNode requires a condition field named 'pH'"):
        pHInhibitNode(ConstantNode(4.0), ConstantNode(5.5)).compile(ctx)


def test_ph_inhibit_equal_limits_is_finite():
    """A degenerate (zero-width) inhibition window must not divide by zero. The
    window floor keeps the factor finite -- a steep step at the midpoint (0.5 at
    the limits' shared value, ->1 above, ->0 below) instead of NaN. A calibration
    can drive pH_UL -> pH_LL, so this must never inject NaN into a solve."""
    from aquakin.core.nodes import pHInhibitNode

    node = pHInhibitNode(ConstantNode(5.0), ConstantNode(5.0))
    assert _eval(node, pH=5.0) == pytest.approx(0.5, abs=1e-9)
    assert jnp.isfinite(_eval(node, pH=4.0)) and _eval(node, pH=4.0) < 0.01
    assert jnp.isfinite(_eval(node, pH=6.0)) and _eval(node, pH=6.0) > 0.99


def test_ph_inhibit_equal_limits_gradient_finite():
    """The window floor also keeps the gradient finite at the degenerate point,
    and right: with the width floored to ``1e-6`` the factor is a steep sigmoid
    of the window centre, so a central difference (step ``1e-9``, well inside
    the floor) still matches it."""
    from aquakin.core.nodes import pHInhibitNode

    node = pHInhibitNode(ParamNode("r.k"), ParamNode("r.A"))  # LL, UL as params
    fn = node.compile(_ctx())

    def f(p):
        return fn(jnp.zeros(2), p, {"pH": jnp.asarray([5.0]), "T": jnp.asarray([293.15])}, 0)

    p0 = jnp.asarray([5.0, 5.0, 0.0, 0.0])  # LL == UL
    val, g = jax.value_and_grad(f)(p0)
    assert jnp.isfinite(val)
    assert jnp.all(jnp.isfinite(g))
    np.testing.assert_allclose(g[:2], _central_fd(f, p0, 1e-9)[:2], rtol=1e-5)


def test_ph_inhibit_normal_window_unchanged_by_floor():
    """The window floor is identity for any real (>= ~1 pH unit) window: the
    midpoint value and shape are exactly the documented Hill factor."""
    from aquakin.core.nodes import pHInhibitNode

    node = pHInhibitNode(ConstantNode(4.0), ConstantNode(5.5))
    # Same assertions as test_ph_inhibit_node -- the guard must not perturb them.
    assert _eval(node, pH=4.75) == pytest.approx(0.5, abs=1e-6)
    assert _eval(node, pH=8.0) > 0.999
    assert _eval(node, pH=3.0) < 0.01


# ---------- generic children() / map_children() ----------


def test_children_leaf_nodes_have_none():
    for leaf in (ConstantNode(1.0), SpeciesNode("A"), ParamNode("k"),
                 ConditionNode("pH")):
        assert leaf.children() == ()


def test_children_returns_subnodes_in_field_order():
    a, b = SpeciesNode("A"), ParamNode("k")
    assert MultiplyNode(a, b).children() == (a, b)
    assert NegateNode(a).children() == (a,)
    from aquakin.core.nodes import MonodRatioNode
    x, y, kk = SpeciesNode("X"), SpeciesNode("Y"), ParamNode("K")
    assert MonodRatioNode(x, y, kk).children() == (x, y, kk)


def test_map_children_rewrites_and_preserves_identity():
    tree = MultiplyNode(ParamNode("a"), AddNode(ParamNode("b"), ConstantNode(2.0)))

    # Replace every ParamNode 'b' with a constant; rebuild generically.
    def rw(node):
        if isinstance(node, ParamNode) and node.name == "b":
            return ConstantNode(9.0)
        return node.map_children(rw)

    out = rw(tree)
    # 'a' subtree unchanged -> identity preserved; 'b' replaced.
    assert out.left is tree.left
    assert isinstance(out.right.left, ConstantNode) and out.right.left.value == 9.0
    # No-op rewrite returns the very same object.
    assert tree.map_children(lambda n: n) is tree


def test_children_covers_every_node_type():
    """A new node type is automatically traversable: children() must descend
    into every AST node without a per-type branch. Build one of each and check
    the reported children match the dataclass's AST-valued fields."""
    import dataclasses

    from aquakin.core import nodes as _nodes

    leaf = ConstantNode(1.0)
    samples = [
        AddNode(leaf, leaf), MultiplyNode(leaf, leaf), DivideNode(leaf, leaf),
        SubtractNode(leaf, leaf), PowerNode(leaf, leaf), NegateNode(leaf),
        ArrheniusNode(leaf, leaf), pHSwitchNode(leaf),
        _nodes.pHInhibitNode(leaf, leaf), _nodes.MonodNode(leaf, leaf),
        _nodes.MonodInhibitionNode(leaf, leaf),
        _nodes.MonodRatioNode(leaf, leaf, leaf),
        _nodes.MonodInhibitionRatioNode(leaf, leaf, leaf),
        _nodes.SafeDivideNode(leaf, leaf),
    ]
    for node in samples:
        expected = tuple(
            getattr(node, f.name) for f in dataclasses.fields(node)
            if hasattr(getattr(node, f.name), "compile")  # is an ASTNode
        )
        assert node.children() == expected


def test_accessors_union_over_children():
    """species()/param_names()/condition_names() are driven by children(), so a
    compound expression collects every leaf's contribution without per-node
    accessor boilerplate. T comes from arrhenius, pH from pH_switch."""
    from aquakin.core.parser import parse_rate_expression

    ast = parse_rate_expression(
        "-arrhenius(k1, Ea) * monod_ratio([XS], [XB_H], K_X) "
        "* pH_switch(pKa) + monod([SO], KO)"
    )
    assert ast.species() == {"XS", "XB_H", "SO"}
    assert ast.param_names() == {"k1", "Ea", "K_X", "pKa", "KO"}
    assert ast.condition_names() == {"T", "pH"}


def test_leaf_accessors():
    assert SpeciesNode("XS").species() == {"XS"}
    assert SpeciesNode("XS").param_names() == set()
    assert ParamNode("k").param_names() == {"k"}
    assert ParamNode("k").species() == set()
    assert ConditionNode("pH").condition_names() == {"pH"}
    assert ConstantNode(3.0).species() == set()


def test_max_node_evaluates_and_clips():
    """max(a, b) elementwise; max(0, x) one-sided clip (the overpressure use)."""
    from aquakin.core.parser import parse_rate_expression

    m = parse_rate_expression("max([A], [B])")
    assert _eval(m, C=(1.0, 2.0)) == 2.0
    assert _eval(m, C=(5.0, 2.0)) == 5.0

    clip = parse_rate_expression("max(0, [A] - 3.0)")
    assert _eval(clip, C=(1.0, 0.0)) == 0.0       # max(0, -2) -> 0
    assert _eval(clip, C=(5.0, 0.0)) == 2.0       # max(0,  2) -> 2


def test_max_node_gradient_is_subgradient():
    """jax.grad flows through max (the active-branch subgradient)."""
    from aquakin.core.parser import parse_rate_expression
    clip = parse_rate_expression("max(0, [A] - 3.0)")
    fn = clip.compile(_ctx())

    def g(a):
        return fn(jnp.array([a, 0.0]), jnp.zeros(4),
                  {"pH": jnp.asarray([7.0]), "T": jnp.asarray([293.0])}, 0)
    assert float(jax.grad(g)(5.0)) == 1.0   # above the kink -> d/da (a-3) = 1
    assert float(jax.grad(g)(1.0)) == 0.0   # below the kink -> clipped, grad 0


def test_max_node_latex():
    from aquakin.core.parser import parse_rate_expression
    from aquakin.utils.latex import to_latex
    assert "max" in to_latex(parse_rate_expression("max(0, [A])"))


# --- General math function nodes (exp / log / sqrt / min) --------------
#
# These exist so a rate law outside the activated-sludge vocabulary can be
# written inside the model file rather than precomputed and injected as a
# condition field. The guards are the point of most of these tests: a rate
# term sits at a depleted species often, and a non-finite derivative there
# poisons the whole parameter gradient.


def test_exp_node_evaluates():
    """exp(x), including the Beer-Lambert attenuation form."""
    from aquakin.core.parser import parse_rate_expression

    assert _eval(parse_rate_expression("exp([A])"), C=(0.0, 0.0)) == 1.0
    assert _eval(parse_rate_expression("exp([A])"), C=(1.0, 0.0)) == pytest.approx(jnp.e)
    # exp(-a*z): the attenuation that previously had to be computed outside
    # the model and passed in as a condition field.
    att = parse_rate_expression("exp(-0.5 * [A])")
    assert _eval(att, C=(2.0, 0.0)) == pytest.approx(float(jnp.exp(-1.0)))


def test_log_node_evaluates_and_is_minus_inf_below_its_domain():
    """log(x) is exact on its domain and -inf at/below zero -- no invented
    finite stand-in value (see safe_log)."""
    from aquakin.core.parser import parse_rate_expression

    lg = parse_rate_expression("log([A])")
    assert _eval(lg, C=(1.0, 0.0)) == 0.0
    assert _eval(lg, C=(float(jnp.e), 0.0)) == pytest.approx(1.0)
    assert _eval(lg, C=(0.0, 0.0)) == -float("inf")
    assert _eval(lg, C=(-1.0, 0.0)) == -float("inf")


def test_log_node_gradient_finite_at_and_below_zero():
    """The guard's purpose: 1/x is infinite at 0, but the gradient must stay
    finite so a depleted species cannot poison a reverse-mode pass."""
    from aquakin.core.parser import parse_rate_expression

    fn = parse_rate_expression("log([A])").compile(_ctx())

    def g(a):
        return fn(jnp.array([a, 0.0]), jnp.zeros(4),
                  {"pH": jnp.asarray([7.0]), "T": jnp.asarray([293.0])}, 0)

    assert float(jax.grad(g)(2.0)) == pytest.approx(0.5)   # exact on the domain
    assert jnp.isfinite(jax.grad(g)(0.0))
    assert float(jax.grad(g)(0.0)) == 0.0
    assert jnp.isfinite(jax.grad(g)(-1.0))


def test_sqrt_node_evaluates_and_guards_at_zero():
    """sqrt(x), with sqrt(0) == 0 exactly and a negative argument clamped."""
    from aquakin.core.parser import parse_rate_expression

    sq = parse_rate_expression("sqrt([A])")
    assert _eval(sq, C=(4.0, 0.0)) == 2.0
    assert _eval(sq, C=(0.0, 0.0)) == 0.0
    assert _eval(sq, C=(-1.0, 0.0)) == 0.0


def test_sqrt_node_gradient_finite_at_zero():
    """Half-order kinetics sit at x == 0 whenever the species depletes, which
    is the common case, not a corner one: d/dx sqrt(x) = inf there unguarded."""
    from aquakin.core.parser import parse_rate_expression

    fn = parse_rate_expression("sqrt([A])").compile(_ctx())

    def g(a):
        return fn(jnp.array([a, 0.0]), jnp.zeros(4),
                  {"pH": jnp.asarray([7.0]), "T": jnp.asarray([293.0])}, 0)

    assert float(jax.grad(g)(4.0)) == pytest.approx(0.25)  # 1/(2*sqrt(4))
    assert jnp.isfinite(jax.grad(g)(0.0))
    assert float(jax.grad(g)(0.0)) == 0.0


def test_sqrt_matches_power_half_on_its_domain():
    """sqrt(x) and x^0.5 agree where both are defined -- sqrt is the clearer
    spelling of half-order kinetics, not different arithmetic."""
    from aquakin.core.parser import parse_rate_expression

    for a in (0.25, 1.0, 4.0, 9.0):
        assert _eval(parse_rate_expression("sqrt([A])"), C=(a, 0.0)) == pytest.approx(
            _eval(parse_rate_expression("[A] ** 0.5"), C=(a, 0.0))
        )


def test_min_node_evaluates_and_clips():
    """min(a, b) elementwise; min(hi, x) a ceiling, the mirror of max()."""
    from aquakin.core.parser import parse_rate_expression

    m = parse_rate_expression("min([A], [B])")
    assert _eval(m, C=(1.0, 2.0)) == 1.0
    assert _eval(m, C=(5.0, 2.0)) == 2.0

    clip = parse_rate_expression("min(3.0, [A])")
    assert _eval(clip, C=(1.0, 0.0)) == 1.0   # below the ceiling -> passes through
    assert _eval(clip, C=(5.0, 0.0)) == 3.0   # above -> clipped


def test_min_node_gradient_is_subgradient():
    """jax.grad flows through min (the active-branch subgradient)."""
    from aquakin.core.parser import parse_rate_expression

    fn = parse_rate_expression("min(3.0, [A])").compile(_ctx())

    def g(a):
        return fn(jnp.array([a, 0.0]), jnp.zeros(4),
                  {"pH": jnp.asarray([7.0]), "T": jnp.asarray([293.0])}, 0)

    assert float(jax.grad(g)(1.0)) == 1.0   # below the ceiling -> d/da a = 1
    assert float(jax.grad(g)(5.0)) == 0.0   # above -> clipped, grad 0


def test_math_function_latex():
    from aquakin.core.parser import parse_rate_expression
    from aquakin.utils.latex import to_latex

    assert r"\exp" in to_latex(parse_rate_expression("exp([A])"))
    assert r"\ln" in to_latex(parse_rate_expression("log([A])"))
    assert r"\sqrt" in to_latex(parse_rate_expression("sqrt([A])"))
    assert r"\min" in to_latex(parse_rate_expression("min([A], [B])"))


@pytest.mark.parametrize("expr,arity", [("exp", 1), ("log", 1), ("sqrt", 1), ("min", 2)])
def test_math_function_arity_is_checked(expr, arity):
    """Arity comes off the node's dataclass fields, so a wrong call is a parse
    error naming the arguments."""
    from aquakin.core.parser import ParseError, parse_rate_expression

    wrong = "[A], [B], [A]" if arity == 1 else "[A]"
    with pytest.raises(ParseError, match="argument"):
        parse_rate_expression(f"{expr}({wrong})")


# --- the power guard -------------------------------------------------------


@pytest.mark.parametrize(
    "base,exp",
    [
        (b, e)
        for b in (0.0, -0.0, 1e-300, -1e-300, 0.5, 2.0, 4.0, -2.0, -8.0, 1.0)
        for e in (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
    ],
)
def test_the_power_guard_changes_no_value(base, exp):
    """``safe_pow`` moves the derivative at a singular point, never a value.

    Every combination must equal plain ``**`` exactly, including the sign of a
    signed zero (``(-0.0) ** -1`` is ``-inf``, not ``inf``) and a NaN for a
    negative base under a fractional exponent, which has no real value and must
    stay a NaN rather than being quietly turned into a number.
    """
    guarded = PowerNode.op((jnp.array(base), jnp.array(exp)))
    plain = jnp.array(base) ** jnp.array(exp)
    if jnp.isnan(plain):
        assert jnp.isnan(guarded)
    else:
        assert float(guarded) == float(plain)
        assert jnp.signbit(guarded) == jnp.signbit(plain)


@pytest.mark.parametrize("exp", [-1.0, -0.5, 0.0, 0.5, 1.5, 2.0, 3.0])
def test_the_power_gradient_is_finite_at_a_zero_base(exp):
    """``d/dx x**e = e * x**(e-1)`` is infinite at zero for ``e < 1``; a zero
    tangent through it is ``0 * inf = nan``. Both are guarded away, to exactly
    zero (which is also the true derivative for ``e > 1``, and for ``e = 0``)."""

    def f(x):
        return PowerNode.op((x, jnp.array(exp)))

    assert float(jax.jvp(f, (0.0,), (0.0,))[1]) == 0.0
    assert float(jax.grad(f)(0.0)) == 0.0


def test_the_power_gradient_is_untouched_where_it_was_already_finite():
    """The guard fires only where it is needed, so an exponent of 1 keeps its
    derivative of 1 rather than being flattened to 0 along with the singular
    cases."""

    def f(x):
        return PowerNode.op((x, jnp.array(1.0)))

    assert float(jax.grad(f)(0.0)) == 1.0
    assert float(jax.grad(f)(3.0)) == 1.0

    def g(x):
        return PowerNode.op((x, jnp.array(2.0)))

    assert float(jax.grad(g)(3.0)) == pytest.approx(6.0)


def test_a_calibrated_exponent_over_a_zero_base_is_finite():
    """The exponent may itself be a parameter (the WATS sewer models calibrate
    one), so the guard has to hold with it traced as well as constant."""

    def f(x, p):
        return PowerNode.op((x, p))

    assert jnp.isfinite(jax.jvp(f, (0.0, 0.5), (0.0, 0.0))[1])
    dx, dp = jax.grad(f, argnums=(0, 1))(0.0, 0.5)
    # The base derivative is infinite in exact arithmetic; the guard's
    # documented compromise is to report it finite.
    assert jnp.isfinite(dx)
    # ``0 ** p`` is 0 for every positive ``p``, so the exponent derivative is
    # exactly 0 (unguarded, ``0 ** p * log(0)`` makes it NaN), by either mode.
    assert float(dp) == 0.0
    assert float(jax.jvp(f, (0.0, 0.5), (0.0, 1.0))[1]) == 0.0


@pytest.mark.parametrize(
    "base,exp",
    [
        (b, e)
        for b in (0.0, -0.0, 1e-300, -1e-300, 0.5, 2.0, -2.0, -8.0, 1.0)
        for e in (-2.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0)
    ],
)
def test_a_traced_exponent_changes_no_value(base, exp):
    """With the exponent traced, ``safe_pow`` takes its exponent-guarded branch;
    every value must still equal plain ``**`` exactly, signed zeros and the NaN
    of a negative base under a fractional exponent included."""
    guarded = jax.jit(lambda b, e: PowerNode.op((b, e)))(jnp.array(base), jnp.array(exp))
    plain = jnp.array(base) ** jnp.array(exp)
    if jnp.isnan(plain):
        assert jnp.isnan(guarded)
    else:
        assert float(guarded) == float(plain)
        assert jnp.signbit(guarded) == jnp.signbit(plain)


@pytest.mark.parametrize("exp", [-2.0, 1.0, 2.0, 3.0])
def test_a_traced_exponent_keeps_the_base_derivative_at_a_negative_base(exp):
    """``d/dx x**e = e * x**(e-1)`` is finite at a negative base for an integer
    exponent. Unguarded, a traced exponent with a zero tangent contributed
    ``0 * x**e * log(x) = NaN``, so the forward derivative was NaN; the exponent
    derivative is taken as 0 there, as JAX does at a zero base."""
    x = -0.4

    def f(b, e):
        return PowerNode.op((b, e))

    exact = exp * x ** (exp - 1.0)
    assert float(jax.jvp(f, (x, exp), (1.0, 0.0))[1]) == pytest.approx(exact, rel=1e-14, abs=0)
    dx, de = jax.grad(f, argnums=(0, 1))(x, exp)
    assert float(dx) == pytest.approx(exact, rel=1e-14, abs=0)
    assert float(de) == 0.0
    assert float(jax.jvp(f, (x, exp), (0.0, 1.0))[1]) == 0.0


# --- every built-in node is handled by the hand-written AST walkers ----------
#
# ``to_latex`` and the dimensional audit (``utils/units.py``'s ``_infer``) each
# dispatch on the node type. Both have a fallback for a user-registered rate
# function (a plain call rendering; ``None``, "unknown, skip the check"), so a
# built-in node missing from either would degrade silently rather than fail.

_LEAF_EXAMPLES = {
    "SpeciesNode": lambda N: N.SpeciesNode("A"),
    "ParamNode": lambda N: N.ParamNode("k"),
    "ConditionNode": lambda N: N.ConditionNode("T"),
    "ConstantNode": lambda N: N.ConstantNode(2.0),
}
# Bases no expression produces on its own.
_NODE_BASES = {"RateFunction", "_BinaryNode"}


def _builtin_node_examples():
    """One instance of every node class defined in ``core/nodes.py``: a leaf
    from ``_LEAF_EXAMPLES``, any other node with a constant in every child."""
    import dataclasses

    from aquakin.core import nodes as N

    classes, stack = set(), list(N.ASTNode.__subclasses__())
    while stack:
        cls = stack.pop()
        stack.extend(cls.__subclasses__())
        if cls.__module__ == N.__name__ and cls.__name__ not in _NODE_BASES:
            classes.add(cls)
    examples = []
    for cls in sorted(classes, key=lambda c: c.__name__):
        if cls.__name__ in _LEAF_EXAMPLES:
            examples.append(_LEAF_EXAMPLES[cls.__name__](N))
        else:
            n_children = len(dataclasses.fields(cls))
            examples.append(cls(*[N.ConstantNode(2.0)] * n_children))
    return examples


_BUILTIN_NODES = _builtin_node_examples()


def test_every_builtin_node_class_has_an_example():
    names = {type(node).__name__ for node in _BUILTIN_NODES}
    assert set(_LEAF_EXAMPLES) <= names
    assert {"AddNode", "MonodNode", "ArrheniusNode", "pHSwitchNode"} <= names


@pytest.mark.parametrize("node", _BUILTIN_NODES, ids=lambda n: type(n).__name__)
def test_every_builtin_node_has_its_own_latex(node):
    """A built-in node renders through its own branch of ``to_latex``, not the
    plain-call fallback meant for user-registered rate functions."""
    from aquakin.utils.latex import to_latex

    text = to_latex(node)
    name = getattr(node, "FUNCTION_NAME", None)
    if name is not None:
        assert not text.startswith(rf"\mathrm{{{name}}}\!\left("), text


@pytest.mark.parametrize("node", _BUILTIN_NODES, ids=lambda n: type(n).__name__)
def test_every_builtin_node_has_a_dimension_rule(node):
    """The dimensional audit infers a dimension for every built-in node whose
    children's dimensions are known, rather than skipping it as unknown."""
    from aquakin.utils.units import _Ctx, _infer, parse_units

    ctx = _Ctx(
        reaction="r",
        species_dim={"A": parse_units("g/m3")},
        param_dim={"k": parse_units("1/d")},
        condition_dim={"T": parse_units("K")},
        warnings=[],
    )
    assert _infer(node, ctx) is not None


_PH_INHIBIT_MODEL = """
model: {{name: ph_inhibit_order}}
species:
  - {{name: A, default_concentration: 1.0}}
conditions:
  - {{name: pH, default: 5.2}}
reactions:
  - name: R
    rate: "k * [A] * pH_inhibit({args})"
    parameters: {{k: {{value: 1.0, units: "1/d"}}}}
    stoichiometry: {{A: -1}}
"""


def test_ph_inhibit_with_swapped_literal_limits_is_refused(tmp_path):
    """pH_inhibit(6.0, 5.0) would be a hard step at the wrong pH (0.0 at pH 5.2,
    #1483): refused at load, and the order the message gives yields the Hill
    factor 1 / (1 + 10^(3 * (5.5 - 5.2))) at pH 5.2."""
    import aquakin
    from tests.helpers import write_yaml

    path = write_yaml(tmp_path, _PH_INHIBIT_MODEL.format(args="6.0, 5.0"))
    with pytest.raises(ValueError, match=r"pH_inhibit\(6.0, 5.0\) .* write pH_inhibit\(5.0, 6.0\)"):
        aquakin.load_model_from_file(path)
    (tmp_path / "fixed").mkdir()
    m = aquakin.load_model_from_file(
        write_yaml(tmp_path / "fixed", _PH_INHIBIT_MODEL.format(args="5.0, 6.0"))
    )
    rate = m.rates(m.default_concentrations(), m.default_parameters(), m.default_conditions().fields, 0)
    assert float(rate[0]) == pytest.approx(1.0 / (1.0 + 10.0 ** 0.9), rel=1e-12)


_ARRHENIUS_MODEL = """
model: {{name: arrhenius_scale}}
species:
  - {{name: A, units: mol/L, default_concentration: 1.0}}
conditions:
  - {{name: T, units: "{units}", default: {default}}}
reactions:
  - name: decay
    rate: "arrhenius(A0, Ea) * [A]"
    parameters:
      A0: {{value: 1.0e10, units: "1/s"}}
      Ea: {{value: 50000.0, units: "J/mol"}}
    stoichiometry: {{A: -1}}
"""


@pytest.mark.parametrize(
    ("units", "default"), [("degC", 20.0), ("celsius", 20.0), ("K", 293.15), ("", 293.15)]
)
def test_arrhenius_reads_a_celsius_T_in_kelvin(tmp_path, units, default):
    """A model declaring T in Celsius gets A exp(-Ea / (R (T + 273.15))) (#1476:
    it used to read 20 as 20 K, 2.6e-121 for 12.33); kelvin and an undeclared
    unit read T as given. All four are 20 °C, so all give the same rate."""
    import math

    import aquakin
    from tests.helpers import write_yaml

    m = aquakin.load_model_from_file(
        write_yaml(tmp_path, _ARRHENIUS_MODEL.format(units=units, default=default))
    )
    rate = m.rates(m.default_concentrations(), m.default_parameters(), m.default_conditions().fields, 0)
    expected = 1.0e10 * math.exp(-50000.0 / (8.314462618 * 293.15))
    assert float(rate[0]) == pytest.approx(expected, rel=1e-12)
    from aquakin.core.nodes import ArrheniusCelsiusNode

    celsius = units in ("degC", "celsius")
    assert isinstance(m.rate_asts[0].children()[0], ArrheniusCelsiusNode) is celsius
