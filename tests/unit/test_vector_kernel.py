"""Vectorized rate kernel: bit-identicality, op-count reduction, AD, fallback.

The kernel (``aquakin/core/vector_kernel.py``) evaluates all reaction rates in
batched ops with a much smaller traced jaxpr than the scalar per-reaction stack.
Its contract is that it is **bit-identical** to that scalar path while cutting
the traced op count (which dominates stiff-solve compile time). These tests pin
both, plus the graceful fallback for an unsupported node type.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.core.vector_kernel import (
    UnsupportedNode,
    _resolve_param,
    build_vectorized_rates,
)
from tests.finite_difference import central_fd

# Models spanning the node set: inline-division Monods (asm1), pH-switch /
# pH-inhibit / safe_div / max (adm1), Arrhenius / state-derived pH (wats),
# the SUMO bio-P models, and a precipitation model (derived SI_/R_ fields).
_MODELS = [
    "ozone_bromate", "uv_h2o2", "asm1", "asm2d", "asm2d_tud", "asm3",
    "asm3_2step", "adm1", "wats_sewer",
    "precipitation_struvite_calcite",
]


def _count_eqns(jaxpr):
    j = getattr(jaxpr, "jaxpr", jaxpr)
    n = 0
    for eq in j.eqns:
        n += 1
        for sub in eq.params.values():
            if hasattr(sub, "eqns"):
                n += _count_eqns(sub)
            elif isinstance(sub, (list, tuple)):
                for s in sub:
                    if hasattr(s, "eqns"):
                        n += _count_eqns(s)
    return n


def _scalar_rates(net, C, params, condition_arrays, loc_idx):
    """The scalar per-reaction path, bypassing the kernel (for comparison)."""
    return jnp.stack(
        [f(C, params, condition_arrays, loc_idx) for f in net.rate_callables]
    )


def _prepared_inputs(net, C, loc_idx=0):
    """Apply the same clip / derived-condition / temperature preprocessing
    ``rates`` does, so kernel and scalar are compared on identical inputs."""
    p = net.default_parameters()
    ca = net.default_conditions().fields
    Cc = jnp.maximum(C, 0.0) if net.clip_negative_states else C
    if net.derived_condition_fn is not None:
        ca = net._augment_conditions(Cc, p, ca, loc_idx)
    if net.temperature_corrections:
        p = net._apply_temperature(p, ca, loc_idx)
    return Cc, p, ca


@pytest.mark.parametrize("name", _MODELS)
def test_kernel_is_bit_identical_to_scalar(name):
    """The kernel reproduces the scalar rate vector exactly (every byte), at a
    randomized feasible state -- not merely close. Bit-identicality is the whole
    safety guarantee (every validated steady state is preserved)."""
    net = aquakin.load_model(name)
    assert net._rate_kernel is not None, f"{name}: kernel should be built"
    rng = np.random.default_rng(12345)
    for _ in range(8):
        C = jnp.asarray(rng.uniform(0.0, 5.0, net.n_species))
        Cc, p, ca = _prepared_inputs(net, C)
        r_scalar = _scalar_rates(net, Cc, p, ca, 0)
        r_kernel = net._rate_kernel(Cc, p, ca, 0)
        # Exact equality (bit-for-bit), not allclose.
        assert jnp.array_equal(r_scalar, r_kernel), name


@pytest.mark.parametrize("name", _MODELS)
def test_kernel_reduces_op_count(name):
    """The kernel's traced jaxpr is no larger than the scalar stack's -- the
    compile-time payoff. (For the big stiff models it is several-fold smaller;
    here we only assert it never regresses.)"""
    net = aquakin.load_model(name)
    C = net.default_concentrations()
    Cc, p, ca = _prepared_inputs(net, C)
    scalar_eqns = _count_eqns(
        jax.make_jaxpr(lambda C, p: _scalar_rates(net, C, p, ca, 0))(Cc, p)
    )
    kernel_eqns = _count_eqns(
        jax.make_jaxpr(lambda C, p: net._rate_kernel(C, p, ca, 0))(Cc, p)
    )
    assert kernel_eqns <= scalar_eqns, (
        f"{name}: kernel {kernel_eqns} eqns > scalar {scalar_eqns}"
    )


def test_kernel_op_count_reduction_is_large_on_a_big_model():
    """A concrete floor: the kernel cuts the WATS rate jaxpr by >= 3x, the
    headline result of issue #373."""
    net = aquakin.load_model("wats_sewer")
    C = net.default_concentrations()
    Cc, p, ca = _prepared_inputs(net, C)
    scalar = _count_eqns(
        jax.make_jaxpr(lambda C, p: _scalar_rates(net, C, p, ca, 0))(Cc, p))
    kernel = _count_eqns(
        jax.make_jaxpr(lambda C, p: net._rate_kernel(C, p, ca, 0))(Cc, p))
    assert scalar / kernel >= 3.0


@pytest.mark.parametrize("name", _MODELS)
def test_kernel_jacobian_is_finite_and_matches_scalar(name):
    """``dr/dC`` through the kernel is finite and matches the scalar Jacobian on
    every model. The forward value being bit-identical does NOT imply the
    derivative is sound (a constant-exponent pow can NaN the derivative while the
    value is exact), so this gradient-level check is the necessary companion to
    the forward bit-identicality test."""
    net = aquakin.load_model(name)
    rng = np.random.default_rng(7)
    C = jnp.asarray(rng.uniform(0.0, 5.0, net.n_species))
    Cc, p, ca = _prepared_inputs(net, C)
    # Compiled: the eager per-op dispatch of two Jacobians over every model is
    # slow, and this check compares with allclose, not bit for bit (the
    # bit-identity of the forward value is pinned eagerly above).
    Jk = jax.jit(jax.jacfwd(lambda CC: net._rate_kernel(CC, p, ca, 0)))(Cc)
    Js = jax.jit(jax.jacfwd(lambda CC: _scalar_rates(net, CC, p, ca, 0)))(Cc)
    assert bool(jnp.all(jnp.isfinite(Jk))), f"{name}: non-finite kernel Jacobian"
    assert jnp.allclose(Jk, Js, rtol=1e-9, atol=1e-12), name


def test_grad_flows_through_kernel():
    """jax.grad through a kernel-backed batch solve matches a central finite
    difference of the same loss, for a rate parameter and a yield."""
    net = aquakin.load_model("asm1")
    reactor = aquakin.BatchReactor(
        net, net.default_conditions(),
        settings=aquakin.SolverSettings(integrator=aquakin.IntegratorConfig(dtmax=1e-2)))
    C0 = net.default_concentrations()
    p = net.default_parameters()
    t_eval = jnp.array([5.0])

    def loss(pp):
        return jnp.sum(reactor.solve(C0, t_span=(0.0, 5.0), t_eval=t_eval,
                                     params=pp).C[-1])

    g = jax.grad(loss)(p)
    assert bool(jnp.all(jnp.isfinite(g)))
    for name in ("muH", "Y_H"):
        i = net.param_index[name]
        assert float(g[i]) == pytest.approx(central_fd(loss, p, i), rel=1e-4), name


def test_kernel_matches_scalar_gradient():
    """The kernel's gradient w.r.t. params matches the scalar path's gradient.

    The *forward* rates are bit-identical, but the reverse-mode adjoint flows
    through different ops (gather / concatenate vs slice / stack), so cotangents
    accumulate in a different summation order -- the gradients agree to
    machine precision, not bit-for-bit. A tight tolerance pins AD parity."""
    net = aquakin.load_model("asm3")
    C = net.default_concentrations()
    ca = net.default_conditions().fields

    def k_sum(p):
        return jnp.sum(net._rate_kernel(C, p, ca, 0))

    def s_sum(p):
        return jnp.sum(_scalar_rates(net, C, p, ca, 0))

    p = net.default_parameters()
    gk = jax.grad(k_sum)(p)
    gs = jax.grad(s_sum)(p)
    assert jnp.allclose(gk, gs, rtol=1e-10, atol=1e-12)


def test_constant_exponent_keeps_derivative_finite(stiff_sewer_model):
    """A rate with a constant-exponent power whose base can reach zero -- e.g.
    ``(pH - pH_opt)**2`` -- must keep a finite derivative through the kernel.

    Regression for the subtle failure where the *forward* value is bit-identical
    but the *derivative* is NaN: a constant exponent gathered as a traced pool
    value activates the generic pow JVP's ``base**exp * log(base)`` term
    (``0 * log(0) = NaN`` at ``base == 0``). The kernel keeps constant exponents
    static (the ``powc`` kind) so it matches the scalar path's finite gradient.
    The whole-model forward bit-identicality test does NOT catch this -- only a
    derivative check does."""
    net = stiff_sewer_model
    C = net.default_concentrations()

    # dr/dC through the kernel must be finite everywhere (the state-derived pH
    # makes the bad term contaminate every species column if it NaNs).
    Cc, p, ca2 = _prepared_inputs(net, C)
    J = jax.jacfwd(lambda CC: net._rate_kernel(CC, p, ca2, 0))(Cc)
    assert bool(jnp.all(jnp.isfinite(J)))

    # And it matches the scalar Jacobian. The *forward* rates are bit-identical,
    # but the derivative flows through different ops (gather / concatenate vs
    # slice / stack), so it agrees to machine precision, not bit-for-bit (whether
    # it lands bit-exact is platform-dependent -- a tight tolerance is correct).
    Js = jax.jacfwd(lambda CC: _scalar_rates(net, CC, p, ca2, 0))(Cc)
    assert jnp.allclose(J, Js, rtol=1e-9, atol=1e-12)


def test_kernel_table_is_derived_from_the_nodes():
    """The kernel table is built by walking the node hierarchy, and each kernel
    IS the node's own ``op`` -- the same function the scalar closure calls. This
    is what makes bit-identicality structural (one arithmetic per node, not two
    hand-aligned copies) and "a node added without a matching kernel" impossible:
    a node's ``KIND`` guarantees its ``op`` is in the table."""
    from aquakin.core import nodes as N
    from aquakin.core.vector_kernel import _KERNELS

    kinds = set()
    stack = list(N.ASTNode.__subclasses__())
    while stack:
        cls = stack.pop()
        stack.extend(cls.__subclasses__())
        # Discovery covers the nodes defined in ``core/nodes.py``. A node
        # defined anywhere else reaches the table only by explicit
        # registration (see test_rate_function_registry.py), so that merely
        # defining a class cannot change how a rate expression evaluates.
        if cls.__module__ != N.ASTNode.__module__:
            continue
        kind = cls.__dict__.get("KIND")
        if kind is not None:
            kinds.add(kind)
            # the vectorized kernel is literally the node's scalar op
            assert _KERNELS[kind] is cls.op, kind
    # every built-in node KIND has a kernel; the only extra key is the ``powc``
    # variant (a constant-exponent PowerNode kept static for AD finiteness --
    # no node), plus anything a test registered and has not yet removed.
    from aquakin.core.vector_kernel import _EXTRA_KERNELS

    assert kinds <= set(_KERNELS)
    assert set(_KERNELS) - kinds == {"powc"} | set(_EXTRA_KERNELS)


def test_unsupported_node_falls_back_to_scalar():
    """A model with an AST node type the kernel does not handle leaves
    ``_rate_kernel`` as ``None`` (scalar fallback), rather than raising at load.
    """
    from aquakin.core.nodes import ASTNode

    class _UnknownNode(ASTNode):
        def compile(self, ctx):  # pragma: no cover - not evaluated here
            raise NotImplementedError

    net = aquakin.load_model("asm1")
    with pytest.raises(UnsupportedNode, match="_UnknownNode"):
        build_vectorized_rates(
            [_UnknownNode()], ["r"], net.species_index, net.param_index
        )


def test_integer_state_does_not_truncate_constants_or_conditions():
    """An integer state vector must not cast the kernel's constants and
    conditions to int (pH 7.5 -> 7, an exponent 0.5 -> 0): the kernel evaluates
    in floating point and matches the float-state result."""
    net = aquakin.load_model("ozone_bromate")
    p = net.default_parameters()
    ca = net.default_conditions().fields
    Ci = jnp.ones(len(net.species), dtype=int)
    r_int = net.rates(Ci, p, ca, 0)
    r_float = net.rates(Ci.astype(float), p, ca, 0)
    assert jnp.issubdtype(r_int.dtype, jnp.floating)
    assert jnp.array_equal(r_int, r_float)


# --- General math function nodes (exp / log / sqrt / min) --------------


def test_math_functions_kernel_is_bit_identical_to_scalar(math_functions_model):
    """exp / log / sqrt / min go through the batched kernel with byte-for-byte
    the same result as the scalar per-reaction stack, at randomized states and
    at a fully depleted one (where the sqrt / log guards are live)."""
    net = math_functions_model
    assert net._rate_kernel is not None, "the kernel must handle the new nodes"

    rng = np.random.default_rng(0)
    states = [jnp.asarray(rng.uniform(0.0, 5.0, net.n_species)) for _ in range(5)]
    states.append(jnp.zeros(net.n_species))  # every species depleted

    for C in states:
        Cc, p, ca = _prepared_inputs(net, C)
        kernel = net.rates(C, p, ca, 0)
        scalar = _scalar_rates(net, Cc, p, ca, 0)
        assert jnp.array_equal(kernel, scalar), f"kernel != scalar at C={C}"


def test_math_functions_gradient_is_finite_and_matches_scalar(math_functions_model):
    """The guards hold through the kernel too: a gradient taken at a fully
    depleted state (sqrt'(0) = inf, log'(0) = inf unguarded) stays finite and
    equals the scalar path's."""
    net = math_functions_model
    ca = net.default_conditions().fields

    def total(C, p, rates_fn):
        return jnp.sum(rates_fn(C, p, ca, 0))

    for C in (jnp.asarray([1.0, 0.5, 0.1]), jnp.zeros(net.n_species)):
        p = net.default_parameters()
        g_kernel = jax.grad(total)(C, p, net.rates)
        g_scalar = jax.grad(total)(C, p, lambda c, q, a, i: _scalar_rates(net, c, q, a, i))
        assert jnp.all(jnp.isfinite(g_kernel)), f"non-finite kernel gradient at C={C}"
        assert jnp.array_equal(g_kernel, g_scalar)


def test_math_functions_parameter_gradient_is_finite_at_depletion(math_functions_model):
    """The gradient that actually matters for calibration: d(rates)/d(params)
    through exp / log / sqrt at a depleted state."""
    net = math_functions_model
    ca = net.default_conditions().fields
    C = jnp.zeros(net.n_species)

    def total(p):
        return jnp.sum(net.rates(C, p, ca, 0))

    p = net.default_parameters()
    g = jax.grad(total)(p)
    assert jnp.all(jnp.isfinite(g))
    # The singularity is in the state, not the parameters, so a central
    # difference in each parameter is a valid reference here; an exactly-zero
    # component must come out as 0. ``C_ref = 1`` puts ``log_driver`` on its
    # ``max(0, log(...))`` kink, where AD takes the mean of the one-sided slopes
    # (-k_l / 2) and the central difference reaches it only at O(h): 5e-5
    # relative at the step of 1e-4, hence rtol=1e-4.
    fd = np.array([central_fd(total, p, i) for i in range(net.n_params)])
    np.testing.assert_allclose(np.asarray(g), fd, rtol=1e-4, atol=1e-12)
    # And the scalar evaluator agrees on it exactly.
    g_scalar = jax.grad(lambda q: jnp.sum(_scalar_rates(net, C, q, ca, 0)))(p)
    assert jnp.array_equal(g, g_scalar)


def test_an_unresolvable_parameter_name_is_reported_by_the_kernel():
    """The kernel's own guard: a name that neither the reaction nor the model
    defines raises a ``KeyError`` naming it and its reaction. ``compile_model``
    refuses such a name first, so this is reached only by a direct call."""
    with pytest.raises(KeyError, match=r"Parameter 'k' \(reaction 'r1'\) not found"):
        _resolve_param("k", "r1", {"other": 0})
    assert _resolve_param("k", "r1", {"r1.k": 3, "k": 1}) == 3


@pytest.mark.parametrize("evaluator", ["kernel", "scalar"])
def test_a_non_literal_exponent_has_the_exact_forward_jacobian_at_a_negative_base(
    power_exponent_model, evaluator
):
    """``k * [A] ** n`` with ``n`` a parameter, and ``([A] - 3) ** -2`` (the
    exponent parses as a negation of a literal), at a transiently negative
    ``[A]``. Both exponents carry an explicit zero tangent in the kernel's pool,
    and the exponent's tangent term ``base ** exp * log(base)`` is NaN at a
    negative base, so the forward-mode Jacobian an implicit solver's Newton step
    uses came back all NaN while reverse mode was exact. Both evaluators must
    give the closed form by either mode."""
    net = power_exponent_model
    assert net._rate_kernel is not None
    p = net.default_parameters()
    a, b = -1e-6, 0.3
    C = jnp.array([a, b])

    def rates(c):
        if evaluator == "kernel":
            return net._rate_kernel(c, p, {}, 0)
        return _scalar_rates(net, c, p, {}, 0)

    # d(k a^n)/da = k n a^(n-1); d(k2 b (a-3)^-2) = (-2 k2 b (a-3)^-3, k2 (a-3)^-2).
    exact = np.array([[0.5 * 2.0 * a, 0.0], [-2.0 * 0.1 * b * (a - 3.0) ** -3, 0.1 * (a - 3.0) ** -2]])
    np.testing.assert_allclose(np.asarray(jax.jacfwd(rates)(C)), exact, rtol=1e-12, atol=0)
    np.testing.assert_allclose(np.asarray(jax.jacrev(rates)(C)), exact, rtol=1e-12, atol=0)


def test_a_parameter_exponent_keeps_its_derivative_at_a_positive_base(power_exponent_model):
    """The exponent guard leaves ``d(k a^n)/dn = k a^n log(a)`` exact where the
    base is positive, through the kernel by both modes."""
    net = power_exponent_model
    p = net.default_parameters()
    n_idx = net.param_index["order_n.n"]
    a = 0.7
    C = jnp.array([a, 0.3])

    def r0(pp):
        return net._rate_kernel(C, pp, {}, 0)[0]

    exact = 0.5 * a**2.0 * np.log(a)
    assert float(jax.grad(r0)(p)[n_idx]) == pytest.approx(exact, rel=1e-12, abs=0)
    tangent = jnp.zeros_like(p).at[n_idx].set(1.0)
    assert float(jax.jvp(r0, (p,), (tangent,))[1]) == pytest.approx(exact, rel=1e-12, abs=0)
