"""Integration tests: batch reactor against analytical first-order decay."""

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.integrate import StepBudgetError


def test_x64_enabled():
    assert jax.config.x64_enabled


def test_first_order_decay_matches_analytical(simple_model):
    conditions = aquakin.SpatialConditions.uniform(1, T=293.15)
    reactor = aquakin.BatchReactor(simple_model, conditions)
    C0 = jnp.asarray([1.0, 0.0])
    params = simple_model.default_parameters()
    k = float(params[0])
    t_eval = jnp.linspace(0.0, 20.0, 21)

    sol = reactor.solve(C0, params=params, t_span=(0.0, 20.0), t_eval=t_eval)

    analytical_A = jnp.exp(-k * t_eval)
    analytical_B = 1.0 - analytical_A

    assert jnp.allclose(sol.C_named("A"), analytical_A, atol=1e-5, rtol=1e-4)
    assert jnp.allclose(sol.C_named("B"), analytical_B, atol=1e-5, rtol=1e-4)


def test_max_steps_is_exposed_and_enforced(simple_model):
    # max_steps is now a constructor knob on BatchReactor (it used to be hardwired
    # to 100k in _run_diffeqsolve). A budget far too small must make the solve
    # raise; the generous default completes.
    conditions = aquakin.SpatialConditions.uniform(1, T=293.15)
    C0 = jnp.asarray([1.0, 0.0])
    params = simple_model.default_parameters()
    t_eval = jnp.linspace(0.0, 20.0, 21)

    r_tight = aquakin.BatchReactor(
        simple_model, conditions,
        settings=aquakin.SolverSettings(integrator=aquakin.IntegratorConfig(max_steps=2)))
    assert r_tight.max_steps == 2
    with pytest.raises(RuntimeError, match=r"step budget \(max_steps=2\)"):
        r_tight.solve(C0, params=params, t_span=(0.0, 20.0), t_eval=t_eval)

    r_ok = aquakin.BatchReactor(
        simple_model, conditions,
        settings=aquakin.SolverSettings(integrator=aquakin.IntegratorConfig(max_steps=100_000)))
    sol = r_ok.solve(C0, params=params, t_span=(0.0, 20.0), t_eval=t_eval)
    assert jnp.all(jnp.isfinite(sol.C))


def test_conditions_uniform_defaults_to_one_location():
    """SpatialConditions.uniform defaults n_locations=1 for the batch case."""
    c = aquakin.SpatialConditions.uniform(T=293.15, pH=7.5)
    assert c.n_locations == 1
    assert float(c.fields["T"][0]) == 293.15
    # Explicit n_locations still works.
    assert aquakin.SpatialConditions.uniform(3, T=293.15).n_locations == 3


def test_solve_defaults_params_to_model_defaults(simple_model):
    """reactor.solve(C0, t_span=...) uses model.default_parameters() when
    params is omitted, matching an explicit pass."""
    conditions = aquakin.SpatialConditions.uniform(T=293.15)
    reactor = aquakin.BatchReactor(simple_model, conditions)
    C0 = jnp.asarray([1.0, 0.0])
    t_eval = jnp.linspace(0.0, 20.0, 21)

    auto = reactor.solve(C0, t_span=(0.0, 20.0), t_eval=t_eval)
    explicit = reactor.solve(
        C0, params=simple_model.default_parameters(), t_span=(0.0, 20.0), t_eval=t_eval
    )
    assert jnp.allclose(auto.C, explicit.C)


def test_solve_requires_t_span(simple_model):
    """Omitting t_span is a clear error, not a silent misbinding. It is a
    required positional argument, so Python itself raises TypeError naming it."""
    reactor = aquakin.BatchReactor(
        simple_model, aquakin.SpatialConditions.uniform(T=293.15)
    )
    with pytest.raises(TypeError, match="t_span"):
        reactor.solve(jnp.asarray([1.0, 0.0]))
    # Passing None explicitly gets past the signature and is refused by name.
    with pytest.raises(ValueError, match=r"t_span=\(t_start, t_end\) is required"):
        reactor.solve(jnp.asarray([1.0, 0.0]), t_span=None)


def test_solve_positional_tuple_is_t_span_not_params(simple_model):
    """The former footgun: ``solve(C0, (0, 20))`` now binds the tuple to t_span
    (its 2nd positional argument), so the common call just works. params is
    keyword-only, so a t_span tuple can no longer land in it."""
    reactor = aquakin.BatchReactor(
        simple_model, aquakin.SpatialConditions.uniform(T=293.15)
    )
    # The positional tuple is t_span -> the solve runs (no shape error).
    sol = reactor.solve(jnp.asarray([1.0, 0.0]), (0.0, 20.0))
    assert float(sol.t[-1]) == 20.0
    # t_eval is the 3rd positional; params is keyword-only, so it lives past it.
    sol = reactor.solve(jnp.asarray([1.0, 0.0]), (0.0, 20.0),
                        jnp.linspace(0.0, 20.0, 5))
    assert sol.t.shape == (5,)
    # A 4th positional argument (where params used to sit) is now a TypeError --
    # params can only arrive by keyword, so it can never swallow a t_span tuple.
    with pytest.raises(TypeError, match="takes from 3 to 4 positional arguments"):
        reactor.solve(jnp.asarray([1.0, 0.0]), (0.0, 20.0),
                      jnp.linspace(0.0, 20.0, 5),
                      simple_model.default_parameters())


def test_grad_through_solve_matches_closed_form(simple_model):
    """``jax.grad`` through the solve gives the closed-form gradient.

    With ``B(t) = 1 - exp(-k t)`` the loss ``sum_t B(t)**2`` has
    ``dL/dk = sum_t 2 B(t) t exp(-k t)``.
    """
    conditions = aquakin.SpatialConditions.uniform(1, T=293.15)
    reactor = aquakin.BatchReactor(simple_model, conditions)
    C0 = jnp.asarray([1.0, 0.0])
    t_eval = jnp.linspace(0.0, 10.0, 11)

    def loss(params):
        sol = reactor.solve(C0, params=params, t_span=(0.0, 10.0), t_eval=t_eval)
        return jnp.sum(sol.C_named("B") ** 2)

    params = simple_model.default_parameters()
    g = jax.grad(loss)(params)
    assert jnp.all(jnp.isfinite(g))

    k = float(params[0])
    decay = jnp.exp(-k * t_eval)
    expected = float(jnp.sum(2.0 * (1.0 - decay) * t_eval * decay))
    # The forward solve matches the closed form to rtol 1e-4 (see above); the
    # gradient through the same adaptive solve is held to a decade looser.
    assert float(g[0]) == pytest.approx(expected, rel=1e-3)


def test_C0_shape_validated(simple_model):
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    with pytest.raises(ValueError, match=r"C0 has shape \(1,\), expected \(2,\)"):
        reactor.solve(jnp.asarray([1.0]), (0.0, 1.0))


def test_t_span_must_be_ascending(simple_model):
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    with pytest.raises(ValueError, match="t_span end must exceed start"):
        reactor.solve(jnp.asarray([1.0, 0.0]), (1.0, 1.0))
    with pytest.raises(ValueError, match="t_span end must exceed start"):
        reactor.solve(jnp.asarray([1.0, 0.0]), (2.0, 1.0))


def test_t_eval_out_of_span_rejected(simple_model):
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    C0, p = jnp.asarray([1.0, 0.0]), simple_model.default_parameters()
    with pytest.raises(ValueError, match="t_eval must lie within t_span"):   # below t0
        reactor.solve(C0, (0.0, 10.0), params=p, t_eval=jnp.asarray([-1.0, 5.0]))
    with pytest.raises(ValueError, match="t_eval must lie within t_span"):   # above t1
        reactor.solve(C0, (0.0, 10.0), params=p, t_eval=jnp.asarray([5.0, 11.0]))


def test_t_eval_must_be_ascending(simple_model):
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    C0, p = jnp.asarray([1.0, 0.0]), simple_model.default_parameters()
    with pytest.raises(ValueError, match="t_eval must be strictly ascending"):   # not ascending
        reactor.solve(C0, (0.0, 10.0), params=p, t_eval=jnp.asarray([5.0, 2.0, 8.0]))
    with pytest.raises(ValueError, match="t_eval must be strictly ascending"):   # repeated (not strictly ascending)
        reactor.solve(C0, (0.0, 10.0), params=p, t_eval=jnp.asarray([2.0, 2.0]))


def test_t_eval_valid_accepted(simple_model):
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    C0, p = jnp.asarray([1.0, 0.0]), simple_model.default_parameters()
    sol = reactor.solve(C0, (0.0, 10.0), params=p, t_eval=jnp.linspace(0.0, 10.0, 6))
    assert jnp.all(jnp.isfinite(sol.C))


def test_uniform_rejects_zero_locations():
    with pytest.raises(ValueError, match="n_locations must be >= 1"):
        aquakin.SpatialConditions.uniform(0, T=293.15)


def test_missing_required_condition_rejected(simple_model):
    # simple_model requires 'T'; passing nothing must fail.
    with pytest.raises(ValueError, match=r"missing required fields: \['T'\]"):
        aquakin.BatchReactor(simple_model, aquakin.SpatialConditions(fields={}))


def test_ozone_bromate_runs():
    model = aquakin.load_model("ozone_bromate")
    conditions = aquakin.SpatialConditions.uniform(
        1, pH=7.5, OH_scavenging=5.0e4
    )
    atol = model.atol({"OH": 1e-20}, default=1e-12)
    reactor = aquakin.BatchReactor(model, conditions, settings=aquakin.SolverSettings(atol=atol))
    C0 = model.concentrations({"Br-": 1e-5, "O3": 1e-4})
    sol = reactor.solve(
        C0,
        t_span=(0.0, 600.0),
        t_eval=jnp.linspace(0.0, 600.0, 11),
        params=model.default_parameters(),
    )
    # Ozone should decrease monotonically.
    o3 = sol.C_named("O3")
    assert jnp.all(jnp.diff(o3) <= 1e-12)
    # Bromate should be non-negative.
    bro3 = sol.C_named("BrO3-")
    assert jnp.all(bro3 >= -1e-15)


def test_solve_chemistry_helper_matches_analytical_and_scales(simple_model):
    """The shared _common.solve_chemistry factory (used by every reactor) must
    reproduce first-order decay, and rate_scale must linearly scale the rate
    (the PFR's 1/velocity device): a span of 2*T at scale 0.5 equals a span of
    T at scale 1."""
    import diffrax

    from aquakin.integrate._common import solve_chemistry

    net = simple_model
    cond = aquakin.SpatialConditions.uniform(1, T=293.15).fields
    C0 = jnp.asarray([1.0, 0.0])
    p = net.default_parameters()
    k = float(p[0])
    T = 8.0
    kw = dict(cond_fn=lambda t: cond, rtol=1e-8, atol=1e-10)

    sol = solve_chemistry(net, C0, p, saveat=diffrax.SaveAt(ts=jnp.asarray([T])),
                          t0=0.0, t1=T, **kw)
    assert float(sol.ys[-1, 0]) == pytest.approx(float(jnp.exp(-k * T)), rel=1e-5)

    # rate_scale=0.5 over 2T reaches the same state as scale=1 over T.
    sol_scaled = solve_chemistry(net, C0, p, rate_scale=0.5,
                                 saveat=diffrax.SaveAt(ts=jnp.asarray([2 * T])),
                                 t0=0.0, t1=2 * T, **kw)
    assert float(sol_scaled.ys[-1, 0]) == pytest.approx(float(sol.ys[-1, 0]), rel=1e-5)


def test_batch_step_ceiling_gives_friendly_error(simple_model):
    """A BatchReactor that hits the integrator step budget re-raises with a
    domain-level remedy (loosen rtol / raise max_steps), not a raw Equinox
    runtime traceback -- the catch works through the reactor's jitted solve."""
    net = simple_model
    cond = aquakin.SpatialConditions.uniform(T=293.15)
    reactor = aquakin.BatchReactor(
        net, cond, settings=aquakin.SolverSettings(
            integrator=aquakin.IntegratorConfig(max_steps=1),
        ))
    with pytest.raises(RuntimeError, match="step budget"):
        reactor.solve(net.concentrations(A=1.0), t_span=(0.0, 1000.0),
                      t_eval=jnp.linspace(0.0, 1000.0, 50))


def test_forward_mode_through_default_adjoint_gives_friendly_error(simple_model):
    """A direct jax.jacfwd / jax.jvp through a default reactor re-raises with a
    domain-level remedy naming the reactor's forward-mode ``diff=`` config (the
    real constructor argument, not a nonexistent ``adjoint=``), not JAX's raw
    "custom_vjp function" message -- the default RecursiveCheckpointAdjoint is
    reverse-only, and the cure is otherwise undiscoverable from the error."""
    conditions = aquakin.SpatialConditions.uniform(1, T=293.15)
    reactor = aquakin.BatchReactor(simple_model, conditions)  # default adjoint
    C0 = jnp.asarray([1.0, 0.0])
    p = simple_model.default_parameters()

    def out(z):
        return reactor.solve(C0, params=p.at[0].set(z[0]), t_span=(0.0, 10.0)).C[-1, 1]

    with pytest.raises(RuntimeError, match="cannot flow through") as exc:
        jax.jacfwd(out)(jnp.asarray([0.3]))
    msg = str(exc.value)
    assert 'diff=aquakin.DifferentiationConfig(mode="forward", method="through_solve")' in msg
    assert "ad_mode" not in msg and "adjoint=" not in msg
    # The raw JAX message must not leak through.
    assert "custom_vjp function." not in msg


def test_forward_adjoint_enables_forward_mode_through_batch(simple_model):
    """Building the reactor with a forward-mode ``diff=`` config makes the same
    forward-mode solve differentiable (the cure the friendly error points to),
    while reverse mode through the default adjoint is unaffected, and the two
    routes agree.

    Both derivatives are checked against the closed form: with
    ``B(t) = 1 - exp(-k t)``, ``dB(10)/dk = 10 exp(-10 k) = 10 exp(-3)`` at
    ``k = 0.3``."""
    conditions = aquakin.SpatialConditions.uniform(1, T=293.15)
    C0 = jnp.asarray([1.0, 0.0])
    p = simple_model.default_parameters()

    fwd = aquakin.BatchReactor(
        simple_model, conditions,
        settings=aquakin.SolverSettings(
            diff=aquakin.DifferentiationConfig(mode="forward", method="through_solve"),
        ))

    def out(z):
        return fwd.solve(C0, params=p.at[0].set(z[0]), t_span=(0.0, 10.0)).C[-1, 1]

    expected = 10.0 * float(jnp.exp(-3.0))
    J = jax.jacfwd(out)(jnp.asarray([0.3]))
    # The forward solve matches the closed form to rtol 1e-4; its derivative is
    # held a decade looser, as in test_grad_through_solve_matches_closed_form.
    assert float(J[0]) == pytest.approx(expected, rel=1e-3)

    # Reverse mode through a fresh default reactor still works.
    rev = aquakin.BatchReactor(simple_model, conditions)
    g = jax.grad(lambda z: rev.solve(
        C0, params=p.at[0].set(z[0]), t_span=(0.0, 10.0)).C[-1, 1])(jnp.asarray([0.3]))
    assert float(g[0]) == pytest.approx(expected, rel=1e-3)
    # The two AD routes through the same solve agree.
    np.testing.assert_allclose(np.asarray(J), np.asarray(g), rtol=1e-8)


def test_dtmax_native_time_unit_warns_when_time_unit_rescales(simple_model):
    """dtmax is always in native time, but time_unit rescales t_span/t_eval, so
    setting both couples them loosely. solve() warns to flag the mismatch."""
    conditions = aquakin.SpatialConditions.uniform(1, T=293.15)
    C0 = jnp.asarray([1.0, 0.0])
    reactor = aquakin.BatchReactor(
        simple_model, conditions, settings=aquakin.SolverSettings(
            integrator=aquakin.IntegratorConfig(dtmax=0.1),
        )
    )
    # simple_model is in seconds; requesting minutes rescales the times.
    with pytest.warns(UserWarning, match="dtmax.*native time unit"):
        reactor.solve(C0, t_span=(0.0, 10.0), time_unit="min")


def test_dtmax_no_warning_without_time_unit_or_dtmax(simple_model, recwarn):
    """No warning when the solve is in native units, or when dtmax is unset."""
    conditions = aquakin.SpatialConditions.uniform(1, T=293.15)
    C0 = jnp.asarray([1.0, 0.0])

    # dtmax set, but native units (no time_unit): no coupling, no warning.
    capped = aquakin.BatchReactor(
        simple_model, conditions, settings=aquakin.SolverSettings(
            integrator=aquakin.IntegratorConfig(dtmax=0.1),
        )
    )
    capped.solve(C0, t_span=(0.0, 10.0))
    # non-native time_unit, but no dtmax: nothing to be off, no warning.
    plain = aquakin.BatchReactor(simple_model, conditions)
    plain.solve(C0, t_span=(0.0, 10.0), time_unit="min")
    assert not [w for w in recwarn.list if "dtmax" in str(w.message)]


def test_tightening_rtol_tightens_the_default_atol(simple_model):
    """With ``atol`` left to its default, ``rtol=1e-10`` holds a decay that
    starts four decades below the model's reference concentration to about
    that accuracy: the default absolute floor follows ``rtol`` rather than
    staying at 1e-6 of the reference, which would bind here."""
    conditions = aquakin.SpatialConditions.uniform(1, T=293.15)
    reactor = aquakin.BatchReactor(
        simple_model, conditions, settings=aquakin.SolverSettings(rtol=1e-10)
    )
    params = simple_model.default_parameters()
    k = float(params[0])
    t_eval = jnp.linspace(0.0, 20.0, 21)
    sol = reactor.solve(jnp.asarray([1e-4, 0.0]), params=params, t_span=(0.0, 20.0), t_eval=t_eval)
    # Measured 1.5e-10 with the floor following rtol, 2.1e-8 with it fixed.
    np.testing.assert_allclose(sol.C_named("A"), 1e-4 * jnp.exp(-k * t_eval), rtol=1e-9, atol=0)


_ORDER5 = aquakin.SolverSettings(rtol=1e-6, integrator=aquakin.IntegratorConfig(order=5))


@pytest.fixture(scope="module")
def order5_reactor(simple_model):
    """A batch reactor on ``A -> B`` (k = 0.1) integrated with Kvaerno5."""
    return aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(T=293.15),
                                settings=_ORDER5)


def test_order5_values_at_t_eval_are_held_to_rtol(order5_reactor):
    """With ``order=5`` a ``t_eval`` value is a step end, not a cubic-Hermite
    read between Kvaerno5's large steps: on 41 points ``A = exp(-k t)`` within
    a decade of ``rtol``. It used to be off by 5.7e-5 at ``rtol=1e-6``."""
    te = jnp.linspace(0.0, 20.0, 41)
    sol = order5_reactor.solve(jnp.asarray([1.0, 0.0]), (0.0, 20.0), te)
    np.testing.assert_allclose(np.asarray(sol.C[:, 0]), np.exp(-0.1 * np.asarray(te)), rtol=1e-5)


def test_order5_values_at_t_eval_with_events_are_held_to_rtol(order5_reactor):
    """The located-event path reads ``t_eval`` from its dense output, so with
    ``order=5`` it lands on the grid too: an identity time event leaves
    ``A = exp(-k t)`` on every point within a decade of ``rtol``."""
    te = jnp.linspace(0.0, 20.0, 41)
    ev = aquakin.Event(at_times=[7.0], name="noop")
    sol = order5_reactor.solve(jnp.asarray([1.0, 0.0]), (0.0, 20.0), te, events=[ev])
    np.testing.assert_allclose(np.asarray(sol.C[:, 0]), np.exp(-0.1 * np.asarray(te)), rtol=1e-5)


def test_order5_sensitivity_at_t_eval_is_held_to_rtol(order5_reactor):
    """The forward sensitivity with ``order=5`` lands on its save grid too:
    ``dA/dk = -t exp(-k t)`` on 41 points within a decade of ``rtol`` (it was
    off by 3e-5 at ``rtol=1e-6``)."""
    te = jnp.linspace(0.0, 20.0, 41)
    params = order5_reactor.model.default_parameters()
    _, S = order5_reactor.solve_sensitivity(
        jnp.asarray([1.0, 0.0]), (0.0, 20.0), te, params=params, sens_params=[0])
    t = np.asarray(te)
    np.testing.assert_allclose(np.asarray(S[1:, 0, 0]), -t[1:] * np.exp(-0.1 * t[1:]), rtol=1e-5)


@pytest.mark.parametrize("scale", [1e-2, 1e-5, 1e-8])
def test_default_atol_follows_a_start_below_the_reference(reference_one_model, scale):
    """A decay started ``scale`` times below the model's reference
    concentration is solved to the accuracy ``rtol`` gives at the reference
    (issue #1472), on the plain solve, the located-event solve and the forward
    sensitivity alike: the default absolute floor is lowered with the start.
    With the floor fixed at ``rtol`` times the reference, the error was 2.4e-3
    at 1e-2 and 0.45 at 1e-5 and below."""
    reactor = aquakin.BatchReactor(reference_one_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    params = reference_one_model.default_parameters()
    k = float(params[0])
    t_eval = jnp.linspace(0.0, 50.0, 11)
    C0 = jnp.asarray([scale, 0.0])
    exact = scale * np.exp(-k * np.asarray(t_eval))
    plain = reactor.solve(C0, (0.0, 50.0), t_eval)
    evented = reactor.solve(C0, (0.0, 50.0), t_eval, events=[aquakin.Event(at_times=[25.0])])
    sens_sol, S = reactor.solve_sensitivity(
        C0, (0.0, 50.0), t_eval, params=params, sens_params=["A_to_B.k"]
    )
    # rtol=1e-6 gives a measured 4.1e-5 here at every scale (the global error
    # accumulates over ~100 steps); 2e-4 leaves a factor of five.
    for sol in (plain, evented, sens_sol):
        np.testing.assert_allclose(sol.C_named("A"), exact, rtol=2e-4, atol=0)
    dA_dk = -np.asarray(t_eval) * exact
    np.testing.assert_allclose(S[1:, 0, 0], dA_dk[1:], rtol=2e-3, atol=0)


def test_default_atol_is_unchanged_for_a_start_at_the_reference_scale(simple_model):
    """A start whose largest entry is at or above the reference scale is
    solved with the resolved floor itself: the solve is bit-identical to one
    given that floor explicitly."""
    conditions = aquakin.SpatialConditions.uniform(1, T=293.15)
    default = aquakin.BatchReactor(simple_model, conditions)
    explicit = aquakin.BatchReactor(
        simple_model, conditions, settings=aquakin.SolverSettings(atol=default.atol)
    )
    t_eval = jnp.linspace(0.0, 20.0, 5)
    for C0 in ([1.0, 0.0], [3.0, 0.5]):
        a = default.solve(jnp.asarray(C0), (0.0, 20.0), t_eval).C
        b = explicit.solve(jnp.asarray(C0), (0.0, 20.0), t_eval).C
        np.testing.assert_array_equal(a, b)


def _loose_decay_reactor(simple_model, **settings):
    """A batch reactor on ``A -> B`` at ``rtol=1e-2`` unless ``settings`` says otherwise."""
    settings.setdefault("rtol", 1e-2)
    return aquakin.BatchReactor(
        simple_model,
        aquakin.SpatialConditions.uniform(1, T=293.15),
        settings=aquakin.SolverSettings(**settings),
    )


def test_an_atol_set_after_a_solve_is_used_by_the_next_solve(simple_model):
    """Setting ``reactor.atol`` after a first solve changes the next one (issue
    #1486): it equals, bit for bit, the solve of a reactor built with that
    ``atol``, and differs from the first. The first ``atol`` used to stay in
    the compile-cache key, and the result did not move."""
    C0, span = jnp.asarray([1.0, 0.0]), (0.0, 20.0)
    reactor = _loose_decay_reactor(simple_model)
    first = reactor.solve(C0, span).C
    reactor.atol = [1e-12, 1e-12]
    later = reactor.solve(C0, span).C
    built = _loose_decay_reactor(simple_model, atol=[1e-12, 1e-12]).solve(C0, span).C
    np.testing.assert_array_equal(later, built)
    assert abs(float(later[-1, 0] - first[-1, 0])) > 1e-5


def test_a_defaulted_atol_follows_a_later_rtol(simple_model):
    """With ``atol`` defaulted, setting ``reactor.rtol`` after a solve moves
    the floor with it (issue #1486): the reactor's ``atol`` and its next solve
    equal those of a reactor built at the new ``rtol``, which holds the decay
    to ``exp(-k t)`` within a decade of it. The floor used to stay at the old
    ``rtol`` (1e-2 of the reference), and the error stayed at 2.9e-9."""
    C0, span = jnp.asarray([1.0, 0.0]), (0.0, 20.0)
    reactor = _loose_decay_reactor(simple_model)
    reactor.solve(C0, span)
    reactor.rtol = 1e-10
    built = _loose_decay_reactor(simple_model, rtol=1e-10)
    np.testing.assert_array_equal(reactor.atol, built.atol)
    later = reactor.solve(C0, span).C
    np.testing.assert_array_equal(later, built.solve(C0, span).C)
    assert float(later[-1, 0]) == pytest.approx(np.exp(-0.1 * 20.0), rel=1e-9, abs=0)


def test_an_explicit_atol_stays_as_set_when_rtol_changes(simple_model):
    """An ``atol`` the reactor was given is kept through a later ``rtol``
    change, and setting ``atol = None`` returns it to the default floor at the
    current ``rtol``, lowered for a small start as at construction."""
    reactor = _loose_decay_reactor(simple_model, atol=1e-7)
    reactor.rtol = 1e-6
    np.testing.assert_array_equal(reactor.atol, np.full(2, 1e-7))
    assert reactor.atol_reference_scale is None
    reactor.atol = None
    built = _loose_decay_reactor(simple_model, rtol=1e-6)
    np.testing.assert_array_equal(reactor.atol, built.atol)
    assert reactor.atol_reference_scale == built.atol_reference_scale == 1.0


def test_an_atol_of_the_wrong_shape_is_refused_where_it_is_set(simple_model):
    """Assigning an ``atol`` that does not fit the state raises at once, and
    the reactor keeps the one it had."""
    reactor = _loose_decay_reactor(simple_model, atol=1e-7)
    with pytest.raises(ValueError, match=r"atol array must have shape \(2,\)"):
        reactor.atol = [1e-8, 1e-8, 1e-8]
    np.testing.assert_array_equal(reactor.atol, np.full(2, 1e-7))


def test_a_defaulted_atol_first_read_under_jit_stays_concrete(simple_model):
    """A defaulted ``atol`` re-resolved first inside ``jax.jit`` (after an
    ``rtol`` change) is resolved to a concrete array, so the eager solve after
    it runs, and both equal a reactor built at that ``rtol``."""
    C0, span = jnp.asarray([1.0, 0.0]), (0.0, 20.0)
    reactor = _loose_decay_reactor(simple_model)
    reactor.rtol = 1e-8
    traced = jax.jit(lambda c: reactor.solve(c, span).C)(C0)
    built = _loose_decay_reactor(simple_model, rtol=1e-8)
    np.testing.assert_array_equal(reactor.atol, built.atol)
    np.testing.assert_allclose(traced, built.solve(C0, span).C, rtol=1e-12)
    np.testing.assert_array_equal(reactor.solve(C0, span).C, built.solve(C0, span).C)


def test_an_rtol_set_after_a_sensitivity_solve_is_used_by_the_next(simple_model):
    """Setting ``reactor.rtol`` after ``solve_sensitivity`` changes the next
    call (issue #1639): state and sensitivity equal, bit for bit, those of a
    reactor built at that ``rtol``, and match the closed forms ``exp(-k t)``
    and ``-t exp(-k t)`` within a decade or two of it. The sensitivity solve
    compiled at the first ``rtol`` (1e-2) used to be reused, leaving errors
    of 1.2e-4 (state) and 3.4e-3 (sensitivity)."""
    C0, span = jnp.asarray([1.0, 0.0]), (0.0, 10.0)
    params = simple_model.default_parameters()
    k = float(params[0])
    reactor = _loose_decay_reactor(simple_model)
    reactor.solve_sensitivity(C0, span, params=params, sens_params=["A_to_B.k"])
    reactor.rtol = 1e-10
    sol, S = reactor.solve_sensitivity(C0, span, params=params, sens_params=["A_to_B.k"])
    built_sol, built_S = _loose_decay_reactor(simple_model, rtol=1e-10).solve_sensitivity(
        C0, span, params=params, sens_params=["A_to_B.k"]
    )
    np.testing.assert_array_equal(sol.C, built_sol.C)
    np.testing.assert_array_equal(S, built_S)
    assert float(sol.C[-1, 0]) == pytest.approx(np.exp(-k * 10.0), rel=1e-9, abs=0)
    assert float(S[-1, 0, 0]) == pytest.approx(-10.0 * np.exp(-k * 10.0), rel=1e-8, abs=0)


def test_a_traced_atol_sensitivity_solve_is_right_and_not_cached(simple_model):
    """A ``solve_sensitivity`` whose reactor holds a traced ``atol`` (set
    inside ``jax.jit``) has no concrete settings key, so it is built for that
    trace and kept out of ``_sens_jit_cache``, where it would hold a tracer of
    a finished trace; its sensitivity is the closed form ``-t exp(-k t)``."""
    C0, span = jnp.asarray([1.0, 0.0]), (0.0, 10.0)
    params = simple_model.default_parameters()
    k = float(params[0])
    reactor = _loose_decay_reactor(simple_model, rtol=1e-10)

    def sensitivity(atol):
        reactor.atol = atol
        _, S = reactor.solve_sensitivity(C0, span, params=params, sens_params=["A_to_B.k"])
        return S[-1, 0, 0]

    value = float(jax.jit(sensitivity)(jnp.full(2, 1e-14)))
    assert value == pytest.approx(-10.0 * np.exp(-k * 10.0), rel=1e-8, abs=0)
    assert reactor._sens_jit_cache == {}


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("dtmax", 0.05),
        ("order", 5),
        ("factormax", 1.5),
        ("solver", diffrax.Kvaerno4()),
    ],
)
def test_an_integrator_setting_set_after_construction_reaches_solve_sensitivity(
    simple_model, name, value
):
    """A ``dtmax``, ``order``, ``factormax`` or ``solver`` set on the reactor
    after construction is used by ``solve_sensitivity`` as by ``solve``
    (issue #1674): state and sensitivity equal, bit for bit, those of a
    reactor built with it, and differ from the unchanged reactor's. The
    sensitivity solve used to read the configuration the reactor was built
    with and ignore the change."""
    C0, span = jnp.asarray([1.0, 0.0]), (0.0, 10.0)
    params = simple_model.default_parameters()

    def sensitivity(reactor):
        sol, S = reactor.solve_sensitivity(C0, span, params=params, sens_params=["A_to_B.k"])
        return np.asarray(sol.C), np.asarray(S)

    unchanged = sensitivity(_loose_decay_reactor(simple_model, rtol=1e-4))
    reactor = _loose_decay_reactor(simple_model, rtol=1e-4)
    sensitivity(reactor)
    setattr(reactor, name, value)
    later = sensitivity(reactor)
    built = sensitivity(
        _loose_decay_reactor(
            simple_model, rtol=1e-4, integrator=aquakin.IntegratorConfig(**{name: value})
        )
    )
    for a, b, c in zip(later, built, unchanged, strict=True):
        np.testing.assert_array_equal(a, b)
        assert not np.array_equal(a, c)


def test_a_max_steps_set_after_construction_bounds_solve_sensitivity(simple_model):
    """A ``max_steps`` set after construction bounds ``solve_sensitivity`` as
    it bounds ``solve`` (issue #1674): two steps are too few for either, and
    the sensitivity solve raises the step-budget error naming that budget. It
    used to run to the end on the budget the reactor was built with."""
    C0, span = jnp.asarray([1.0, 0.0]), (0.0, 10.0)
    params = simple_model.default_parameters()
    reactor = _loose_decay_reactor(simple_model)
    reactor.max_steps = 2
    with pytest.raises(StepBudgetError, match=r"max_steps=2\b"):
        reactor.solve(C0, span, params=params)
    with pytest.raises(StepBudgetError, match=r"forward-sensitivity solve .*max_steps=2\b"):
        reactor.solve_sensitivity(C0, span, params=params, sens_params=["A_to_B.k"])
