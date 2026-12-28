"""DispersedFlowReactor and TanksInSeries against their closed forms.

Every check is against an analytical solution: the travelling Gaussian of a
tracer pulse, the Wehner--Wilhelm steady state, the plug-flow and stirred-tank
limits, the tanks-in-series cascade and its Erlang RTD, and a central finite
difference for the gradients. The model is the A -> B first-order decay
(``k = 0.1``); ``k = 0`` makes A a non-reactive tracer.
"""

import dataclasses
import math
import re
import warnings

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin import AxialGeometry, DispersedFlowReactor, SolverSettings, TanksInSeries
from aquakin.core.time_expr import TimeExpressionError
from aquakin.integrate import dispersed_flow
from aquakin.integrate.banded import BlockTridiagonalLU
from aquakin.integrate.colored_jacobian import (
    REACTOR_COLORED_MIN_STATES,
    REACTOR_COLORED_SENSITIVITY_MIN_STATES,
    colored_implicit_solver,
    materialize_colored_jacobian,
)
from aquakin.integrate.dispersed_flow import _compile_inlet
from aquakin.utils.rtd import fit_dispersion, fit_tanks_in_series

COND = aquakin.SpatialConditions.uniform(T=293.15)
K = 0.1
LENGTH, VELOCITY = 1.0, 0.05
TAU = LENGTH / VELOCITY  # k tau = 2
TRACER = jnp.array([0.0])
INLET = {"A": 1.0}


def wehner_wilhelm(k_tau, d):
    """Outlet fraction of first-order decay in a closed dispersed vessel."""
    a = math.sqrt(1.0 + 4.0 * k_tau * d)
    numerator = 4.0 * a * math.exp(1.0 / (2.0 * d))
    return numerator / (
        (1 + a) ** 2 * math.exp(a / (2.0 * d)) - (1 - a) ** 2 * math.exp(-a / (2.0 * d))
    )


def steady_outlet(model, d, n_cells=50):
    reactor = DispersedFlowReactor(
        model, COND, AxialGeometry(LENGTH, n_cells), VELOCITY, dispersion_number=d
    )
    return float(reactor.steady_state(INLET).C_named("A")[0])


# --- the advection--dispersion scheme ---------------------------------------


def test_tracer_pulse_matches_the_gaussian_and_converges_at_second_order(simple_model):
    """A Gaussian pulse at Péclet ``u L / D = 1000`` travels and spreads as the exact
    solution ``exp(-(x - x0 - u t)^2 / (4 D t)) / sqrt(4 pi D t)``, and halving the
    cells cuts the mean absolute error about fourfold.

    The pulse stays more than five widths from both ends, so the boundaries do not
    touch it. Time is integrated with the explicit Tsit5 at ``rtol=1e-8``: the problem
    is not stiff at these grids, and the time error then sits orders below the
    spatial error under test. Measured orders: 1.98 (40 -> 80), 2.11 (80 -> 160).
    """
    dispersion, x0, t0, duration = 1e-3, 0.25, 1.0, 0.4

    def gaussian(x, t, centre):
        return np.exp(-((x - centre) ** 2) / (4 * dispersion * t)) / np.sqrt(
            4 * np.pi * dispersion * t
        )

    settings = SolverSettings(
        rtol=1e-8, atol=1e-10, integrator=aquakin.IntegratorConfig(solver=diffrax.Tsit5())
    )
    errors = []
    for n_cells in (40, 80, 160):
        reactor = DispersedFlowReactor(
            simple_model,
            COND,
            AxialGeometry(1.0, n_cells),
            1.0,
            dispersion=dispersion,
            settings=settings,
        )
        x = np.asarray(reactor.grid.centres)
        C0 = np.zeros((n_cells, 2))
        C0[:, 0] = gaussian(x, t0, x0)
        sol = reactor.solve(C0, (0.0, duration), inlet=jnp.zeros(2), params=TRACER)
        exact = gaussian(x, t0 + duration, x0 + duration)
        errors.append(np.mean(np.abs(np.asarray(sol.profile[-1, :, 0]) - exact)))
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert errors[-1] < 0.02  # 0.016 measured against a peak of 7.5
    np.testing.assert_allclose(orders, 2.0, atol=0.2)


@pytest.mark.parametrize("d", [0.1, 1.0])
def test_steady_first_order_decay_matches_wehner_wilhelm(simple_model, d):
    """The steady outlet equals the closed-form Danckwerts solution; the 6e-5 measured
    difference on 50 cells is the second-order discretization error."""
    assert steady_outlet(simple_model, d) == pytest.approx(wehner_wilhelm(K * TAU, d), rel=1e-4)


def test_implicit_solve_from_a_clean_basin_reaches_the_closed_form_steady_state(simple_model):
    """With the default implicit solver, a basin of clean water fed a step of A from
    ``t = 0`` reaches the Wehner--Wilhelm outlet after ten residence times.

    The uniform start is flat everywhere, where a limiter without its constant is
    not differentiable and the solver's Newton iteration stalls; this run then hits
    the step budget instead of finishing. The end state equals the steady state of
    the same reactor to the solve's tolerance, and the closed form to the 6e-5
    discretization error of 50 cells.
    """
    reactor = DispersedFlowReactor(
        simple_model, COND, AxialGeometry(LENGTH, 50), VELOCITY, dispersion_number=0.1
    )
    end = reactor.solve(jnp.zeros(2), (0.0, 10.0 * TAU), inlet={"A": "step(t)"})
    outlet = float(end.C_named("A")[-1])
    steady = float(reactor.steady_state(INLET).C_named("A")[0])
    assert outlet == pytest.approx(steady, rel=1e-5)
    assert outlet == pytest.approx(wehner_wilhelm(K * TAU, 0.1), rel=1e-4)


def test_vanishing_dispersion_reduces_to_the_plug_flow_reactor(simple_model):
    """At ``d = 1e-6`` the outlet equals the PlugFlowReactor's, within the 3e-5 spatial
    error of 200 cells (the PFR integrates the axis adaptively to 1e-8)."""
    pfr = aquakin.PlugFlowReactor(
        simple_model,
        COND,
        2,
        LENGTH,
        VELOCITY,
        settings=aquakin.SolverSettings(
            rtol=1e-10,
            atol=1e-12,
        ),
    )
    plug = float(pfr.solve(jnp.array([1.0, 0.0])).C_named("A")[-1])
    assert plug == pytest.approx(math.exp(-K * TAU), rel=1e-8)
    assert steady_outlet(simple_model, 1e-6, n_cells=200) == pytest.approx(plug, rel=1e-4)


def test_large_dispersion_reduces_to_a_stirred_tank(simple_model):
    """At ``d = 1e4`` the outlet is the CSTR's ``C_in / (1 + k tau)`` up to its O(1/d)
    (here 2e-5) departure."""
    assert steady_outlet(simple_model, 1e4) == pytest.approx(1.0 / (1.0 + K * TAU), rel=1e-4)


def test_steady_state_conserves_the_mass_that_enters(simple_model):
    """A -> B converts one to one, so A + B leaves at the inlet's 1."""
    reactor = DispersedFlowReactor(
        simple_model, COND, AxialGeometry(LENGTH, 30), VELOCITY, dispersion_number=0.2
    )
    profile = reactor.steady_state(INLET).profile[0]
    np.testing.assert_allclose(profile.sum(axis=1), 1.0, rtol=1e-9)


ANOXIC_INLET = {
    "SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 2000.0, "XB_A": 150.0,
    "XP": 500.0, "SO": 0.5, "SNO": 1.0, "SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0,
}  # fmt: skip


def test_oxygen_depleted_asm1_steady_state_converges_and_matches_a_long_solve(asm1):
    """Heterotrophs consume the inlet's oxygen within a few cells. The limiter's
    flat-gradient constant lets the reconstruction upwind of an empty cell undershoot
    zero, which drained oxygen from cells already at zero: the steady iteration then
    stalled at the non-negativity bound (scaled residual 5.9e-7 here, for any
    ``max_iter``). Bounded, it meets the default ``tol``, every value is non-negative,
    and the profile is the end of a 30-residence-time dynamic solve to that solve's
    own tolerances (its worst difference is under a thousandth of one)."""
    reactor = DispersedFlowReactor(
        asm1, COND, AxialGeometry(1.0, 10), 1.0, dispersion_number=0.1, inlet=ANOXIC_INLET
    )
    steady = np.asarray(reactor.steady_state().profile[0])
    so = steady[:, asm1.species.index("SO")]
    assert so[-1] < 1e-15 * so[0]  # the oxygen really is used up along the line
    assert steady.min() >= 0.0
    start = jnp.asarray([ANOXIC_INLET[name] for name in asm1.species])
    long = np.asarray(reactor.solve(start, (0.0, 30.0)).profile[-1])
    tolerance = np.asarray(reactor.atol) + reactor.rtol * np.abs(long)
    np.testing.assert_array_less(np.abs(steady - long), tolerance)


# --- tanks in series ---------------------------------------------------------


@pytest.mark.parametrize("n_tanks", [1, 3, 10])
def test_tanks_in_series_steady_decay_matches_the_cascade(simple_model, n_tanks):
    """``C_out = C_in / (1 + k tau / N)^N``."""
    reactor = TanksInSeries(simple_model, COND, n_tanks, TAU)
    outlet = float(reactor.steady_state(INLET).C_named("A")[0])
    assert outlet == pytest.approx((1.0 + K * TAU / n_tanks) ** -n_tanks, rel=1e-7)


@pytest.fixture(scope="module")
def tanks_rtd(simple_model):
    """The F curve of 4 tanks (``tau = 20``) under a unit step at the inlet."""
    reactor = TanksInSeries(simple_model, COND, 4, TAU, settings=SolverSettings(1e-10, 1e-12))
    t = jnp.linspace(0.0, 5.0 * TAU, 201)
    return t, reactor.solve(jnp.zeros(2), (0.0, t[-1]), t, inlet={"A": "step(t)"}, params=TRACER)


def test_tanks_in_series_step_response_is_the_erlang_cdf(tanks_rtd):
    """``F(t) = 1 - exp(-N t / tau) sum_(j<N) (N t / tau)^j / j!``."""
    t, sol = tanks_rtd
    s = 4 * np.asarray(t) / TAU
    exact = 1.0 - np.exp(-s) * sum(s**j / math.factorial(j) for j in range(4))
    np.testing.assert_allclose(sol.C_named("A"), exact, rtol=0, atol=1e-8)


def test_tanks_in_series_pulse_response_is_the_erlang_density(simple_model):
    """A pulse in the first tank leaves as ``E(t) = (N/tau)^N t^(N-1) e^(-N t/tau) / (N-1)!``.

    A Dirac at the inlet puts mass ``M`` in the first tank at ``C = M N / V``, so the
    outlet concentration is ``E(t) * tau / N`` for unit initial concentration.
    """
    reactor = TanksInSeries(simple_model, COND, 3, TAU, settings=SolverSettings(1e-10, 1e-12))
    C0 = jnp.zeros((3, 2)).at[0, 0].set(1.0)
    t = jnp.linspace(0.0, 4.0 * TAU, 81)
    sol = reactor.solve(C0, (0.0, t[-1]), t, inlet=jnp.zeros(2), params=TRACER)
    t_np = np.asarray(t)
    erlang = (3 / TAU) ** 3 * t_np**2 * np.exp(-3 * t_np / TAU) / 2.0
    np.testing.assert_allclose(sol.C_named("A"), erlang * TAU / 3, rtol=0, atol=1e-8)


def _delayed_pulse_outlet(reactor, route):
    """The integral of the outlet tracer over ``0 <= t <= 200`` s under a unit inlet
    pulse over ``30 <= t < 32`` s, solved by one route."""
    t = jnp.linspace(0.0, 200.0, 2001)
    pulse = {"A": "step(t - 30) - step(t - 32)"}
    if route == "repeating":  # the same pulse, as the first of a cycle of 1000 s
        pulse = {"A": "step(mod(t - 32, 1000) - 998)"}
    if route in ("solve", "repeating"):
        sol = reactor.solve(jnp.zeros(2), (0.0, 200.0), t, inlet=pulse, params=TRACER)
    elif route == "time_unit":
        # The same pulse, span and grid in minutes on the model in seconds.
        in_minutes = {"A": "step(t - 30/60) - step(t - 32/60)"}
        sol = reactor.solve(
            jnp.zeros(2), (0.0, 200.0 / 60), t / 60, inlet=in_minutes, params=TRACER,
            time_unit="min",
        )
    else:
        sol, _ = reactor.solve_sensitivity(
            jnp.zeros(2), (0.0, 200.0), t, inlet=pulse, params=TRACER, sens_params=["A_to_B.k"]
        )
    return np.trapezoid(np.asarray(sol.C_named("A")), np.asarray(t))


@pytest.mark.parametrize("route", ["solve", "time_unit", "sensitivity", "repeating"])
@pytest.mark.parametrize("kind", ["dispersed", "tanks"])
def test_a_delayed_inlet_pulse_leaves_the_outlet_whole(simple_model, kind, route):
    """A tracer pulse of dose 2 (unit concentration for 2 s) entering at ``t = 30`` s,
    after the basin has sat quiet, leaves the outlet with the whole dose:
    ``integral C_out dt = 2`` at constant flow. Without steps landing on the inlet's
    switch times one step spans the pulse and the outlet sees none of it (#1589).
    """
    if kind == "dispersed":
        reactor = DispersedFlowReactor(
            simple_model, COND, AxialGeometry(LENGTH, 40), VELOCITY, dispersion_number=0.05
        )
    else:
        reactor = TanksInSeries(simple_model, COND, 4, TAU)
    assert _delayed_pulse_outlet(reactor, route) == pytest.approx(2.0, rel=1e-4)


# --- fitting an RTD ----------------------------------------------------------


@pytest.mark.parametrize("n_tanks", [1, 4, 12])
def test_fit_tanks_in_series_recovers_n_from_an_erlang_curve(n_tanks):
    t = np.linspace(0.0, 15.0 * TAU, 30_001)
    E = t ** (n_tanks - 1) * np.exp(-n_tanks * t / TAU)
    assert fit_tanks_in_series(t, E) == n_tanks


def test_fit_tanks_in_series_from_the_reactors_own_response(tanks_rtd, simple_model):
    """The E curve of the simulated 4-tank step response (its derivative) fits N = 4."""
    t, sol = tanks_rtd
    E = np.gradient(np.asarray(sol.C_named("A")), np.asarray(t))
    assert fit_tanks_in_series(t, E) == 4


@pytest.mark.parametrize("d", [0.01, 0.1, 1.0])
def test_fit_dispersion_inverts_the_closed_vessel_variance(d):
    """A gamma curve with the closed-vessel variance of ``d`` fits back to ``d``.

    The gamma shape ``1 / sigma^2`` is not an integer here, so the curve has an
    infinite slope at ``t = 0``; geometric sampling there keeps the trapezoidal
    moments accurate, and the fit is within 3e-7 of ``d`` (measured, at ``d = 1``).
    """
    shape = 1.0 / float(aquakin.utils.rtd.closed_vessel_variance(d))
    t = np.concatenate(
        [[0.0], np.geomspace(1e-12, 1e-2, 20_000, endpoint=False), np.linspace(1e-2, 40.0, 200_001)]
    )
    E = t ** (shape - 1) * np.exp(-shape * t)
    assert fit_dispersion(t, E) == pytest.approx(d, rel=1e-6)


def test_fit_dispersion_recovers_the_number_a_simulated_pulse_was_made_with(simple_model):
    """The outlet response of a ``d = 0.05`` reactor to a narrow inlet pulse fits back.

    The pulse ``exp(-(t/0.002)^2)`` is not a Dirac: its mean (0.001 against a residence
    time of 1) biases ``sigma^2 / tau^2`` by about 0.2%, and 200 cells add their
    second-order error, so the recovery is checked to 1%.
    """
    settings = SolverSettings(
        rtol=1e-8, atol=1e-12, integrator=aquakin.IntegratorConfig(solver=diffrax.Tsit5())
    )
    reactor = DispersedFlowReactor(
        simple_model,
        COND,
        AxialGeometry(1.0, 200),
        1.0,
        dispersion_number=0.05,
        settings=settings,
    )
    t = jnp.linspace(0.0, 4.0, 2001)
    sol = reactor.solve(
        jnp.zeros(2), (0.0, 4.0), t, inlet={"A": "exp(-(t/0.002)**2)"}, params=TRACER
    )
    assert fit_dispersion(t, sol.C_named("A")) == pytest.approx(0.05, rel=1e-2)


def test_fit_dispersion_rejects_a_response_wider_than_a_stirred_tank():
    # Two parallel paths, residence times 0.1 and 10: sigma^2 / tau^2 = 2.9.
    t = np.linspace(0.0, 400.0, 400_001)
    E = 0.5 * np.exp(-t / 0.1) / 0.1 + 0.5 * np.exp(-t / 10.0) / 10.0
    with pytest.raises(ValueError, match="wider than a stirred tank"):
        fit_dispersion(t, E)


# --- gradients -----------------------------------------------------------------


def _outlet_after(model, k, d):
    """Outlet A at t = 10 (half a residence time) under a rising inlet, on 6 cells."""
    reactor = DispersedFlowReactor(
        model,
        COND,
        AxialGeometry(LENGTH, 6),
        VELOCITY,
        dispersion_number=d,
        settings=SolverSettings(rtol=1e-9, atol=1e-11),
    )
    sol = reactor.solve(
        jnp.zeros(2), (0.0, 10.0), inlet={"A": "1 - exp(-t/5)"}, params=jnp.array([k])
    )
    return sol.C[-1, 0]


def _steady_outlet(model, k, d):
    reactor = DispersedFlowReactor(
        model, COND, AxialGeometry(LENGTH, 12), VELOCITY, dispersion_number=d
    )
    return reactor.steady_state(INLET, params=jnp.array([k])).C[0, 0]


@pytest.mark.parametrize("fn", [_outlet_after, _steady_outlet], ids=["solve", "steady_state"])
def test_gradient_in_k_and_the_dispersion_number_matches_a_central_difference(simple_model, fn):
    """``jax.grad`` through the solve (and the implicit-function-theorem steady state)
    with respect to ``k`` and ``d`` equals a central difference with step 1e-5, whose
    truncation error is ~1e-10 here; both agree to 1e-6 (1e-9 measured).

    The ``solve`` case takes about 10 s, nearly all of it compiling the reverse pass
    of the implicit solve, which a traced call cannot take from the solve cache:
    measured at 8-11 s for 4, 6 and 12 cells alike, so fewer cells or a shorter
    span do not shorten it. It stays in the fast tier because it is the only test
    of the reverse-mode gradient through the transport operator.
    """

    def loss(k, d):
        return fn(simple_model, k, d)

    grad = jax.grad(loss, argnums=(0, 1))(K, 0.1)
    h = 1e-5
    fd_k = (loss(K + h, 0.1) - loss(K - h, 0.1)) / (2 * h)
    fd_d = (loss(K, 0.1 + h) - loss(K, 0.1 - h)) / (2 * h)
    np.testing.assert_allclose([float(g) for g in grad], [fd_k, fd_d], rtol=1e-6)
    assert float(grad[1]) > 0  # more dispersion, more bypass, more A at the outlet


# --- the coloured, banded implicit step -----------------------------------------------


def _reactor(model, n_cells, colored, rtol=1e-8):
    integrator = aquakin.IntegratorConfig(colored_jacobian=colored)
    return DispersedFlowReactor(
        model,
        COND,
        AxialGeometry(LENGTH, n_cells),
        VELOCITY,
        dispersion_number=0.01,
        settings=SolverSettings(rtol, integrator=integrator),
        inlet={"A": "step(t)"},
    )


def test_the_colored_jacobian_is_the_dense_one_and_its_solve_is_banded(simple_model):
    """On 12 cells the step Jacobian formed from the traced pattern equals
    ``jax.jacfwd`` of the right-hand side at a random state, in as few colours
    as any colouring can (the most nonzeros in a row: 5) rather than 24
    Jacobian-vector products, on every platform, and ``I - gamma.dt.J`` takes
    the block solve."""
    reactor = _reactor(simple_model, 12, True)
    params, dispersion, fields = reactor._inputs(None, None)
    constants, expressions = reactor._inlet(None)
    rhs = reactor._make_rhs(fields, _compile_inlet(simple_model, expressions))
    shape = (12, 2)

    def flat(t, y, p, d, c):
        return rhs(t, y.reshape(shape), (p, d, c)).reshape(-1)

    y = jnp.asarray(np.random.default_rng(0).uniform(0.0, 1.0, 24))
    args = (jnp.asarray(3.0), y, params, dispersion, constants)
    solver = colored_implicit_solver(flat, args, rtol=1e-8, atol=1e-10, order=3)
    root_finder = solver.root_finder
    assert isinstance(root_finder.linear_solver, BlockTridiagonalLU)
    fewest = int(np.asarray(root_finder.pattern).sum(axis=1).max())
    assert root_finder.seed_matrix.shape == (24, fewest)
    J = jax.jacfwd(lambda z: flat(3.0, z, *args[2:]))(y)
    Jc = materialize_colored_jacobian(root_finder, lambda z: flat(3.0, z, *args[2:]), y)
    np.testing.assert_allclose(np.asarray(Jc), np.asarray(J), rtol=0, atol=1e-14)


@pytest.mark.parametrize("kind", ["dispersed", "tanks"])
def test_a_colored_solve_gives_the_dense_solves_profiles(simple_model, kind):
    """Colouring changes how the step's Newton matrix is formed and factorized, not
    the matrix: the profiles agree with the dense solve's to round-off."""
    t = jnp.linspace(0.0, 2.0 * TAU, 9)
    profiles = []
    for colored in (False, True):
        if kind == "dispersed":
            reactor = _reactor(simple_model, 30, colored)
        else:
            integrator = aquakin.IntegratorConfig(colored_jacobian=colored)
            settings = SolverSettings(1e-8, integrator=integrator)
            reactor = TanksInSeries(simple_model, COND, 30, TAU, settings=settings)
        sol = reactor.solve(jnp.zeros(2), (0.0, t[-1]), t, inlet={"A": "step(t)"})
        profiles.append(np.asarray(sol.profile))
    np.testing.assert_allclose(profiles[1], profiles[0], rtol=0, atol=1e-12)


def test_auto_colors_from_fifty_states(simple_model, monkeypatch):
    """``"auto"`` colours a reactor of at least ``REACTOR_COLORED_MIN_STATES``
    states (25 cells of 2 species) and not one of fewer."""
    built = []
    original = dispersed_flow.colored_implicit_solver

    def spy(*args, **kwargs):
        built.append(args[1][1].shape)
        return original(*args, **kwargs)

    monkeypatch.setattr(dispersed_flow, "colored_implicit_solver", spy)
    for n_cells in (24, 25):
        _reactor(simple_model, n_cells, "auto").solve(jnp.zeros(2), (0.0, 1.0))
    assert REACTOR_COLORED_MIN_STATES == 50
    assert built == [(50,)]


def test_an_unknown_colored_jacobian_setting_is_refused(simple_model):
    with pytest.raises(ValueError, match="colored_jacobian must be True, False or 'auto'"):
        _reactor(simple_model, 4, "always").solve(jnp.zeros(2), (0.0, 1.0))


def test_gradient_through_a_colored_solve_matches_a_central_difference(simple_model):
    """``jax.grad`` through a solve whose step is coloured and banded (12 cells,
    which take the block solve: the test above) equals a central difference in
    ``k`` to 1e-6, as the dense solve's does (measured: 2e-9). 30 cells took
    44 s, 12 take 21."""

    def loss(k):
        reactor = _reactor(simple_model, 12, True, rtol=1e-9)
        return reactor.solve(jnp.zeros(2), (0.0, 10.0), params=jnp.array([k])).C[-1, 0]

    h = 1e-5
    fd = (loss(K + h) - loss(K - h)) / (2 * h)
    assert float(jax.grad(loss)(K)) == pytest.approx(float(fd), rel=1e-6)


@pytest.mark.parametrize("kind", ["dispersed", "tanks"])
def test_a_colored_sensitivity_gives_the_dense_ones(simple_model, kind):
    """``solve_sensitivity`` on 30 cells with the coloured corrector (blocks probed
    by colour, ``D`` factorized by the block solve) gives the dense corrector's
    ``dC/dtheta``. The blocks are the same; only the factorization's round-off
    differs, and it moves the chord-Newton iterates and the step sizes. At
    ``rtol=1e-8`` each solve's ``S`` is about 4e-7 from an ``rtol=1e-11`` one, and
    the two agree to 1e-7, inside that error."""
    t = jnp.linspace(0.0, 2.0 * TAU, 9)
    names = ["A_to_B.k", "dispersion_number"] if kind == "dispersed" else ["A_to_B.k"]
    options = aquakin.SensitivityConfig(shared_factor=True)
    results = []
    for colored in (False, True):
        if kind == "dispersed":
            reactor = _reactor(simple_model, 30, colored)
        else:
            integrator = aquakin.IntegratorConfig(colored_jacobian=colored)
            settings = SolverSettings(1e-8, integrator=integrator)
            reactor = TanksInSeries(
                simple_model, COND, 30, TAU, settings=settings, inlet={"A": "step(t)"}
            )
        sol, S = reactor.solve_sensitivity(
            jnp.zeros(2), (0.0, t[-1]), t, params=jnp.array([K]), sens_params=names, options=options
        )
        results.append((np.asarray(sol.profile), np.asarray(S)))
    (profile_dense, S_dense), (profile_colored, S_colored) = results
    assert S_dense.shape == (9, 2, len(names))
    assert np.abs(S_dense).max() > 0.1
    np.testing.assert_allclose(profile_colored, profile_dense, rtol=0, atol=1e-8)
    np.testing.assert_allclose(S_colored, S_dense, rtol=0, atol=1e-7)


def test_auto_colors_the_sensitivity_from_120_states_unless_told_not_to(simple_model, monkeypatch):
    """Under ``"auto"`` a sensitivity solve of at least 120 states builds the
    coloured corrector on the step's pattern, one of fewer does not, and
    ``shared_factor=False`` (no corrector) keeps the dense augmented solve.
    The choice is made when the solve is built, so a short window shows it:
    over 1.0 the dense solves of 118 and 120 states took 44 s, over 0.01 18 s."""
    from aquakin.integrate._simultaneous_corrector import SimultaneousCorrector

    built = []
    original = SimultaneousCorrector.colored

    def spy(pattern, n_sens):
        built.append((pattern.shape, n_sens))
        return original(pattern, n_sens)

    monkeypatch.setattr(SimultaneousCorrector, "colored", staticmethod(spy))
    names = ["A_to_B.k"]
    for n_cells in (59, 60):
        _reactor(simple_model, n_cells, "auto").solve_sensitivity(
            jnp.zeros(2), (0.0, 0.01), params=jnp.array([K]), sens_params=names
        )
    no_corrector = aquakin.SensitivityConfig(shared_factor=False)
    _, S = _reactor(simple_model, 60, "auto").solve_sensitivity(
        jnp.zeros(2), (0.0, 0.01), params=jnp.array([K]), sens_params=names, options=no_corrector
    )
    assert REACTOR_COLORED_SENSITIVITY_MIN_STATES == 120
    assert built == [((120, 120), 1)]
    assert np.isfinite(np.asarray(S)).all()


@pytest.mark.parametrize("kind", ["dispersed", "tanks"])
def test_a_colored_steady_state_and_its_gradient_are_the_dense_ones(simple_model, kind):
    """``steady_state`` on 30 cells with its Jacobian coloured and its steps solved
    block by block reaches the dense solve's profile, and the implicit-function-
    theorem gradient of the outlet (in ``k``, and the dispersion number) is the
    dense one, in reverse and forward mode, to round-off."""

    def build(colored):
        integrator = aquakin.IntegratorConfig(colored_jacobian=colored)
        settings = SolverSettings(1e-8, integrator=integrator)
        if kind == "dispersed":
            return DispersedFlowReactor(
                simple_model,
                COND,
                AxialGeometry(LENGTH, 30),
                VELOCITY,
                dispersion_number=0.01,
                settings=settings,
                inlet=INLET,
            )
        return TanksInSeries(simple_model, COND, 30, TAU, settings=settings, inlet=INLET)

    theta = jnp.array([K, 0.01]) if kind == "dispersed" else jnp.array([K])
    dense, colored = build(False), build(True)

    def outlet(reactor):
        return lambda p: reactor.steady_state(params=p).C[0]

    np.testing.assert_allclose(
        colored.steady_state().profile, dense.steady_state().profile, rtol=0, atol=1e-12
    )
    for derivative in (jax.jacrev, jax.jacfwd):
        by_dense = derivative(outlet(dense))(theta)
        by_colour = derivative(outlet(colored))(theta)
        assert np.abs(by_dense).max() > 0.1
        np.testing.assert_allclose(by_colour, by_dense, rtol=0, atol=1e-12)


def test_auto_colors_the_steady_state_from_fifty_states(simple_model, monkeypatch):
    """Under ``"auto"`` the steady solve of at least 50 states is coloured from the
    traced pattern, and one of fewer is not."""
    from aquakin.integrate.colored_jacobian import StructuredJacobian

    built = []
    original = StructuredJacobian.from_pattern

    def spy(pattern):
        built.append(pattern.shape)
        return original(pattern)

    monkeypatch.setattr(StructuredJacobian, "from_pattern", staticmethod(spy))
    for n_cells in (24, 25):
        _reactor(simple_model, n_cells, "auto").steady_state(INLET)
    assert built == [(50, 50)]


# --- the solution object and per-cell conditions -------------------------------------


@pytest.mark.parametrize("kind", ["dispersed", "tanks"])
def test_a_solve_over_a_new_window_compiles_nothing(simple_model, xla_compiles, kind):
    """A reactor solved window by window (a chunked run, re-solving from the last
    profile) compiles once: the span is an argument of the compiled solve, not
    part of its key, so once the reactor has solved with and without a
    ``t_eval`` of a length, a solve over another window compiles nothing and adds
    no cache entry. The dispersed reactor (50 cells, 100 states) takes the
    coloured implicit solve, the three tanks the dense one.

    Each window is a closed form: the inlet ``A = exp(-k t)`` equals the uniform
    initial profile ``exp(-k t0)``, so transport moves nothing and every cell
    decays as ``A = exp(-k t)``, read at the window's absolute times.
    """
    from aquakin.integrate import _cache

    if kind == "dispersed":
        reactor = DispersedFlowReactor(
            simple_model,
            COND,
            AxialGeometry(LENGTH, 50),
            VELOCITY,
            dispersion_number=0.02,
            settings=SolverSettings(rtol=1e-10, atol=1e-12),
        )
    else:
        reactor = TanksInSeries(
            simple_model, COND, 3, TAU, settings=SolverSettings(rtol=1e-10, atol=1e-12)
        )
    k = jnp.array([K])
    inlet = {"A": f"exp(-{K}*t)"}

    def window(t0, t1):
        C0 = jnp.array([math.exp(-K * t0), 0.0])
        end = reactor.solve(C0, (t0, t1), inlet=inlet, params=k)
        mid = reactor.solve(C0, (t0, t1), jnp.array([0.5 * (t0 + t1), t1]), inlet=inlet, params=k)
        # Every cell of the profile, not only the outlet.
        return np.asarray(end.profile)[-1, :, 0], np.asarray(mid.profile)[:, :, 0]

    window(0.0, 1.0)
    entries = len(_cache._SOLVER_CACHE)
    xla_compiles.clear()
    for t0, t1 in ((1.0, 2.0), (2.0, 3.0), (3.5, 7.0)):
        end, mid = window(t0, t1)
        # An adaptive solve at rtol = 1e-10: two decades above it.
        np.testing.assert_allclose(end, math.exp(-K * t1), rtol=1e-8)
        times = np.array([0.5 * (t0 + t1), t1])
        np.testing.assert_allclose(mid, np.exp(-K * times)[:, None] * np.ones_like(mid), rtol=1e-8)
    assert xla_compiles == []
    assert len(_cache._SOLVER_CACHE) == entries


def test_solution_reads_species_and_profiles_by_name(simple_model):
    reactor = TanksInSeries(simple_model, COND, 3, TAU)
    sol = reactor.steady_state(INLET)
    tank = [(1.0 + K * TAU / 3) ** -(i + 1) for i in range(3)]
    np.testing.assert_allclose(sol.profile_named("A")[0], tank, rtol=1e-7)
    np.testing.assert_allclose(sol.x, [1 / 6, 1 / 2, 5 / 6], rtol=1e-15)
    assert reactor.n_tanks == 3
    frame = sol.to_dataframe()
    assert list(frame.columns) == ["A", "B"]
    assert frame["A"].iloc[0] == pytest.approx(tank[-1], rel=1e-7)
    with pytest.raises(KeyError, match="Did you mean: A"):
        sol.profile_named("AA")


def test_per_cell_conditions_reach_their_own_cell(math_functions_model):
    """Each tank reads its own depth (the photolysis rate falls with depth).

    Tank 1 sees only the inlet and its own conditions, so with a depth per tank it
    matches a one-tank train at that depth; and tank 2 of a shallow-then-deep train
    differs from tank 2 of an all-shallow one, which a reactor reading the first
    location everywhere would not show.
    """
    model = math_functions_model
    shallow, deep = 0.25, 5.0

    def profile(z_per_tank):
        cond = aquakin.SpatialConditions(
            {"z": jnp.asarray(z_per_tank), "T": jnp.full(len(z_per_tank), 293.15)}
        )
        # 5 time units per tank, so the first tank is the same in every train.
        reactor = TanksInSeries(model, cond, len(z_per_tank), 5.0 * len(z_per_tank))
        return reactor.steady_state({"A": 1.0}).profile[0]

    # The steady state converges to a residual of 1e-8 relative to each
    # concentration, so concentrations of order 1 agree to about 1e-8.
    np.testing.assert_allclose(
        profile([shallow, deep])[0], profile([shallow])[0], rtol=0, atol=1e-7
    )
    np.testing.assert_allclose(profile([deep, shallow])[0], profile([deep])[0], rtol=0, atol=1e-7)
    tank_2_deep = profile([shallow, deep])[1, 0]
    tank_2_shallow = profile([shallow, shallow])[1, 0]
    assert float(tank_2_deep - tank_2_shallow) > 0.2  # 0.585 against 0.286


# --- errors ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({}, "exactly one of dispersion="),
        ({"dispersion": 0.1, "dispersion_number": 0.1}, "exactly one of dispersion="),
        ({"dispersion": -1.0}, "dispersion must be finite and >= 0"),
        ({"dispersion_number": float("nan")}, "dispersion_number must be finite and >= 0"),
        ({"dispersion": 0.1, "velocity": 0.0}, "velocity must be positive"),
        ({"dispersion": 0.1, "length": -1.0}, "length must be positive"),
        ({"dispersion": 0.1, "n_cells": 0}, "n_cells must be a positive integer"),
        ({"dispersion": 0.1, "settings": SolverSettings(atol=0.0)}, "atol must be positive"),
    ],
)
def test_dispersed_flow_reactor_rejects_bad_construction(simple_model, kwargs, message):
    args = {"length": 1.0, "velocity": 1.0, "n_cells": 10, **kwargs}
    with pytest.raises(ValueError, match=re.escape(message)):
        geometry = AxialGeometry(args.pop("length"), args.pop("n_cells"))
        DispersedFlowReactor(simple_model, COND, geometry, **args)


def test_dispersion_and_its_number_are_interchangeable(simple_model):
    by_number = DispersedFlowReactor(
        simple_model, COND, AxialGeometry(2.0, 10), 0.5, dispersion_number=0.1
    )
    by_coefficient = DispersedFlowReactor(
        simple_model, COND, AxialGeometry(2.0, 10), 0.5, dispersion=0.1
    )
    assert by_number.dispersion == pytest.approx(0.1, rel=1e-15)
    assert by_coefficient.dispersion_number == pytest.approx(0.1, rel=1e-15)


@pytest.mark.parametrize(
    "n_tanks, residence_time, message",
    [
        (0, 1.0, "n_tanks must be a positive integer"),
        (2.5, 1.0, "n_tanks must be a positive integer"),
        (True, 1.0, "n_tanks must be a positive integer"),
        (3, 0.0, "residence_time must be positive"),
    ],
)
def test_tanks_in_series_rejects_bad_construction(simple_model, n_tanks, residence_time, message):
    with pytest.raises(ValueError, match=message):
        TanksInSeries(simple_model, COND, n_tanks, residence_time)


def test_conditions_need_one_location_or_one_per_cell(simple_model):
    cond = aquakin.SpatialConditions({"T": jnp.full(2, 293.15)})
    with pytest.raises(ValueError, match=re.escape("1 location or one per cell (3)")):
        TanksInSeries(simple_model, cond, 3, 1.0)


@pytest.fixture(scope="module")
def tanks(simple_model):
    return TanksInSeries(simple_model, COND, 3, 1.0)


@pytest.mark.parametrize(
    "kwargs, error, message",
    [
        ({"C0": jnp.zeros(3)}, ValueError, "C0 has shape (3,)"),
        ({"inlet": jnp.zeros(3)}, ValueError, "inlet has shape (3,)"),
        ({"inlet": {"AA": 1.0}}, ValueError, "unknown species 'AA'. Did you mean: A"),
        ({"inlet": {"A": "1 +"}}, TimeExpressionError, "the inlet of 'A'"),
        ({"inlet": {"A": "nan"}}, TimeExpressionError, "the inlet of 'A': 'nan' is not a finite number"),
        ({"params": jnp.zeros(2)}, ValueError, "params has shape (2,)"),
        ({"time_unit": "fortnight"}, ValueError, "Unknown time_unit 'fortnight'"),
        (
            {"conditions": aquakin.SpatialConditions({"T": jnp.full(3, 293.15)})},
            ValueError,
            "conditions override must have n_locations=1",
        ),
    ],
)
def test_solve_rejects_bad_inputs(tanks, kwargs, error, message):
    args = {"C0": jnp.zeros(2), "inlet": INLET, **kwargs}
    C0 = args.pop("C0")
    with pytest.raises(error, match=re.escape(message)):
        tanks.solve(C0, (0.0, 1.0), **args)


def test_steady_state_needs_a_constant_inlet(tanks):
    with pytest.raises(ValueError, match=re.escape("['A'] are given as expressions of time")):
        tanks.steady_state({"A": "1 + t"})


def test_steady_state_reports_non_convergence(tanks):
    """As ``BiofilmReactor.steady_state`` does, a run that stops short of ``tol``
    warns and returns its last iterate with ``converged=False``, its iteration
    count and its residual; following the warning's advice (raise ``max_iter``)
    converges it to the closed-form tanks-in-series outlet."""
    with pytest.warns(RuntimeWarning, match=r"TanksInSeries.steady_state did not converge: 1 iterations"):
        stalled = tanks.steady_state(INLET, guess=jnp.zeros(2), max_iter=1)
    assert stalled.converged is False
    assert stalled.iterations == 1
    assert stalled.residual > 1e-8
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # a converged run does not warn
        steady = tanks.steady_state(INLET, guess=jnp.zeros(2))
    assert steady.converged is True
    assert 1 < steady.iterations < 200
    assert steady.residual <= 1e-8
    # Three equal tanks of total residence time 1: C_out = C_in / (1 + k/3)**3.
    assert float(steady.C[0, 0]) == pytest.approx(1.0 / (1.0 + K / 3.0) ** 3, rel=1e-6)


def test_steady_state_traces_under_jit(tanks):
    """Under an outer ``jax.jit`` the convergence flag is traced and not read; the
    steady state is the same as the concrete one."""
    concrete = tanks.steady_state(INLET).C[0, 0]
    jitted = jax.jit(lambda p: tanks.steady_state(INLET, params=p).C[0, 0])(jnp.array([K]))
    assert float(jitted) == pytest.approx(float(concrete), rel=1e-12)


@pytest.mark.parametrize("text", ["nan", "inf", "-1e999"])
def test_a_non_finite_inlet_written_as_text_is_refused_at_construction(simple_model, text):
    """Text that reads as a non-finite number is refused when the reactor is built, as
    every other expression of time refuses it, rather than run as a NaN inlet."""
    message = f"the inlet of 'A': {text!r} is not a finite number"
    with pytest.raises(TimeExpressionError, match=re.escape(message)):
        TanksInSeries(simple_model, COND, 3, 1.0, inlet={"A": text})


def test_inlet_numbers_may_be_written_as_strings(tanks):
    """``"1.0"`` is a number, not an expression, so the steady state accepts it."""
    as_text = tanks.steady_state({"A": "1.0"}).C[0, 0]
    assert float(as_text) == pytest.approx(float(tanks.steady_state(INLET).C[0, 0]), rel=1e-14)


# --- time_unit ----------------------------------------------------------------


@pytest.mark.parametrize("reactor_cls", [TanksInSeries, DispersedFlowReactor])
def test_time_unit_reads_the_span_the_samples_and_the_inlet_in_that_unit(simple_model, reactor_cls):
    """The model is in seconds and A a tracer. A solve in minutes, with the inlet stepping on at
    ``t = 0.5`` min, is the same native problem as the solve in seconds stepping
    on at 30 s: the same profiles at the same instants, reported in minutes."""
    if reactor_cls is TanksInSeries:
        reactor = TanksInSeries(simple_model, COND, 3, 60.0)
    else:
        reactor = DispersedFlowReactor(
            simple_model, COND, AxialGeometry(1.0, 10), 1.0 / 60.0, dispersion_number=0.1
        )
    C0 = jnp.zeros(2)
    seconds = reactor.solve(
        C0, (0.0, 120.0), jnp.array([60.0, 90.0, 120.0]), inlet={"A": "step(t - 30)"}, params=TRACER
    )
    minutes = reactor.solve(
        C0,
        (0.0, 2.0),
        jnp.array([1.0, 1.5, 2.0]),
        inlet={"A": "step(t - 0.5)"},
        params=TRACER,
        time_unit="min",
    )
    np.testing.assert_allclose(np.asarray(minutes.t), [1.0, 1.5, 2.0], rtol=1e-14)
    assert (minutes.time_unit, seconds.time_unit) == ("min", simple_model.time_unit)
    # The outlet has risen well off zero, so the comparison is not of two zeros.
    assert float(seconds.C_named("A")[-1]) > 0.1
    np.testing.assert_allclose(np.asarray(minutes.profile), np.asarray(seconds.profile), rtol=1e-9)


def test_time_unit_with_dtmax_warns_that_dtmax_stays_native(simple_model):
    capped = TanksInSeries(
        simple_model,
        COND,
        3,
        60.0,
        settings=SolverSettings(integrator=aquakin.IntegratorConfig(dtmax=10.0)),
    )
    with pytest.warns(UserWarning, match="dtmax=10.0 is in the native time unit"):
        capped.solve(jnp.zeros(2), (0.0, 1.0), inlet=INLET, time_unit="min")


# --- steady_state: scale, condition gradients, failure under grad --------------


def test_steady_state_of_a_dilute_inlet_matches_the_cascade(simple_model):
    """At an inlet of 1e-7 (a mol/L model) the steady outlet is still
    ``C_in / (1 + k tau / N)^N``. With the residual floored at 1 the inlet was
    already "converged", and the profile came back unmoved (outlet = inlet)."""
    reactor = TanksInSeries(simple_model, COND, 4, TAU)
    outlet = float(reactor.steady_state({"A": 1e-7}).C_named("A")[0])
    assert outlet == pytest.approx(1e-7 * (1.0 + K * TAU / 4) ** -4, rel=1e-7, abs=0)


def test_steady_state_gradient_reaches_a_condition_field(math_functions_model):
    """The outlet's derivative with respect to the depth condition ``z`` matches
    a central difference (step 1e-5, error ~1e-10), and the transient's; it was
    exactly 0 when the fields were closed over instead of passed as arguments."""
    reactor = TanksInSeries(
        math_functions_model, aquakin.SpatialConditions.uniform(z=0.25, T=293.15), 3, 20.0,
        inlet={"A": 1.0, "B": 0.5},
    )

    def outlet(z):
        cond = aquakin.SpatialConditions.uniform(z=z, T=293.15)
        return reactor.steady_state(conditions=cond, tol=1e-12, max_iter=400).C[0, 0]

    h = 1e-5
    fd = (float(outlet(0.25 + h)) - float(outlet(0.25 - h))) / (2 * h)
    assert float(jax.grad(outlet)(0.25)) == pytest.approx(fd, rel=1e-6)


def test_steady_state_non_convergence_under_grad_warns(tanks):
    """Under ``jax.grad`` the residual carries a tangent; the run still gives the
    non-convergence warning, not a ConcretizationTypeError from reading it."""

    def loss(p):
        return tanks.steady_state(INLET, params=p, guess=jnp.zeros(2), max_iter=1).C[0, 0]

    with pytest.warns(RuntimeWarning, match="did not converge: 1 iterations"):
        jax.grad(loss)(jnp.array([K]))


def test_steady_state_convergence_is_a_traced_value_under_jit(tanks):
    """Under an outer ``jit`` the diagnostics cannot be read as Python values; they
    come back traced and agree with the eager result, so a stalled run is not
    reported as converged, and nothing warns from the traced run."""

    def run(p):
        sol = tanks.steady_state(INLET, params=p, guess=jnp.zeros(2), max_iter=1)
        return sol.converged, sol.iterations, sol.residual

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        converged, iterations, residual = jax.jit(run)(jnp.array([K]))
    with pytest.warns(RuntimeWarning, match="did not converge"):
        eager = tanks.steady_state(INLET, guess=jnp.zeros(2), max_iter=1)
    assert not bool(converged) and int(iterations) == 1
    assert float(residual) == pytest.approx(eager.residual, rel=1e-12)


def test_a_dispersed_flow_steady_state_reports_its_convergence(simple_model):
    """The dispersed-flow reactor reports as the tanks do, through the same
    shared report: a stalled run warns under its own class name."""
    reactor = DispersedFlowReactor(
        simple_model, COND, aquakin.AxialGeometry(length=LENGTH, n_cells=8),
        velocity=VELOCITY, dispersion_number=0.1,
    )
    with pytest.warns(RuntimeWarning, match=r"DispersedFlowReactor.steady_state did not converge: 2 iterations"):
        stalled = reactor.steady_state(INLET, params=jnp.array([K]), max_iter=2)
    assert (stalled.converged, stalled.iterations) == (False, 2)
    assert stalled.residual > 1e-8


def test_a_solve_result_carries_no_convergence_verdict(tanks):
    """The steady-state diagnostics belong to ``steady_state``; a time
    integration leaves them unset rather than claiming a verdict."""
    sol = tanks.solve(jnp.zeros(2), (0.0, 1.0), inlet=INLET)
    assert sol.converged is None and sol.iterations is None and sol.residual is None


def test_the_non_convergence_warning_does_not_advise_loosening_tol(tanks):
    """A stall at the non-negativity bound is a defect of the scheme, not of the
    tolerance (``integration-transport.md``), so the warning no longer says to
    loosen ``tol=``; it says to integrate forward with ``solve()`` from the last
    iterate. Following that advice reaches the closed-form tanks-in-series outlet
    ``C_in / (1 + k/3)^3`` (40 residence times leave ``exp(-40)`` of the start)."""
    with pytest.warns(RuntimeWarning) as record:
        stalled = tanks.steady_state(INLET, guess=jnp.zeros(2), max_iter=1)
    [message] = [str(w.message) for w in record if issubclass(w.category, RuntimeWarning)]
    assert "loosen tol=" not in message
    assert "integrate forward with solve() from this iterate instead" in message
    assert "defect of the scheme" in message
    forward = tanks.solve(stalled.profile[0], (0.0, 40.0), inlet=INLET)
    assert float(forward.C[-1, 0]) == pytest.approx(1.0 / (1.0 + K / 3.0) ** 3, rel=1e-5)


@pytest.mark.parametrize(
    ("setting", "loose", "tight"),
    [("rtol", 1e-2, 1e-10), ("atol", 1e-2, 1e-12)],
)
def test_a_tolerance_set_after_construction_reaches_the_flux_limiter(
    simple_model, setting, loose, tight
):
    """An ``rtol`` or ``atol`` set after the first solve reaches the flux
    limiter's flat-gradient scale (``atol / dx``) in ``solve`` and
    ``solve_sensitivity`` alike (issue #1707): both equal, bit for bit, those
    of a reactor built with the new value. The fresh reactor runs on a copy of
    the model, so it compiles its own programs rather than sharing the changed
    reactor's. The scale used to be fixed at construction, and the shared
    ``solve`` program carried it to every later reactor with the same
    settings, 1.5e-3 off in the state."""
    model_copy = dataclasses.replace(simple_model)
    span, t_eval = (0.0, 10.0), jnp.linspace(0.0, 10.0, 6)
    C0 = jnp.asarray([1.0, 0.0])
    params = simple_model.default_parameters()

    def build(model, value):
        return DispersedFlowReactor(
            model, COND, AxialGeometry(10.0, 7), 1.0, dispersion_number=0.05,
            inlet={"A": 1.0}, settings=SolverSettings(**{setting: value}),
        )

    def run(reactor):
        C = np.asarray(reactor.solve(C0, span, t_eval, params=params).C)
        sol, S = reactor.solve_sensitivity(C0, span, t_eval, params=params, sens_params=["A_to_B.k"])
        return C, np.asarray(sol.C), np.asarray(S)

    reactor = build(simple_model, loose)
    run(reactor)
    setattr(reactor, setting, tight)
    for later, built in zip(run(reactor), run(build(model_copy, tight)), strict=True):
        np.testing.assert_array_equal(later, built)
