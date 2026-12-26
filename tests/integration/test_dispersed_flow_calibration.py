"""Calibrating and differentiating the axial-flow reactors by parameter name.

A :class:`~aquakin.DispersedFlowReactor` adds ``"dispersion_number"`` after its
model's parameters (``reactor.parameter_model``), and both axial-flow reactors
carry an inlet of their own, so the fitting tools (which call
``reactor.solve(C0, params=...)``) work on them unchanged. Every value is
checked against something independent of that route: a reactor built with the
dispersion number in its constructor, a central finite difference over such
reactors, or the parameters synthetic data were made with.
"""

import re

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin import AxialGeometry, DispersedFlowReactor, TanksInSeries
from aquakin.integrate._config import FORWARD_THROUGH_SOLVE_DIFF
from aquakin.integrate.reactor_parameters import ReactorParameter, ReactorParameters
from tests.helpers import FORWARD_MODE_MAX_STEPS

COND = aquakin.SpatialConditions.uniform(T=293.15)
LENGTH, VELOCITY, N_CELLS = 1.0, 0.05, 10
K, D = 0.1, 0.1
STEP = {"A": "step(t)"}
T_OBS = jnp.linspace(4.0, 60.0, 15)
C0 = jnp.zeros(2)


def reactor(model, d=D, **kwargs):
    return DispersedFlowReactor(
        model,
        COND,
        AxialGeometry(LENGTH, N_CELLS),
        VELOCITY,
        dispersion_number=d,
        inlet=STEP,
        **kwargs,
    )


def outlet(model, k, d):
    """Outlet ``A`` at ``T_OBS`` from a reactor built with dispersion number ``d``."""
    sol = reactor(model, d).solve(C0, (0.0, 60.0), T_OBS, params=jnp.array([k]))
    return np.asarray(sol.C_named("A"))


@pytest.fixture(scope="module")
def dispersed(simple_model):
    return reactor(simple_model)


@pytest.fixture(scope="module")
def observations(simple_model):
    return outlet(simple_model, K, D)[:, None]


# --- the parameter vector -----------------------------------------------------


def test_parameter_model_names_the_dispersion_number_after_the_models_parameters(dispersed):
    view = dispersed.parameter_model
    assert view.parameters == ["A_to_B.k", "dispersion_number"]
    assert view.param_index == {"A_to_B.k": 0, "dispersion_number": 1}
    assert view.n_params == 2
    np.testing.assert_allclose(view.default_parameters(), [K, D], rtol=1e-15)
    assert view.parameter_transforms["dispersion_number"] == "positive_log"
    assert view.parameter_bounds["dispersion_number"] == (0.0, float("inf"))
    assert view.parameter_units["dispersion_number"] == ""
    assert view.models == [dispersed.model]
    assert view.species == dispersed.model.species  # handed through to the model


def test_tanks_in_series_adds_no_parameters(simple_model):
    tanks = TanksInSeries(simple_model, COND, 3, 1.0)
    assert aquakin.integrate.reactor_parameters.parameter_model(tanks) is simple_model


def test_a_dispersion_number_in_params_solves_as_one_given_to_the_constructor(
    simple_model, dispersed
):
    """The longer ``params`` vector sets the dispersion number for the call alone."""
    by_params = dispersed.solve(C0, (0.0, 60.0), T_OBS, params=jnp.array([K, 0.02]))
    np.testing.assert_allclose(
        by_params.C_named("A"), outlet(simple_model, K, 0.02), rtol=1e-12, atol=0
    )
    steady = dispersed.steady_state({"A": 1.0}, params=jnp.array([K, 0.02])).C[0, 0]
    built = reactor(simple_model, 0.02).steady_state({"A": 1.0}).C[0, 0]
    assert float(steady) == pytest.approx(float(built), rel=1e-12, abs=0)


def test_params_of_neither_length_is_refused(dispersed):
    with pytest.raises(ValueError, match=re.escape("expected (1,) or (2,)")):
        dispersed.solve(C0, (0.0, 1.0), params=jnp.zeros(3))


def test_a_reactor_parameter_may_not_take_a_models_parameter_name(simple_model):
    with pytest.raises(ValueError, match=re.escape("already has a parameter named 'A_to_B.k'")):
        ReactorParameters(simple_model, (ReactorParameter("A_to_B.k", 1.0),))


# --- the reactor's own inlet --------------------------------------------------


@pytest.mark.parametrize("kind", ["dispersed", "tanks"])
def test_the_reactors_own_inlet_is_used_when_a_call_gives_none(simple_model, kind):
    def build(inlet=None):
        if kind == "tanks":
            return TanksInSeries(simple_model, COND, 3, 20.0, inlet=inlet)
        return DispersedFlowReactor(
            simple_model,
            COND,
            AxialGeometry(LENGTH, N_CELLS),
            VELOCITY,
            dispersion_number=D,
            inlet=inlet,
        )

    own, bare = build({"A": 1.0}), build()
    given = bare.solve(C0, (0.0, 30.0), T_OBS[:5], inlet={"A": 1.0}).C
    np.testing.assert_allclose(own.solve(C0, (0.0, 30.0), T_OBS[:5]).C, given, rtol=0, atol=0)
    np.testing.assert_allclose(
        own.steady_state().C, bare.steady_state({"A": 1.0}).C, rtol=0, atol=0
    )
    # A call's inlet still wins over the reactor's.
    zero = own.solve(C0, (0.0, 30.0), T_OBS[:5], inlet={"A": 0.0}).C
    np.testing.assert_array_equal(zero, np.zeros_like(zero))


def test_a_reactor_without_an_inlet_needs_one_per_call(simple_model):
    bare = TanksInSeries(simple_model, COND, 3, 1.0)
    with pytest.raises(ValueError, match="has no inlet: give inlet= to this call"):
        bare.solve(C0, (0.0, 1.0))
    with pytest.raises(ValueError, match="has no inlet: give inlet= to this call"):
        bare.steady_state()


def test_the_reactors_inlet_is_checked_when_it_is_built(simple_model):
    with pytest.raises(ValueError, match=re.escape("unknown species 'AA'")):
        TanksInSeries(simple_model, COND, 3, 1.0, inlet={"AA": 1.0})


# --- sensitivity, Fisher information, calibration -----------------------------


def central_difference(fn, x, h):
    return (fn(x + h) - fn(x - h)) / (2 * h)


def test_sensitivity_to_the_dispersion_number_matches_a_central_difference(
    simple_model, dispersed
):
    """``d outlet(t_end) / d theta`` for ``k`` and the dispersion number, against a
    central difference over reactors built with each value (step 1e-4 relative:
    the truncation error ~h² sits below the solve's ``rtol``)."""
    result = aquakin.sensitivity(
        dispersed, C0, output_fn=lambda sol: sol.C[-1, 0], t_span=(0.0, 60.0)
    )
    assert result.parameter_names == ["A_to_B.k", "dispersion_number"]
    by_k = central_difference(lambda k: outlet(simple_model, k, D)[-1], K, 1e-5)
    by_d = central_difference(lambda d: outlet(simple_model, K, d)[-1], D, 1e-5)
    np.testing.assert_allclose(result.doutput_dparams, [by_k, by_d], rtol=1e-4)


def test_fisher_information_in_the_dispersion_number_matches_finite_differences(
    simple_model, dispersed
):
    """``F = J^T J / sigma^2`` with ``J`` the outlet's central difference in ``k``
    and in ``log d`` (the dispersion number's ``positive_log`` coordinate)."""
    sigma = 0.01
    experiment = aquakin.Experiment(C0=C0, t_obs=T_OBS, sigma=sigma, observed_species=["A"])
    fim = aquakin.fisher_information(dispersed, experiment, ["A_to_B.k", "dispersion_number"])
    assert fim.names == ["A_to_B.k", "dispersion_number"]
    assert fim.transforms == ["none", "positive_log"]
    by_k = central_difference(lambda k: outlet(simple_model, k, D), K, 1e-5)
    by_log_d = central_difference(lambda u: outlet(simple_model, K, np.exp(u)), np.log(D), 1e-4)
    J = np.stack([by_k, by_log_d], axis=1)
    np.testing.assert_allclose(fim.matrix, J.T @ J / sigma**2, rtol=1e-4)


def test_calibrate_recovers_k_and_the_dispersion_number_from_outlet_data(
    simple_model, observations
):
    """Noise-free outlet data made at ``k = 0.1``, ``d = 0.1`` are fitted from a
    reactor built at ``d = 0.03``, starting at ``k = 0.05``.

    About 20 s, nearly all of it compiling the reverse gradient through the 1-D
    solve; it is the only fast-tier fit of a reactor's own parameter.
    """
    start = reactor(simple_model, 0.03)
    fit = aquakin.calibrate(
        start,
        C0,
        observations,
        T_OBS,
        ["A_to_B.k", "dispersion_number"],
        observed_species=["A"],
        initial_params=jnp.array([0.05, 0.03]),
    )
    np.testing.assert_allclose(fit.params, [K, D], rtol=1e-4)


@pytest.mark.slow  # three inner fits, each compiling its own objective: ~30 s
def test_profile_likelihood_of_the_dispersion_number_is_least_at_the_true_value(
    simple_model, dispersed, observations
):
    """With ``k`` re-fitted at each point, the profile over the dispersion number is
    smallest at the value the data were made with, and zero there."""
    profile = aquakin.profile_likelihood(
        dispersed,
        C0,
        observations,
        T_OBS,
        ["A_to_B.k"],
        profile_param="dispersion_number",
        grid=[0.05, D, 0.2],
        observed_species=["A"],
        loss="mse",
        sweep=aquakin.SweepConfig(polish=False),
    )
    assert int(np.argmin(profile.loss)) == 1
    assert profile.loss[1] == pytest.approx(0.0, abs=1e-12)
    assert min(profile.loss[0], profile.loss[2]) > 1e-6


def test_the_stable_adjoint_is_refused_and_the_default_fits(dispersed, observations):
    """The stable adjoint integrates the reaction alone, so it would fit a batch
    model; the refusal names the modes that do fit the reactor."""
    with pytest.raises(ValueError, match="without the transport of a DispersedFlowReactor"):
        aquakin.calibrate(
            dispersed,
            C0,
            observations,
            T_OBS,
            ["A_to_B.k"],
            observed_species=["A"],
            diff=aquakin.DifferentiationConfig(method="stable"),
        )


# --- reading inside the reactor (``at``) --------------------------------------


def test_at_a_position_reads_the_profile_between_the_cell_centres(dispersed):
    """``at(x)`` interpolates the profile linearly between the two cell centres
    around ``x``, and at a centre or past the last one reads that cell."""
    full = dispersed.solve(C0, (0.0, 30.0), T_OBS[:4])
    profile = np.asarray(full.profile)
    centres = np.asarray(dispersed.grid.centres)
    between = 0.25 * centres[3] + 0.75 * centres[4]
    np.testing.assert_allclose(
        dispersed.at(between).solve(C0, (0.0, 30.0), T_OBS[:4]).C,
        0.25 * profile[:, 3] + 0.75 * profile[:, 4],
        rtol=1e-12,
    )
    on_centre = dispersed.at(float(centres[2])).solve(C0, (0.0, 30.0), T_OBS[:4]).C
    np.testing.assert_allclose(on_centre, profile[:, 2], rtol=1e-12)
    at_outlet = dispersed.at(LENGTH).solve(C0, (0.0, 30.0), T_OBS[:4]).C
    np.testing.assert_array_equal(at_outlet, full.C)
    steady = dispersed.at(between).steady_state({"A": 1.0}).C
    steady_profile = np.asarray(dispersed.steady_state({"A": 1.0}).profile[0])
    np.testing.assert_allclose(
        steady[0], 0.25 * steady_profile[3] + 0.75 * steady_profile[4], rtol=1e-12
    )


@pytest.mark.parametrize("x, message", [(0.0, "first cell centre (0.05)"), (1.5, "length (1)")])
def test_at_refuses_a_position_outside_the_cells(dispersed, x, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        dispersed.at(x)


def test_at_a_tank_reads_that_tanks_cascade_value(simple_model):
    """At steady state tank ``i`` of ``N`` holds ``C_in / (1 + k tau / N)^i``."""
    tanks = TanksInSeries(simple_model, COND, 3, 20.0, inlet={"A": 1.0})
    for tank in (1, 2, 3):
        value = float(tanks.at(tank).steady_state().C_named("A")[0])
        assert value == pytest.approx((1 + K * 20.0 / 3) ** -tank, rel=1e-8)


@pytest.mark.parametrize("tank", [0, 4, 1.5, True])
def test_at_refuses_a_tank_outside_the_train(simple_model, tank):
    tanks = TanksInSeries(simple_model, COND, 3, 20.0)
    with pytest.raises(ValueError, match=re.escape("tank must be an integer from 1 to 3")):
        tanks.at(tank)


def test_calibrate_fits_the_dispersion_number_from_a_probe_inside_the_reactor(
    simple_model, dispersed
):
    """Data from a probe at mid-length, fitted through ``at(0.5)`` from a
    reactor built at ``d = 0.03``, give back the dispersion number they were
    made with."""
    probe = dispersed.at(0.5)
    data = probe.solve(C0, (0.0, 60.0), T_OBS, params=jnp.array([K, D])).C[:, :1]
    fit = aquakin.calibrate(
        reactor(simple_model, 0.03).at(0.5),
        C0,
        data,
        T_OBS,
        ["dispersion_number"],
        observed_species=["A"],
        initial_params=jnp.array([K, 0.03]),
    )
    np.testing.assert_allclose(fit.params, [K, D], rtol=1e-4)


# --- forward sensitivity --------------------------------------------------------


#: The reference solves of ``test_solve_sensitivity_matches_a_central_difference``
#: and the fourth-order difference's relative step: see that test.
REFERENCE = aquakin.SolverSettings(rtol=1e-11, atol=1e-16)
REFERENCE_STEP = 3e-3


@pytest.fixture(scope="module")
def reference_profiles(simple_model):
    """``A`` in every cell at ``T_OBS``, solved at ``REFERENCE``: at ``(K, D)``
    and at the four points of a fourth-order difference in each of ``k`` and the
    dispersion number. Solved once for both readings (outlet and probe)."""

    def profile(k, d):
        sol = reactor(simple_model, d, settings=REFERENCE).solve(
            C0, (0.0, 60.0), T_OBS, params=jnp.array([k])
        )
        return np.asarray(sol.profile[..., 0]), np.asarray(sol.x)

    steps = (-2, -1, 1, 2)
    return {
        "at": profile(K, D),
        "k": [profile(K + i * REFERENCE_STEP * K, D) for i in steps],
        "d": [profile(K, D + i * REFERENCE_STEP * D) for i in steps],
    }


def test_solve_sensitivity_at_the_outlet_matches_a_central_difference(simple_model):
    """The forward sensitivity ``solve_sensitivity`` returns, of the outlet at
    ``t_end`` in ``k`` and the dispersion number, at the default tolerance,
    against the central differences above (step 1e-5): to 1e-4, as there
    (measured: 2e-6 and 1.4e-5). The fast tier's value check of the forward
    sensitivity; the tight comparison below, at every time and at a probe, reads
    nine reference solves at ``rtol=1e-11`` (about 30 s) and is slow."""
    _, S = reactor(simple_model).solve_sensitivity(
        C0, (0.0, 60.0), T_OBS, params=jnp.array([K]), sens_params=["A_to_B.k", "dispersion_number"]
    )
    by_k = central_difference(lambda k: outlet(simple_model, k, D)[-1], K, 1e-5)
    by_d = central_difference(lambda d: outlet(simple_model, K, d)[-1], D, 1e-5)
    np.testing.assert_allclose(S[-1, 0, :], [by_k, by_d], rtol=1e-4)


@pytest.mark.slow  # nine reference solves at rtol 1e-11 (about 30 s) and the sensitivity
@pytest.mark.parametrize("position", [None, 0.5])
def test_solve_sensitivity_matches_a_central_difference(
    simple_model, reference_profiles, position
):
    """``dC/dtheta`` for ``k`` and the dispersion number, at the outlet and at a
    probe, against a central difference over reactors built with each value.

    The sensitivity is solved at ``rtol=1e-10``: at the default ``rtol`` it
    carries solver error near 1e-4 relative, which would hide a wrong
    derivative of that size. The reference is computed far below that error:
    the fourth-order difference, step ``REFERENCE_STEP`` relative, of solves at
    ``rtol=1e-11``. Its truncation error (~h^4) is about 1e-11 of the
    sensitivity's peak, and its solver noise at most about
    ``2 * 1e-11 * C / h``, 4e-8 absolute or 1e-7 of the dispersion number's
    peak, if the two sides' step sequences were unrelated. The comparison is
    therefore relative to each series' peak as well as to each value: the
    dispersion number's sensitivity at the probe crosses zero (one value is
    2e-3 of its peak), where no solve controls the relative error.
    Measured: the sensitivity agrees with the reference to 9e-11 of the peak.
    The concentrations are compared against the tighter solve, at two decades
    above ``rtol=1e-10`` (measured: 1.1e-10). The probe's reference reads the
    cells by linear interpolation between their centres, as ``at`` documents.
    """
    tight = aquakin.SolverSettings(rtol=1e-10, atol=1e-13)
    built = reactor(simple_model, settings=tight)
    read = built if position is None else built.at(position)

    def at_values(profile_and_x):
        profile, x = profile_and_x
        if position is None:
            return profile[:, -1]
        return np.array([np.interp(position, x, row) for row in profile])

    def fourth_order(points, h):
        a, b, c, d = (at_values(p) for p in points)
        return (a - 8 * b + 8 * c - d) / (12 * h)

    sol, S = read.solve_sensitivity(
        C0, (0.0, 60.0), T_OBS, params=jnp.array([K]), sens_params=["A_to_B.k", "dispersion_number"]
    )
    assert S.shape == (len(T_OBS), 2, 2)
    np.testing.assert_allclose(sol.C[:, 0], at_values(reference_profiles["at"]), rtol=1e-8)
    by_k = fourth_order(reference_profiles["k"], REFERENCE_STEP * K)
    by_d = fourth_order(reference_profiles["d"], REFERENCE_STEP * D)
    np.testing.assert_allclose(S[:, 0, 0], by_k, rtol=1e-7, atol=1e-7 * np.max(np.abs(by_k)))
    np.testing.assert_allclose(S[:, 0, 1], by_d, rtol=1e-7, atol=1e-7 * np.max(np.abs(by_d)))


def test_tanks_in_series_sensitivity_matches_the_cascade_closed_form(simple_model):
    """Near steady state, ``d/dk`` of tank ``i``'s ``A`` is
    ``-i (tau/N) (1 + k tau/N)^-(i+1)``, which the forward sensitivity reaches."""
    tau, n = 20.0, 3
    tanks = TanksInSeries(simple_model, COND, n, tau, inlet={"A": 1.0})
    for tank in (1, 3):
        _, S = tanks.at(tank).solve_sensitivity(
            C0, (0.0, 400.0), params=jnp.array([K]), sens_params=["A_to_B.k"]
        )
        exact = -tank * (tau / n) * (1 + K * tau / n) ** -(tank + 1)
        assert float(S[-1, 0, 0]) == pytest.approx(exact, rel=1e-5)


def test_forward_sensitivity_names_the_dispersion_number(simple_model, dispersed):
    """The public wrapper reads names from the reactor's ``parameter_model``, and
    its accessors read the column the reactor's ``solve_sensitivity`` returns."""
    options = aquakin.SensitivityConfig(shared_factor=False)
    result = aquakin.forward_sensitivity(
        dispersed,
        C0,
        params=jnp.array([K, D]),
        sens_params=["dispersion_number"],
        t_span=(0.0, 60.0),
        t_eval=T_OBS,
        options=options,
    )
    assert result.sens_params == ["dispersion_number"]
    _, S = dispersed.solve_sensitivity(
        C0, (0.0, 60.0), T_OBS, params=jnp.array([K, D]), sens_params=[1], options=options
    )
    np.testing.assert_array_equal(result.dC_dparam("A", "dispersion_number"), S[:, 0, 0])


def test_solve_sensitivity_takes_tolerances_and_an_inlet_per_call(simple_model, dispersed):
    """``options`` carries the sensitivity tolerances (an explicit ``atol`` takes
    the uncached path), and a call's ``inlet`` replaces the reactor's: a zero
    inlet into a clean reactor leaves every sensitivity zero."""
    _, S = dispersed.solve_sensitivity(
        C0,
        (0.0, 60.0),
        T_OBS,
        params=jnp.array([K]),
        sens_params=["A_to_B.k"],
        inlet={"A": 0.0},
        options=aquakin.SensitivityConfig(rtol=1e-7, atol=1e-10),
    )
    np.testing.assert_array_equal(S, np.zeros_like(S))


def test_following_the_stable_adjoint_refusals_forward_advice_fits(simple_model, observations):
    """The refusal of the stable adjoint names a forward setting ``calibrate``
    takes; following it fits the rate the data were made with.

    About 20 s, nearly all of it compiling the forward-mode gradient through
    the 1-D solve; it is the only check that this advice works.
    """
    capped = reactor(
        simple_model,
        settings=aquakin.SolverSettings(
            integrator=aquakin.IntegratorConfig(max_steps=FORWARD_MODE_MAX_STEPS)
        ),
    )
    with pytest.raises(ValueError, match="without the transport") as exc:
        aquakin.calibrate(
            capped,
            C0,
            observations,
            T_OBS,
            ["A_to_B.k"],
            observed_species=["A"],
            diff=aquakin.DifferentiationConfig(method="stable"),
        )
    assert FORWARD_THROUGH_SOLVE_DIFF in str(exc.value)
    fit = aquakin.calibrate(
        capped,
        C0,
        observations,
        T_OBS,
        ["A_to_B.k"],
        observed_species=["A"],
        initial_params=jnp.array([0.07, D]),
        diff=aquakin.DifferentiationConfig(mode="forward", method="through_solve"),
    )
    np.testing.assert_allclose(fit.params, [K, D], rtol=1e-4)


@pytest.mark.slow  # two fits, each compiling its own objective: ~23 s
def test_a_second_calibrate_reuses_the_cached_solve_of_the_first(simple_model, observations):
    """Two fits in one process on one reactor both recover ``k`` (issue #1429):
    the second, with ``laplace=True``, used to raise ``UnexpectedTracerError``,
    because the solve the first fit compiled inside its objective's trace
    closed over a tracer of that trace. The settings are this test's own, so
    the first fit is where the solve is compiled; the fast-tier guard is
    ``tests/integration/test_reactor_tracer_leaks.py``."""
    fitted = reactor(
        simple_model,
        settings=aquakin.SolverSettings(integrator=aquakin.IntegratorConfig(max_steps=4097)),
    )
    for laplace in (False, True):
        fit = aquakin.calibrate(
            fitted,
            C0,
            observations,
            T_OBS,
            ["A_to_B.k"],
            observed_species=["A"],
            initial_params=jnp.array([0.07, D]),
            laplace=laplace,
        )
        np.testing.assert_allclose(fit.params[0], K, rtol=1e-6)


# --- the reactor's inlet is on the call's clock (#1914) -----------------------

_TANK_K = 0.01  # 1/s
_MINUTES = np.array([4.0, 6.0, 8.0, 10.0, 15.0])


@pytest.fixture(scope="module")
def delayed_tank(simple_model):
    """One tank (tau = 120 s) whose own inlet starts at ``t = 5``, and what it
    holds at :data:`_MINUTES` when that is 5 minutes."""
    reactor = aquakin.TanksInSeries(
        simple_model, simple_model.default_conditions(), n_tanks=1, residence_time=120.0,
        inlet={"A": "step(t - 5)", "B": 0.0},
        settings=aquakin.SolverSettings(rtol=1e-9, atol=1e-12),
    )
    lam = 1.0 / 120.0 + _TANK_K
    on = np.maximum(60.0 * (_MINUTES - 5.0), 0.0)
    params = simple_model.default_parameters().at[0].set(2.0 * _TANK_K)
    return reactor, jnp.zeros(2), (1.0 - np.exp(-lam * on)) / 120.0 / lam, params


_MIN = dict(observed_species=["A"], time_unit="min")
_NLL = dict(loss="nll", sigma=1.0e-3, optimizer=aquakin.OptimizerConfig(n_starts=1))


@pytest.mark.parametrize("mode", ["reverse", "forward"])
def test_a_fit_in_minutes_reads_the_inlet_in_minutes(delayed_tank, mode):
    """The solve's own output, fitted in the solve's own unit, gives the rate it
    was made with. Read at 5 s instead, the feed gave 0.0168 for 0.01."""
    reactor, C0, data, start = delayed_tank
    sol = reactor.solve(C0, (0.0, 15.0), t_eval=jnp.asarray(_MINUTES), time_unit="min",
                        params=start.at[0].set(_TANK_K))
    np.testing.assert_allclose(sol.C_named("A"), data, rtol=1e-6, atol=1e-10)
    fit = aquakin.calibrate(reactor, C0, data, _MINUTES, ["A_to_B.k"], initial_params=start,
                            diff=aquakin.DifferentiationConfig(mode=mode, method="through_solve"),
                            **_MIN, **_NLL)
    assert fit.params_named["A_to_B.k"] == pytest.approx(_TANK_K, rel=1e-4)
    # The sampler rebuilds the forward model from the reactor: its chains stay there too.
    draws = aquakin.sample_posterior(
        fit, reactor, config=aquakin.SamplerConfig(n_chains=2, n_warmup=60, n_draws=60)
    ).params_named["A_to_B.k"]
    assert np.median(draws) == pytest.approx(_TANK_K, rel=0.05)


def test_a_band_reads_the_inlet_as_the_fit_did(delayed_tank, tmp_path):
    """The band of a fit in minutes starts where the feed does, at 5 minutes, and
    so does the band of the fit saved and loaded; its times are in seconds."""
    reactor, C0, data, start = delayed_tank
    fit = aquakin.calibrate(reactor, C0, data, _MINUTES, ["A_to_B.k"], initial_params=start,
                            laplace=True, **_MIN, **_NLL)
    fit.save(tmp_path / "fit")
    loaded = aquakin.load_calibration(tmp_path / "fit")
    loaded.save(tmp_path / "again")
    times = jnp.asarray(60.0 * _MINUTES)
    for result in (fit, loaded, aquakin.load_calibration(tmp_path / "again")):
        band = result.predictive_band(reactor, C0, times, n_draw=20, observed_species=["A"])
        np.testing.assert_allclose(band.median[:, 0], data, atol=2e-3)
        assert band.hi[0, 0] < 1e-9 < band.lo[1, 0]  # nothing fed at 4 min, fed by 6
    # A fit given no unit reads its inlet on the model's clock, as before.
    plain = aquakin.calibrate(reactor, C0, data, 60.0 * _MINUTES, ["A_to_B.k"],
                              observed_species=["A"], initial_params=start, laplace=True, **_NLL)
    assert plain.predictive_band(reactor, C0, times, n_draw=5).lo[0, 0] > 0.1


def test_a_profile_in_minutes_reads_the_inlet_in_minutes(delayed_tank):
    reactor, C0, data, start = delayed_tank
    prof = aquakin.profile_likelihood(
        reactor, C0, data, _MINUTES, ["A_to_B.k"], profile_param="A_to_B.k",
        grid=np.array([0.8, 0.9, 1.0, 1.1, 1.2]) * _TANK_K, initial_params=start,
        free_ic=aquakin.FreeICConfig(["B"], bounds=(1e-6, 1.0)), **_MIN, **_NLL)
    assert prof.mle == pytest.approx(_TANK_K, rel=1e-6)


def test_fisher_information_in_minutes_reads_the_inlet_in_minutes(delayed_tank):
    """No information before the feed starts; after it, the closed form's."""
    reactor, C0, _data, _start = delayed_tank
    params = reactor.model.default_parameters().at[0].set(_TANK_K)

    def info(minutes):
        fim = aquakin.fisher_information(
            reactor, aquakin.Experiment(C0=C0, t_obs=[minutes], sigma=1.0e-3, **_MIN),
            ["A_to_B.k"], params=params, transforms={"A_to_B.k": "none"})
        return float(np.asarray(fim.matrix)[0, 0])

    assert info(4.0) == pytest.approx(0.0, abs=1e-6)
    s, lam = 60.0 * 3.0, 1.0 / 120.0 + _TANK_K
    dA = (s * np.exp(-lam * s) - (1.0 - np.exp(-lam * s)) / lam) / 120.0 / lam
    assert info(8.0) == pytest.approx((dA / 1.0e-3) ** 2, rel=1e-4)


def test_the_deprecated_fit_reads_the_inlet_in_its_unit(delayed_tank):
    reactor, C0, data, start = delayed_tank
    with pytest.warns(DeprecationWarning, match="fit"):
        out = aquakin.fit(reactor, C0, data, _MINUTES, ["A_to_B.k"], initial_params=start, **_MIN)
    assert out.params_named["A_to_B.k"] == pytest.approx(_TANK_K, rel=1e-2)


def test_the_inlet_clock_is_the_calls_only(delayed_tank):
    """The copy a fit solves reads the reactor's own inlet in the fit's unit; a
    unit or an inlet given to a solve wins, and the reactor itself is unchanged."""
    reactor, C0, data, start = delayed_tank
    params = start.at[0].set(_TANK_K)
    view = reactor.with_inlet_clock("min")
    seconds = jnp.asarray(60.0 * _MINUTES)

    def outlet(r, **kw):
        return np.asarray(r.solve(C0, (0.0, 900.0), t_eval=seconds, params=params, **kw).C_named("A"))

    np.testing.assert_allclose(outlet(view), data, rtol=1e-6, atol=1e-10)
    at_5_s = outlet(reactor)
    assert np.all(at_5_s[:-1] > data[:-1] + 1e-3)
    np.testing.assert_allclose(outlet(view, time_unit="s"), at_5_s, rtol=1e-9)
    np.testing.assert_allclose(
        outlet(view, inlet={"A": "step(t - 5)", "B": 0.0}), at_5_s, rtol=1e-9)
    # The variational solve reads the same clock.
    _, S = view.solve_sensitivity(C0, (0.0, 900.0), t_eval=seconds, params=params,
                                  sens_params=["A_to_B.k"])
    assert float(np.abs(np.asarray(S)[0]).max()) < 1e-9  # t = 4 min: nothing fed yet
